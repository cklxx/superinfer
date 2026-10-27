// SuperInfer task for the copied Mirage runtime (Apache-2.0); see NOTICE.
#pragma once
#include "../common/utils.cuh"
#include "v41_kv_common_hopper.cuh"
#include <math.h>

// ================= DeepSeek-V4.1 sparse MLA decode: split + merge ===========
//
// Reference: superinfer/mpk/builders/v41_attention.py `_attend_tiles` (split
// tasks `v41_sm90_sparse_mla_split`, then `v41_sm90_sparse_mla_merge`). One
// latent KV head, K = V: every query head attends over the same gathered rows.
//
// split, one task per tile of TILE_ROWS gathered rows (grid.x = splits):
//   q        T    [NUM_HEADS, HEAD_DIM]            whole latent query, before RoPE
//   cos,sin  TC   [max_position, ROTARY_DIM / 2]   the layer's tables
// The split rotates the query: interleaved RoPE on the last ROTARY_DIM lanes of
// each head at the row's position p_t = kv_len - num_tokens + t (pair i is
// lanes (2i, 2i + 1) of that span), in fp32, unrounded, as the CPU reference
// rotates it in _attend_split_row (adapters/cpu/runtime.py _rotate); the
// output is un-rotated by v41_inverse_rope.
//   rows     T    [TILE_ROWS, HEAD_DIM]            this task's rows (dequantized)
//   valid    int32 [TILE_ROWS]                     the gather's mask: a row with
//                                                   0 gets no softmax weight
//   partial  fp32 [NUM_HEADS, HEAD_DIM]            o_j = sum_t p_t v_t / sum_t p_t
//   lse      fp32 [NUM_HEADS]                      m_j + log(sum_t p_t)
// with p_t = exp(s_t - m_j), s_t = softmax_scale * q . row_t, m_j = max_t s_t,
// over the valid rows t; a tile with none gives partial 0, lse -inf.
// Each warp owns HEADS_PER_PASS heads at a time; a lane owns HEAD_DIM / 32
// contiguous-by-8 lanes of every row. The tile is staged in shared memory:
// TILE_ROWS * HEAD_DIM * sizeof(T) bytes (64 KB for 64 rows of 512 bf16).
//
// merge, grid.x splits the heads (NUM_HEADS here is the task's share):
//   partial  fp32 [NUM_SPLITS, *, HEAD_DIM]  split stride PARTIAL_SPLIT_STRIDE floats
//   lse      fp32 [NUM_SPLITS, *]            split stride LSE_SPLIT_STRIDE floats
//   sink     fp32 [NUM_HEADS] or nullptr      per-head attention sink logit
//   out      T    [NUM_HEADS * HEAD_DIM]
//   out = sum_j e^(lse_j - M) o_j / (sum_j e^(lse_j - M) + e^(sink - M)), 0 if
//   no split saw a row. Shared memory: NUM_HEADS * (NUM_SPLITS + 1) * 4 bytes.
// Both run one task per token row of the pass (grid.y; one at R = 1): `row` is
// that row, and a row past the pass's num_tokens (qo_indptr) returns at once,
// so a decode step through an R-row plan attends one row, not R (patch 0014).
// With pos_base (int32 [1], the DSpark draft pass; nullptr otherwise) the
// split's ROWS rows sit at pos_base[0] + t instead (v41_step, patch 0026).
// Any blockDim.x that is a multiple of 32.

namespace kernel {

template <typename T,
          typename TC,
          int NUM_HEADS,
          int HEAD_DIM,
          int TILE_ROWS,
          int ROTARY_DIM,
          int PAGE_SIZE,
          int HEADS_PER_PASS = 2>
__device__ __forceinline__ void
    v41_sparse_mla_split_hopper_impl(void const *q_ptr,
                                     void const *rows_ptr,
                                     void const *valid_ptr,
                                     void const *cos_ptr,
                                     void const *sin_ptr,
                                     void *partial_ptr,
                                     void *lse_ptr,
                                     float softmax_scale,
                                     int const *pos_base,
                                     int pass_rows,
                                     int const *qo_indptr,
                                     int const *paged_kv_indptr,
                                     int const *paged_kv_last_page_len,
                                     int row) {
  static_assert(ROTARY_DIM % 16 == 0 && ROTARY_DIM <= HEAD_DIM,
                "rotary pairs stay inside a lane's 8-element chunks");
  int num_tokens, kv_len;
  v41_step<PAGE_SIZE>(pos_base, pass_rows, qo_indptr, paged_kv_indptr,
                      paged_kv_last_page_len, num_tokens, kv_len);
  if (row >= num_tokens) {
    return;
  }
  int const pos = kv_len - num_tokens + row;
  constexpr int HALF = ROTARY_DIM / 2, ROPE_FROM = HEAD_DIM - ROTARY_DIM;
  TC const *cos_row = static_cast<TC const *>(cos_ptr) + pos * HALF;
  TC const *sin_row = static_cast<TC const *>(sin_ptr) + pos * HALF;
  static_assert(sizeof(T) == 2, "16-bit rows");
  static_assert(HEAD_DIM % 256 == 0, "a lane owns whole 8-element chunks");
  static_assert(NUM_HEADS % HEADS_PER_PASS == 0, "");
  constexpr int CHUNKS = HEAD_DIM / 256; // 8-element chunks per lane
  constexpr int EPL = CHUNKS * 8;        // elements per lane
  extern __shared__ char smem[];
  T *tile = reinterpret_cast<T *>(smem);

  T const *q = static_cast<T const *>(q_ptr);
  uint4 const *rows = static_cast<uint4 const *>(rows_ptr);
  int const *valid = static_cast<int const *>(valid_ptr);
  float *partial = static_cast<float *>(partial_ptr);
  float *lse = static_cast<float *>(lse_ptr);
  int const warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  int const num_warps = blockDim.x / 32;

  constexpr int TILE_VECS = TILE_ROWS * HEAD_DIM * (int)sizeof(T) / 16;
  for (int i = threadIdx.x; i < TILE_VECS; i += blockDim.x) {
    reinterpret_cast<uint4 *>(tile)[i] = rows[i];
  }
  __syncthreads();

  // element e (0 <= e < EPL) of this lane is column col(e) of a head
  auto col = [&](int e) { return (e / 8) * 256 + lane * 8 + e % 8; };

  for (int h0 = warp * HEADS_PER_PASS; h0 < NUM_HEADS;
       h0 += num_warps * HEADS_PER_PASS) {
    float qr[HEADS_PER_PASS][EPL], acc[HEADS_PER_PASS][EPL];
    float m[HEADS_PER_PASS], l[HEADS_PER_PASS];
#pragma unroll
    for (int h = 0; h < HEADS_PER_PASS; ++h) {
      m[h] = -INFINITY;
      l[h] = 0.0f;
#pragma unroll
      for (int e = 0; e < EPL; ++e) {
        qr[h][e] = static_cast<float>(q[(h0 + h) * HEAD_DIM + col(e)]);
        acc[h][e] = 0.0f;
      }
#pragma unroll
      for (int e = 0; e < EPL; e += 2) { // (e, e + 1): one pair, one lane
        int const c = col(e);
        if (c >= ROPE_FROM) {
          int const i = (c - ROPE_FROM) / 2;
          float const cs = static_cast<float>(cos_row[i]);
          float const sn = static_cast<float>(sin_row[i]);
          float const a = qr[h][e], b = qr[h][e + 1];
          qr[h][e] = a * cs - b * sn;
          qr[h][e + 1] = b * cs + a * sn;
        }
      }
    }
#pragma unroll 1
    for (int r = 0; r < TILE_ROWS; ++r) {
      if (!valid[r]) {
        continue; // warp-uniform: every lane reads the same flag
      }
      float kr[EPL];
#pragma unroll
      for (int c = 0; c < CHUNKS; ++c) {
        uint4 v = reinterpret_cast<uint4 const *>(
            tile + r * HEAD_DIM + c * 256 + lane * 8)[0];
        T const *t8 = reinterpret_cast<T const *>(&v);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          kr[c * 8 + i] = static_cast<float>(t8[i]);
        }
      }
#pragma unroll
      for (int h = 0; h < HEADS_PER_PASS; ++h) {
        float dot = 0.0f;
#pragma unroll
        for (int e = 0; e < EPL; ++e) {
          dot = fmaf(qr[h][e], kr[e], dot);
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
          dot += __shfl_xor_sync(0xffffffff, dot, offset);
        }
        float const s = dot * softmax_scale;
        float const m_new = fmaxf(m[h], s);
        float const corr = expf(m[h] - m_new); // 0 while m is -inf
        float const p = expf(s - m_new);
        l[h] = l[h] * corr + p;
#pragma unroll
        for (int e = 0; e < EPL; ++e) {
          acc[h][e] = fmaf(acc[h][e], corr, p * kr[e]);
        }
        m[h] = m_new;
      }
    }
#pragma unroll
    for (int h = 0; h < HEADS_PER_PASS; ++h) {
      float const inv = l[h] > 0.0f ? 1.0f / l[h] : 0.0f;
#pragma unroll
      for (int e = 0; e < EPL; ++e) {
        partial[(h0 + h) * HEAD_DIM + col(e)] = acc[h][e] * inv;
      }
      if (lane == 0) {
        lse[h0 + h] = l[h] > 0.0f ? m[h] + logf(l[h]) : -INFINITY;
      }
    }
  }
}

template <typename T,
          int NUM_SPLITS,
          int NUM_HEADS,
          int HEAD_DIM,
          int PARTIAL_SPLIT_STRIDE,
          int LSE_SPLIT_STRIDE>
__device__ __forceinline__ void
    v41_sparse_mla_merge_hopper_impl(void const *partial_ptr,
                                     void const *lse_ptr,
                                     void const *sink_ptr,
                                     void *output_ptr,
                                     int const *qo_indptr,
                                     int row) {
  if (row >= qo_indptr[1] - qo_indptr[0]) {
    return;
  }
  extern __shared__ char smem[];
  float *weight = reinterpret_cast<float *>(smem); // [NUM_HEADS][NUM_SPLITS]
  float *inv_den = weight + NUM_HEADS * NUM_SPLITS; // [NUM_HEADS]
  float const *partial = static_cast<float const *>(partial_ptr);
  float const *lse = static_cast<float const *>(lse_ptr);
  float const *sink = static_cast<float const *>(sink_ptr);
  T *out = static_cast<T *>(output_ptr);

  for (int h = threadIdx.x; h < NUM_HEADS; h += blockDim.x) {
    float peak = -INFINITY;
    for (int j = 0; j < NUM_SPLITS; ++j) {
      peak = fmaxf(peak, lse[j * LSE_SPLIT_STRIDE + h]);
    }
    float total = 0.0f;
    // the sink joins the reference point so e^(sink - safe) cannot overflow
    float const top = sink != nullptr ? fmaxf(peak, sink[h]) : peak;
    float const safe = isinf(top) ? 0.0f : top;
    for (int j = 0; j < NUM_SPLITS; ++j) {
      float const w = expf(lse[j * LSE_SPLIT_STRIDE + h] - safe); // 0 at -inf
      weight[h * NUM_SPLITS + j] = w;
      total += w;
    }
    float const den = total + (sink != nullptr ? expf(sink[h] - safe) : 0.0f);
    inv_den[h] = isinf(peak) ? 0.0f : 1.0f / den;
  }
  __syncthreads();
  for (int k = threadIdx.x; k < NUM_HEADS * HEAD_DIM; k += blockDim.x) {
    int const h = k / HEAD_DIM;
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < NUM_SPLITS; ++j) {
      sum = fmaf(weight[h * NUM_SPLITS + j],
                 partial[j * PARTIAL_SPLIT_STRIDE + k],
                 sum);
    }
    out[k] = static_cast<T>(sum * inv_den[h]);
  }
}

} // namespace kernel
