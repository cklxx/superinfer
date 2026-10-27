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
// Each warp owns HPP heads at a time (HEADS_PER_PASS, or NUM_HEADS / 8 when
// that is fewer); a lane owns HEAD_DIM / 32 contiguous-by-8 lanes of every
// row. Three steps per head group, fp32: the scores (16 dot products per step,
// HPP heads x 16 / HPP rows, their shuffle reductions in flight together), an
// exact two-pass softmax over the tile (max, then exp and sum), then
// sum_t p_t v_t as plain FMAs over the staged rows.
// Shared memory: the tile, TILE_ROWS * HEAD_DIM * sizeof(T) bytes, then the
// scores, NUM_HEADS * TILE_ROWS * 4 (64 + 16 KB at 64 rows of 512 bf16 and
// 64 heads).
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
          int HEADS_PER_PASS = 8>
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
  // heads per warp pass: up to HEADS_PER_PASS, fewer when the task has fewer
  // heads than 8 warps x HEADS_PER_PASS (16 at world 4), so every warp of a
  // 256-thread task has heads
  constexpr int HPP = NUM_HEADS / 8 >= HEADS_PER_PASS ? HEADS_PER_PASS
                      : NUM_HEADS / 8 >= 1            ? NUM_HEADS / 8
                                                      : 1;
  static_assert(NUM_HEADS % HPP == 0, "");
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

  // the scores of this task's rows, [NUM_HEADS][TILE_ROWS] fp32, after the tile;
  // a warp writes and reads only its own heads' rows (no block barrier)
  float *score = reinterpret_cast<float *>(tile + TILE_ROWS * HEAD_DIM);
  constexpr int RB = 16 / HPP; // rows per step of the scores: HPP * RB = 16
                        // independent shuffle reductions in flight; a last
                        // step past TILE_ROWS (odd split shares) re-reads
                        // the last row and writes no score for it

  for (int h0 = warp * HPP; h0 < NUM_HEADS;
       h0 += num_warps * HPP) {
    float qr[HPP][EPL];
#pragma unroll
    for (int h = 0; h < HPP; ++h) {
#pragma unroll
      for (int c = 0; c < CHUNKS; ++c) {
        uint4 v = reinterpret_cast<uint4 const *>(
            q + (h0 + h) * HEAD_DIM + c * 256 + lane * 8)[0];
        T const *t8 = reinterpret_cast<T const *>(&v);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          qr[h][c * 8 + i] = static_cast<float>(t8[i]);
        }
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
    // 1. s[h][r] = softmax_scale * q_h . row_r, -inf for an invalid row
#pragma unroll 1
    for (int r0 = 0; r0 < TILE_ROWS; r0 += RB) {
      float kr[RB][EPL];
#pragma unroll
      for (int b = 0; b < RB; ++b) {
#pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
          int const r = r0 + b < TILE_ROWS ? r0 + b : TILE_ROWS - 1;
          uint4 v = reinterpret_cast<uint4 const *>(
              tile + r * HEAD_DIM + c * 256 + lane * 8)[0];
          T const *t8 = reinterpret_cast<T const *>(&v);
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            kr[b][c * 8 + i] = static_cast<float>(t8[i]);
          }
        }
      }
      float dot[HPP][RB];
#pragma unroll
      for (int h = 0; h < HPP; ++h) {
#pragma unroll
        for (int b = 0; b < RB; ++b) {
          float d = 0.0f;
#pragma unroll
          for (int e = 0; e < EPL; ++e) {
            d = fmaf(qr[h][e], kr[b][e], d);
          }
          dot[h][b] = d;
        }
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset /= 2) {
#pragma unroll
        for (int h = 0; h < HPP; ++h) {
#pragma unroll
          for (int b = 0; b < RB; ++b) {
            dot[h][b] += __shfl_xor_sync(0xffffffff, dot[h][b], offset);
          }
        }
      }
      if (lane == 0) {
#pragma unroll
        for (int h = 0; h < HPP; ++h) {
#pragma unroll
          for (int b = 0; b < RB; ++b) {
            if (r0 + b < TILE_ROWS) {
              score[(h0 + h) * TILE_ROWS + r0 + b] =
                  valid[r0 + b] ? dot[h][b] * softmax_scale : -INFINITY;
            }
          }
        }
      }
    }
    __syncwarp();
    // 2. per head: m = max_r s, p_r = exp(s_r - m) (into score), l = sum_r p_r
    float m[HPP], l[HPP];
#pragma unroll
    for (int h = 0; h < HPP; ++h) {
      float *sh = score + (h0 + h) * TILE_ROWS;
      float mx = -INFINITY;
      for (int r = lane; r < TILE_ROWS; r += 32) {
        mx = fmaxf(mx, sh[r]);
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset /= 2) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, offset));
      }
      float sum = 0.0f;
      for (int r = lane; r < TILE_ROWS; r += 32) {
        float const pr = mx == -INFINITY ? 0.0f : expf(sh[r] - mx);
        sh[r] = pr;
        sum += pr;
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset /= 2) {
        sum += __shfl_xor_sync(0xffffffff, sum, offset);
      }
      m[h] = mx;
      l[h] = sum;
    }
    __syncwarp();
    // 3. o_h = sum_r p_r row_r / l over the valid rows
    float acc[HPP][EPL];
#pragma unroll
    for (int h = 0; h < HPP; ++h) {
#pragma unroll
      for (int e = 0; e < EPL; ++e) {
        acc[h][e] = 0.0f;
      }
    }
#pragma unroll 2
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
      for (int h = 0; h < HPP; ++h) {
        float const pr = score[(h0 + h) * TILE_ROWS + r];
#pragma unroll
        for (int e = 0; e < EPL; ++e) {
          acc[h][e] = fmaf(pr, kr[e], acc[h][e]);
        }
      }
    }
#pragma unroll
    for (int h = 0; h < HPP; ++h) {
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

// merge with the inverse RoPE as its epilogue (patch 0036): out holds what merge then v41_inverse_rope wrote, bit
// for bit. Lanes [0, HEAD_DIM - ROTARY_DIM) of a head are merge's; each rotated pair is merged in both lanes, rounded
// to T as merge stores it, then rotated as v41_inverse_rope rotates it (the conjugate, at the row's position:
// v41_step's kv_len - num_tokens + row, or pos_base[0] + row in the DSpark draft pass). One plan hop fewer.
// cos, sin TC [max_position, ROTARY_DIM / 2]. Shared memory as merge's.
template <typename T,
          typename TC,
          int NUM_SPLITS,
          int NUM_HEADS,
          int HEAD_DIM,
          int PARTIAL_SPLIT_STRIDE,
          int LSE_SPLIT_STRIDE,
          int ROTARY_DIM,
          int PAGE_SIZE,
          bool INTERLEAVED>
__device__ __forceinline__ void
    v41_sparse_mla_merge_rope_hopper_impl(void const *partial_ptr,
                                          void const *lse_ptr,
                                          void const *sink_ptr,
                                          void const *cos_ptr,
                                          void const *sin_ptr,
                                          void *output_ptr,
                                          int const *pos_base,
                                          int pass_rows,
                                          int const *qo_indptr,
                                          int const *paged_kv_indptr,
                                          int const *paged_kv_last_page_len,
                                          int row) {
  static_assert(ROTARY_DIM % 2 == 0 && ROTARY_DIM <= HEAD_DIM, "");
  constexpr int HALF = ROTARY_DIM / 2, PASS = HEAD_DIM - ROTARY_DIM, ITEMS = PASS + HALF;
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
    float const top = sink != nullptr ? fmaxf(peak, sink[h]) : peak;
    float const safe = isinf(top) ? 0.0f : top;
    for (int j = 0; j < NUM_SPLITS; ++j) {
      float const w = expf(lse[j * LSE_SPLIT_STRIDE + h] - safe);
      weight[h * NUM_SPLITS + j] = w;
      total += w;
    }
    float const den = total + (sink != nullptr ? expf(sink[h] - safe) : 0.0f);
    inv_den[h] = isinf(peak) ? 0.0f : 1.0f / den;
  }
  __syncthreads();
  // merge's value of lane k (h = k / HEAD_DIM), rounded as merge stores it
  auto merged = [&](int h, int k) {
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < NUM_SPLITS; ++j) {
      sum = fmaf(weight[h * NUM_SPLITS + j], partial[j * PARTIAL_SPLIT_STRIDE + k], sum);
    }
    return static_cast<T>(sum * inv_den[h]);
  };
  int num_tokens, kv_len;
  v41_step<PAGE_SIZE>(pos_base, pass_rows, qo_indptr, paged_kv_indptr, paged_kv_last_page_len, num_tokens, kv_len);
  int const pos = kv_len - num_tokens + row;
  TC const *c_row = static_cast<TC const *>(cos_ptr) + pos * HALF;
  TC const *s_row = static_cast<TC const *>(sin_ptr) + pos * HALF;
  for (int k = threadIdx.x; k < NUM_HEADS * ITEMS; k += blockDim.x) {
    int const h = k / ITEMS, j = k % ITEMS, head = h * HEAD_DIM;
    if (j < PASS) {
      out[head + j] = merged(h, head + j);
      continue;
    }
    int const i = j - PASS;
    int const ia = PASS + (INTERLEAVED ? 2 * i : i);
    int const ib = PASS + (INTERLEAVED ? 2 * i + 1 : i + HALF);
    float const c = static_cast<float>(c_row[i]);
    float const s = static_cast<float>(s_row[i]);
    float const a = static_cast<float>(merged(h, head + ia));
    float const b = static_cast<float>(merged(h, head + ib));
    out[head + ia] = static_cast<T>(a * c + b * s);
    out[head + ib] = static_cast<T>(b * c - a * s);
  }
}

} // namespace kernel
