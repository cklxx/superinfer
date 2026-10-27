// SuperInfer task for the copied Mirage runtime (Apache-2.0); see NOTICE.
#pragma once
#include "v41_kv_common_hopper.cuh"

// ================= DeepSeek-V4.1 index query prep ============================
//
// Reference: deepinfer/model_executor/models/v4_modules/index_attn.py:252
// `_quantize_q`: RoPE on the last ROTARY_DIM lanes of each index head at the
// token's position (rope_offset = head_dim - rope_dim), then E4M3 with one fp32
// power-of-two scale per head (FP8_FLOAT32_SF_INDEX_KV_FORMAT: 128 elements
// per scale, round_sf); then :56 `non_mx_index_query` folds the scales into
// the head weights: w = float(weights_proj(x)) * q_scale. Helpers and
// rounding: v41_kv_common_hopper.cuh.
//
// Layout, one task (grid 1):
//   q_in    T     [num_tokens, HEADS * HEAD_DIM]   indexer.wq_b(q_a_norm)
//   w_in    T     [num_tokens, HEADS]              indexer.weights_proj(x)
//   cos,sin TC    [max_position, ROTARY_DIM / 2]
//   q_out   uint8 [num_tokens, HEADS * HEAD_DIM]   E4M3FN codes
//   w_out   fp32  [num_tokens, HEADS]
// No shared memory (wire still reserves HEADS * HEAD_DIM * 4 bytes). blockDim.x a multiple
// of 32; warps take (token, head) rows, each lane 4 consecutive lanes of one in registers.

namespace kernel {

template <typename T,
          typename TC,
          int HEADS,
          int HEAD_DIM,
          int ROTARY_DIM,
          int PAGE_SIZE,
          bool INTERLEAVED>
__device__ __forceinline__ void
    v41_index_q_prep_hopper_impl(void const *q_in_ptr,
                                 void const *w_in_ptr,
                                 void const *cos_ptr,
                                 void const *sin_ptr,
                                 void *q_out_ptr,
                                 void *w_out_ptr,
                                 int const *qo_indptr_buffer_ptr,
                                 int const *paged_kv_indptr_buffer_ptr,
                                 int const *paged_kv_last_page_len_buffer_ptr) {
  static_assert(ROTARY_DIM % 2 == 0 && ROTARY_DIM <= HEAD_DIM, "");
  static_assert(HEAD_DIM == 128 && (HEAD_DIM - ROTARY_DIM) % 4 == 0 && sizeof(T) == 2,
                "a lane holds 4 consecutive lanes of a 128-lane head");
  static_assert(INTERLEAVED, "a rotated pair (2i, 2i + 1) sits in one lane's 4");
  constexpr int HALF = ROTARY_DIM / 2;
  constexpr int OFFSET = HEAD_DIM - ROTARY_DIM;
  constexpr int BATCH = 4; // (token, head) rows a warp has in flight
  T const *q_in = static_cast<T const *>(q_in_ptr);
  T const *w_in = static_cast<T const *>(w_in_ptr);
  TC const *cos_table = static_cast<TC const *>(cos_ptr);
  TC const *sin_table = static_cast<TC const *>(sin_ptr);
  uint8_t *q_out = static_cast<uint8_t *>(q_out_ptr);
  float *w_out = static_cast<float *>(w_out_ptr);
  int const warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  int const num_warps = blockDim.x / 32;

  int num_tokens, kv_len;
  v41_step<PAGE_SIZE>(qo_indptr_buffer_ptr, paged_kv_indptr_buffer_ptr,
                      paged_kv_last_page_len_buffer_ptr, num_tokens, kv_len);
  // warps take (token, head) rows, BATCH at a time, each lane 4 consecutive lanes of a row in registers: the R rows
  // run side by side, with no shared memory and no block barrier
  int const pairs = num_tokens * HEADS;
  for (int k0 = warp * BATCH; k0 < pairs; k0 += num_warps * BATCH) {
    // every load of the BATCH rows first (q, the row's cos/sin, w), then the arithmetic
    float v[BATCH][4], cs[BATCH][2][2], wk[BATCH];
#pragma unroll
    for (int b = 0; b < BATCH; ++b) {
      int const k = k0 + b;
      if (k < pairs) {
        uint2 const raw = *reinterpret_cast<uint2 const *>(q_in + k * HEAD_DIM + 4 * lane);
        T const *x = reinterpret_cast<T const *>(&raw);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          v[b][j] = static_cast<float>(x[j]);
        }
        int const pos = kv_len - num_tokens + k / HEADS;
        if (4 * lane >= OFFSET) {
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            int const i = (4 * lane + 2 * j - OFFSET) / 2;
            cs[b][j][0] = static_cast<float>(cos_table[pos * HALF + i]);
            cs[b][j][1] = static_cast<float>(sin_table[pos * HALF + i]);
          }
        }
        wk[b] = lane == 0 ? static_cast<float>(w_in[k]) : 0.0f;
      } else { // past the step's rows: computed on zeros, not stored
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          v[b][j] = 0.0f;
        }
        cs[b][0][0] = cs[b][0][1] = cs[b][1][0] = cs[b][1][1] = wk[b] = 0.0f;
      }
    }
    // the BATCH rows side by side: RoPE, then every row's amax reduced in one shuffle sequence, then the codes
    float amax[BATCH];
#pragma unroll
    for (int b = 0; b < BATCH; ++b) {
      if (4 * lane >= OFFSET) { // v41_rope_inplace on this lane's pairs
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          float const c = cs[b][j][0], s = cs[b][j][1];
          float const a = v[b][2 * j], bb = v[b][2 * j + 1];
          v[b][2 * j] = v41_round<T>(a * c - bb * s);
          v[b][2 * j + 1] = v41_round<T>(a * s + bb * c);
        }
      }
      amax[b] = 0.0f; // v41_cast_row_warp: one power-of-two scale over the row
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        amax[b] = fmaxf(amax[b], fabsf(v[b][j]));
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o /= 2) {
#pragma unroll
      for (int b = 0; b < BATCH; ++b) {
        amax[b] = fmaxf(amax[b], __shfl_xor_sync(0xffffffff, amax[b], o));
      }
    }
#pragma unroll
    for (int b = 0; b < BATCH; ++b) {
      int const k = k0 + b;
      float const sf = v41_pow2_scale(amax[b]);
      float const inv = 1.0f / sf;
      uint32_t codes = 0;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        codes |= static_cast<uint32_t>(v41_to_e4m3(v[b][j] * inv)) << (8 * j);
      }
      if (k < pairs) {
        *reinterpret_cast<uint32_t *>(q_out + k * HEAD_DIM + 4 * lane) = codes;
        if (lane == 0) {
          w_out[k] = wk[b] * sf;
        }
      }
    }
  }
}

} // namespace kernel
