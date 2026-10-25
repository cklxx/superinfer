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
// Shared memory: HEADS * HEAD_DIM * 4 bytes. blockDim.x a multiple of 32.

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
  extern __shared__ char smem[];
  float *rows = reinterpret_cast<float *>(smem);
  T const *q_in = static_cast<T const *>(q_in_ptr);
  T const *w_in = static_cast<T const *>(w_in_ptr);
  uint8_t *q_out = static_cast<uint8_t *>(q_out_ptr);
  float *w_out = static_cast<float *>(w_out_ptr);
  int const warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  int const num_warps = blockDim.x / 32;

  int num_tokens, kv_len;
  v41_step<PAGE_SIZE>(qo_indptr_buffer_ptr, paged_kv_indptr_buffer_ptr,
                      paged_kv_last_page_len_buffer_ptr, num_tokens, kv_len);
  for (int t = 0; t < num_tokens; ++t) {
    int const pos = kv_len - num_tokens + t;
    for (int i = threadIdx.x; i < HEADS * HEAD_DIM; i += blockDim.x) {
      rows[i] = static_cast<float>(q_in[t * HEADS * HEAD_DIM + i]);
    }
    __syncthreads();
    v41_rope_inplace<T, TC, HEADS, HEAD_DIM, ROTARY_DIM, INTERLEAVED>(
        rows, static_cast<TC const *>(cos_ptr),
        static_cast<TC const *>(sin_ptr), pos);
    for (int h = warp; h < HEADS; h += num_warps) {
      float const sf = v41_cast_row_warp<HEAD_DIM>(
          rows + h * HEAD_DIM, q_out + (t * HEADS + h) * HEAD_DIM);
      if (lane == 0) {
        w_out[t * HEADS + h] = static_cast<float>(w_in[t * HEADS + h]) * sf;
      }
    }
    __syncthreads();
  }
}

} // namespace kernel
