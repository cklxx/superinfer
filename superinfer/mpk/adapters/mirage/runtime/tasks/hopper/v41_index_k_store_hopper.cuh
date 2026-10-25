// SuperInfer task for the copied Mirage runtime (Apache-2.0); see NOTICE.
#pragma once
#include "v41_kv_common_hopper.cuh"

// ================= DeepSeek-V4.1 index-K store ===============================
//
// Reference: deepinfer/model_executor/models/v4_modules/index_attn.py:221
// `store_index_kv`: the KProject output (indexer.wk on the compressor's
// post-norm, pre-RoPE row) through fused_norm_rope_hadamard_cast_store_kvcache
// with NormArgs(indexer.k_norm), RoPE on the last ROTARY_DIM lanes at
// positions_c (compressed index * RATIO, input_metadata.py positions_c), E4M3
// with one fp32 power-of-two scale per token (FP8_FLOAT32_SF_INDEX_KV_FORMAT),
// stored at the compressed index. A token stores only when it completes a
// compressed row: (pos + 1) % RATIO == 0. Helpers: v41_kv_common_hopper.cuh.
//
// Layout, one task (grid 1):
//   k_in    T     [num_tokens, HEAD_DIM]   indexer.wk(kv_c)
//   weight  T     [HEAD_DIM]               indexer.k_norm
//   cos,sin TC    [max_position, ROTARY_DIM / 2]
//   k_out   uint8 [NUM_SLOTS, HEAD_DIM]    E4M3FN codes, logical order
//   k_scale fp32  [NUM_SLOTS]
// Shared memory: (HEAD_DIM + 32) * 4 bytes. blockDim.x a multiple of 32.

namespace kernel {

template <typename T,
          typename TC,
          int HEAD_DIM,
          int ROTARY_DIM,
          int RATIO,
          int NUM_SLOTS,
          int PAGE_SIZE,
          bool INTERLEAVED>
__device__ __forceinline__ void
    v41_index_k_store_hopper_impl(void const *k_in_ptr,
                                  void const *weight_ptr,
                                  void const *cos_ptr,
                                  void const *sin_ptr,
                                  void *k_out_ptr,
                                  void *k_scale_ptr,
                                  int const *qo_indptr_buffer_ptr,
                                  int const *paged_kv_indptr_buffer_ptr,
                                  int const *paged_kv_last_page_len_buffer_ptr,
                                  float eps) {
  extern __shared__ char smem[];
  float *row = reinterpret_cast<float *>(smem);
  float *scratch = row + HEAD_DIM;
  T const *k_in = static_cast<T const *>(k_in_ptr);
  uint8_t *k_out = static_cast<uint8_t *>(k_out_ptr);
  float *k_scale = static_cast<float *>(k_scale_ptr);

  int num_tokens, kv_len;
  v41_step<PAGE_SIZE>(qo_indptr_buffer_ptr, paged_kv_indptr_buffer_ptr,
                      paged_kv_last_page_len_buffer_ptr, num_tokens, kv_len);
  for (int t = 0; t < num_tokens; ++t) {
    int const pos = kv_len - num_tokens + t;
    int const c = pos / RATIO;
    if ((pos + 1) % RATIO != 0 || c >= NUM_SLOTS) {
      continue;
    }
    for (int i = threadIdx.x; i < HEAD_DIM; i += blockDim.x) {
      row[i] = static_cast<float>(k_in[t * HEAD_DIM + i]);
    }
    __syncthreads();
    v41_rmsnorm_inplace<T, HEAD_DIM>(row, static_cast<T const *>(weight_ptr),
                                     eps, scratch);
    v41_rope_inplace<T, TC, 1, HEAD_DIM, ROTARY_DIM, INTERLEAVED>(
        row, static_cast<TC const *>(cos_ptr), static_cast<TC const *>(sin_ptr),
        c * RATIO);
    if (threadIdx.x < 32) {
      float const sf = v41_cast_row_warp<HEAD_DIM>(row, k_out + c * HEAD_DIM);
      if (threadIdx.x == 0) {
        k_scale[c] = sf;
      }
    }
    __syncthreads();
  }
}

} // namespace kernel
