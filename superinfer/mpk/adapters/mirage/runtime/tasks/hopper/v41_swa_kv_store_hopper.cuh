// SuperInfer task for the copied Mirage runtime (Apache-2.0); see NOTICE.
#pragma once
#include "v41_kv_common_hopper.cuh"

// ================= DeepSeek-V4.1 sliding-window KV store =====================
//
// Reference: deepinfer/model_executor/models/v4_modules/attn.py:424
// `_prepare_swa_kv` (decode branch): fused_norm_rope_hadamard_cast_store_kvcache
// (:455) with NormArgs(kv_swa_norm), RoPE on the last qk_rope_head_dim lanes at
// the token's position, E4M3 with one UE8M0 scale per 32 lanes
// (swa_cache_num_per_channels, model_metadata_utils.py:39), no Hadamard,
// stored at swa slot pos % window (input_metadata.py slot_mapping_store_swa).
// Helpers and rounding: v41_kv_common_hopper.cuh.
//
// Layout, one task (grid 1):
//   input   T     [num_tokens, IN_STRIDE]   q_a_kv; the KV row is the HEAD_DIM
//                                           lanes from KV_OFFSET (Wkv.A after Wq.A)
//   weight  T     [HEAD_DIM]                kv_norm
//   cos,sin TC    [max_position, ROTARY_DIM / 2]
//   cache   uint8 [WINDOW, HEAD_DIM + HEAD_DIM / 32]   the request's ring of
//                 [codes | UE8M0 scales] records
// Shared memory: (HEAD_DIM + 32) * 4 bytes. blockDim.x a multiple of 32.

namespace kernel {

template <typename T,
          typename TC,
          int HEAD_DIM,
          int ROTARY_DIM,
          int IN_STRIDE,
          int KV_OFFSET,
          int WINDOW,
          int PAGE_SIZE,
          bool INTERLEAVED>
__device__ __forceinline__ void
    v41_swa_kv_store_hopper_impl(void const *input_ptr,
                                 void const *weight_ptr,
                                 void const *cos_ptr,
                                 void const *sin_ptr,
                                 void *cache_ptr,
                                 int const *qo_indptr_buffer_ptr,
                                 int const *paged_kv_indptr_buffer_ptr,
                                 int const *paged_kv_last_page_len_buffer_ptr,
                                 float eps) {
  static_assert(KV_OFFSET + HEAD_DIM <= IN_STRIDE, "");
  constexpr int RECORD = HEAD_DIM + HEAD_DIM / 32;
  extern __shared__ char smem[];
  float *row = reinterpret_cast<float *>(smem);
  float *scratch = row + HEAD_DIM;
  T const *input = static_cast<T const *>(input_ptr);
  uint8_t *cache = static_cast<uint8_t *>(cache_ptr);

  int num_tokens, kv_len;
  v41_step<PAGE_SIZE>(qo_indptr_buffer_ptr, paged_kv_indptr_buffer_ptr,
                      paged_kv_last_page_len_buffer_ptr, num_tokens, kv_len);
  for (int t = 0; t < num_tokens; ++t) {
    int const pos = kv_len - num_tokens + t;
    T const *kv = input + t * IN_STRIDE + KV_OFFSET;
    for (int i = threadIdx.x; i < HEAD_DIM; i += blockDim.x) {
      row[i] = static_cast<float>(kv[i]);
    }
    __syncthreads();
    v41_rmsnorm_inplace<T, HEAD_DIM>(row, static_cast<T const *>(weight_ptr),
                                     eps, scratch);
    v41_rope_inplace<T, TC, 1, HEAD_DIM, ROTARY_DIM, INTERLEAVED>(
        row, static_cast<TC const *>(cos_ptr), static_cast<TC const *>(sin_ptr),
        pos);
    v41_store_record<HEAD_DIM>(row, cache + (pos % WINDOW) * RECORD);
    __syncthreads();
  }
}

} // namespace kernel
