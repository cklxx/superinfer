// SuperInfer task for the copied Mirage runtime (Apache-2.0); see NOTICE.
#pragma once
#include "v41_kv_common_hopper.cuh"

// ================= DeepSeek-V4.1 index-K store ===============================
//
// Reference: the release's inference/model.py Indexer.forward (1bae0e1): the
// KProject output (indexer.wk on the compressor's post-norm, pre-RoPE row)
// through indexer.k_norm (RMSNorm), RoPE on the last ROTARY_DIM lanes at the
// compressed index * RATIO (no FMA: v41_rope_pair_rn), then
// fp4_act_quant(k, 32): FP4 per 32 elements with E8M0 scales in the index
// byte layout (v41_fp4_pack_warp), stored at the compressed index. A token
// stores only when it completes a compressed row: (pos + 1) % RATIO == 0. As
// adapters/cpu/runtime.py _index_k_store. Helpers: v41_kv_common_hopper.cuh.
//
// Layout, one task (grid 1):
//   k_in    T     [num_tokens, HEAD_DIM]   indexer.wk(kv_c)
//   weight  T     [HEAD_DIM]               indexer.k_norm
//   cos,sin TC    [max_position, ROTARY_DIM / 2]
//   k_out   uint8 [NUM_SLOTS, HEAD_DIM]    index byte layout, logical order
//   k_scale fp32  [NUM_SLOTS]              not written (the scales are in k_out)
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
                                  float eps,
                                  int const *cap_rows = nullptr) {
  static_assert(HEAD_DIM == 128 && INTERLEAVED && (HEAD_DIM - ROTARY_DIM) % 4 == 0,
                "a lane holds 4 consecutive lanes of the 128-lane row, its rotated pairs among them");
  constexpr int HALF = ROTARY_DIM / 2;
  constexpr int OFFSET = HEAD_DIM - ROTARY_DIM;
  extern __shared__ char smem[];
  float *row = reinterpret_cast<float *>(smem);
  float *scratch = row + HEAD_DIM;
  T const *k_in = static_cast<T const *>(k_in_ptr);
  uint8_t *k_out = static_cast<uint8_t *>(k_out_ptr);
  (void)k_scale_ptr;
  TC const *cos_table = static_cast<TC const *>(cos_ptr);
  TC const *sin_table = static_cast<TC const *>(sin_ptr);

  int num_tokens, kv_len;
  v41_step<PAGE_SIZE>(qo_indptr_buffer_ptr, paged_kv_indptr_buffer_ptr,
                      paged_kv_last_page_len_buffer_ptr, num_tokens, kv_len);
  // the confidence cap (patch 0051): store only the kept rows. The positions stay computed from the full
  // num_tokens, so a kept row lands where it always did and a row past the cap writes nothing.
  int const cap = cap_rows != nullptr ? cap_rows[0] : 0;
  int const stored = cap > 0 ? min(cap, num_tokens) : num_tokens;
  for (int t = 0; t < stored; ++t) {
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
    if (threadIdx.x < 32) { // warp 0: lane l holds lanes 4l .. 4l + 3 of the row
      int const lane = threadIdx.x;
      float v[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        v[j] = row[4 * lane + j];
      }
      if (4 * lane >= OFFSET) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          int const i = (4 * lane + 2 * j - OFFSET) / 2;
          v41_rope_pair_rn<T>(v[2 * j], v[2 * j + 1], static_cast<float>(cos_table[c * RATIO * HALF + i]),
                              static_cast<float>(sin_table[c * RATIO * HALF + i]));
        }
      }
      uint32_t const word = v41_fp4_pack_warp(v);
      *reinterpret_cast<uint32_t *>(k_out + c * HEAD_DIM + 4 * lane) = word;
    }
    __syncthreads();
  }
}

} // namespace kernel
