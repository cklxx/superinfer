// SuperInfer task for the copied Mirage runtime (Apache-2.0); see NOTICE.
#pragma once
#include "v41_kv_common_hopper.cuh"
#include <math.h>

// ================= DeepSeek-V4.1 KV compressor ===============================
//
// Reference: deepinfer/model_executor/models/v4_modules/compress.py:82
// `forward_pre_norm` and :131 `forward_store_kv_cache`, decode path:
//   C1 (RATIO 1): the A projection is the compressed row, every token.
//   C2 (RATIO 2): every token writes [score | latent] (Gate | A) into the state
//     ring at pos % STATE_SLOTS; a token with pos % RATIO == RATIO - 1 ends a block
//     and the row is sum_j latent_j * softmax_j(score_j), per lane, over the
//     block (deepinfer/model_executor/layers/tilelang_ops/compress.py:213
//     compress_and_update_state_decode_ref), rounded to T.
// Then fused_norm_rope_hadamard_cast_store_kvcache: RMSNorm by
// compressor.norm (kv_c, the post-norm pre-RoPE row KProject reads,
// out_stage "norm"), RoPE on the last ROTARY_DIM lanes at positions_c =
// compressed index * RATIO, E4M3 with one UE8M0 scale per 32 lanes, stored at
// the compressed index. Helpers and rounding: v41_kv_common_hopper.cuh.
// STATE_SLOTS = RATIO + R_MAX for a multi-row verify pass: a rejected row's
// state then never lands on a committed member of an open block
// (docs/reports/dspark-multirow.md, rollback).
//
// Layout, one task (grid 1):
//   proj    T     [num_tokens, PROJ]          PROJ = 2 * HEAD_DIM (C2,
//                                             [Gate | A]) or HEAD_DIM (C1)
//   weight  T     [HEAD_DIM]                  compressor.norm
//   cos,sin TC    [max_position, ROTARY_DIM / 2]
//   state   fp32  [STATE_SLOTS, 2, HEAD_DIM]  C2 only (nullptr for C1)
//   cache_c uint8 [NUM_SLOTS, HEAD_DIM + HEAD_DIM / 32]   logical order
//   kv_c    T     [num_tokens, HEAD_DIM]      written for a completing token
// Shared memory: (HEAD_DIM + 32) * 4 bytes. blockDim.x a multiple of 32.

namespace kernel {

template <typename T,
          typename TC,
          int HEAD_DIM,
          int ROTARY_DIM,
          int RATIO,
          int STATE_SLOTS,
          int NUM_SLOTS,
          int PAGE_SIZE,
          bool INTERLEAVED>
__device__ __forceinline__ void
    v41_kv_compress_hopper_impl(void const *proj_ptr,
                                void const *weight_ptr,
                                void const *cos_ptr,
                                void const *sin_ptr,
                                void *state_ptr,
                                void *cache_c_ptr,
                                void *kv_c_ptr,
                                int const *qo_indptr_buffer_ptr,
                                int const *paged_kv_indptr_buffer_ptr,
                                int const *paged_kv_last_page_len_buffer_ptr,
                                float eps,
                                int const *cap_rows = nullptr) {
  static_assert(RATIO == 1 || RATIO == 2, "C1 and C2 only (compress.py:75)");
  static_assert(STATE_SLOTS >= RATIO, "the ring holds a whole block");
  constexpr int PROJ = RATIO > 1 ? 2 * HEAD_DIM : HEAD_DIM;
  constexpr int RECORD = HEAD_DIM + HEAD_DIM / 32;
  extern __shared__ char smem[];
  float *row = reinterpret_cast<float *>(smem);
  float *scratch = row + HEAD_DIM;
  T const *proj = static_cast<T const *>(proj_ptr);
  float *state = static_cast<float *>(state_ptr);
  uint8_t *cache_c = static_cast<uint8_t *>(cache_c_ptr);
  T *kv_c = static_cast<T *>(kv_c_ptr);

  int num_tokens, kv_len;
  v41_step<PAGE_SIZE>(qo_indptr_buffer_ptr, paged_kv_indptr_buffer_ptr,
                      paged_kv_last_page_len_buffer_ptr, num_tokens, kv_len);
  // the confidence cap (patch 0051), as the index K store's: the kept rows only, positions from the full count
  int const cap = cap_rows != nullptr ? cap_rows[0] : 0;
  int const stored = cap > 0 ? min(cap, num_tokens) : num_tokens;
  for (int t = 0; t < stored; ++t) {
    int const pos = kv_len - num_tokens + t;
    T const *p = proj + t * PROJ;
    bool const ends = pos % RATIO == RATIO - 1;
    int const c = pos / RATIO;
    for (int d = threadIdx.x; d < HEAD_DIM; d += blockDim.x) {
      if constexpr (RATIO > 1) {
        // this lane's score and latent into the ring; the same thread reads
        // the lane back for every slot of the block
        float *slot = state + (pos % STATE_SLOTS) * 2 * HEAD_DIM;
        float const *block[RATIO];  // the block's members, oldest first
#pragma unroll
        for (int j = 0; j < RATIO; ++j) {
          block[j] = state + ((c * RATIO + j) % STATE_SLOTS) * 2 * HEAD_DIM;
        }
        slot[d] = static_cast<float>(p[d]);
        slot[HEAD_DIM + d] = static_cast<float>(p[HEAD_DIM + d]);
        if (ends) {
          float m = -INFINITY;
#pragma unroll
          for (int j = 0; j < RATIO; ++j) {
            m = fmaxf(m, block[j][d]);
          }
          float sum = 0.0f;
#pragma unroll
          for (int j = 0; j < RATIO; ++j) {
            sum += expf(block[j][d] - m);
          }
          float acc = 0.0f;
#pragma unroll
          for (int j = 0; j < RATIO; ++j) {
            float const w = expf(block[j][d] - m) / sum;
            acc = fmaf(block[j][HEAD_DIM + d], w, acc);
          }
          row[d] = v41_round<T>(acc);
        }
      } else {
        row[d] = static_cast<float>(p[d]);
      }
    }
    if (!ends || c >= NUM_SLOTS) {
      __syncthreads();
      continue;
    }
    __syncthreads();
    v41_rmsnorm_inplace<T, HEAD_DIM>(row, static_cast<T const *>(weight_ptr),
                                     eps, scratch);
    for (int d = threadIdx.x; d < HEAD_DIM; d += blockDim.x) {
      kv_c[t * HEAD_DIM + d] = static_cast<T>(row[d]);
    }
    v41_rope_inplace<T, TC, 1, HEAD_DIM, ROTARY_DIM, INTERLEAVED>(
        row, static_cast<TC const *>(cos_ptr), static_cast<TC const *>(sin_ptr),
        c * RATIO);
    v41_store_record<HEAD_DIM>(row, cache_c + c * RECORD);
    __syncthreads();
  }
}

} // namespace kernel
