// SuperInfer task for the copied Mirage runtime (Apache-2.0); see NOTICE.
#pragma once
#include "v41_kv_gather_hopper.cuh"
#include "v41_swa_kv_store_hopper.cuh"

// ================= DeepSeek-V4.1 sliding-window KV store + row gather ========
//
// v41_swa_kv_store then v41_kv_gather as one task per gather task (patch 0039): one plan hop fewer per layer. The
// gather's grid and operands are kept (grid (chunks, R), offset row | chunk << 16, the causal and the block paths,
// BLOCK_SLOTS); the store's operands are added:
//   input   T  [ROWS, IN_STRIDE]   q_a_kv; the KV row is the HEAD_DIM lanes from KV_OFFSET
//   weight  T  [HEAD_DIM]          kv_norm
//   cos,sin TC [max_position, ROTARY_DIM / 2]
// and the store's buffer is written here: the ring (swa, STORE_SLOTS = WINDOW), or with BLOCK_SLOTS the DSpark
// block buffer (block, STORE_SLOTS = BLOCK_SLOTS), slot pos % STORE_SLOTS.
// The pass's rows reach other tasks only through those buffers, which no task can wait for here, so each task
// computes the records of the pass's rows its chunk reads (kv_norm, RoPE, E4M3/UE8M0-32: v41_swa_kv_store's code,
// so the same bytes) into shared memory and the gather reads them from there (pass_records); the window before the
// pass and the compressed rows come from the ring and cache_c as before. Chunk 0 of row t stores row t's record,
// so each row is stored once. A store never lands on a slot a gather of the same pass reads: the ring holds
// SLIDING + R_MAX >= SLIDING + ROWS slots, and the block buffer is read only through pass_records.
// The pass's records: with interleaved RoPE (the release) a warp per row (v41_kv_record_warp, one barrier), else
// the rows one at a time with the block-wide helpers.
// Shared memory: ROWS * RECORD + (HEAD_DIM + 32) * 4 bytes. blockDim.x a multiple of 32.

namespace kernel {

template <typename T,
          typename TC,
          int HEAD_DIM,
          int ROTARY_DIM,
          int IN_STRIDE,
          int KV_OFFSET,
          bool INTERLEAVED,
          int ROWS,
          int WINDOW,
          int WINDOW_ROWS,
          int TOPK,
          int NUM_C_SLOTS,
          int PAGE_SIZE,
          int SLIDING,
          bool BLOCK,
          int CHUNK_ROWS,
          int BLOCK_SLOTS = 0>
__device__ __forceinline__ void
    v41_swa_store_gather_hopper_impl(void const *input_ptr,
                                     void const *weight_ptr,
                                     void const *cos_ptr,
                                     void const *sin_ptr,
                                     void *swa_ptr,
                                     void const *topk_ptr,
                                     void const *cache_c_ptr,
                                     void *block_ptr,
                                     void *rows_ptr,
                                     void *valid_ptr,
                                     int const *pos_base,
                                     int const *qo_indptr_buffer_ptr,
                                     int const *paged_kv_indptr_buffer_ptr,
                                     int const *paged_kv_last_page_len_buffer_ptr,
                                     float eps,
                                     int offset) {
  static_assert(KV_OFFSET + HEAD_DIM <= IN_STRIDE, "");
  constexpr int RECORD = HEAD_DIM + HEAD_DIM / 32;
  constexpr int STORE_SLOTS = BLOCK_SLOTS > 0 ? BLOCK_SLOTS : WINDOW;
  static_assert(RECORD % 16 == 0 || HEAD_DIM % 512 != 0, "");
  extern __shared__ char smem[];
  uint8_t *pass = reinterpret_cast<uint8_t *>(smem);  // [ROWS, RECORD]
  float *row_f = reinterpret_cast<float *>(smem + (ROWS * RECORD + 15) / 16 * 16);
  float *scratch = row_f + HEAD_DIM;
  T const *input = static_cast<T const *>(input_ptr);
  uint8_t *store = static_cast<uint8_t *>(BLOCK_SLOTS > 0 ? block_ptr : swa_ptr);
  int const row = offset & 0xffff, chunk = offset >> 16;

  int num_tokens, kv_len;
  v41_step<PAGE_SIZE>(pos_base, ROWS, qo_indptr_buffer_ptr, paged_kv_indptr_buffer_ptr,
                      paged_kv_last_page_len_buffer_ptr, num_tokens, kv_len);
  if (row >= num_tokens) {
    return;
  }
  // the gather's window, as v41_kv_gather computes it
  int const len = BLOCK ? kv_len : kv_len - num_tokens + row + 1;
  int const n = min(min(WINDOW_ROWS, BLOCK_SLOTS > 0 ? WINDOW_ROWS : WINDOW),
                    min(BLOCK ? SLIDING + num_tokens : SLIDING, len));
  int const first = kv_len - num_tokens; // the pass's first position
  // the pass rows this chunk reads: window rows [lo, hi) are positions len - n + r
  int const lo = chunk * CHUNK_ROWS, hi = min(min(lo + CHUNK_ROWS, WINDOW_ROWS), n);
  int const t_lo = max(0, len - n + lo - first), t_hi = max(t_lo, len - n + hi - first);
  if constexpr (INTERLEAVED) { // a warp per row, v41_kv_record_warp
    // the warp index from lane 0: warp-uniform, so the shuffles inline (C7509)
    int const warp = __shfl_sync(0xffffffff, threadIdx.x / 32, 0), num_warps = blockDim.x / 32;
    for (int t = warp; t < num_tokens; t += num_warps) {
      if ((chunk == 0 && t == row) || (t >= t_lo && t < t_hi)) {
        v41_kv_record_warp<T, TC, HEAD_DIM, ROTARY_DIM>(
            input + t * IN_STRIDE + KV_OFFSET, static_cast<T const *>(weight_ptr),
            static_cast<TC const *>(cos_ptr), static_cast<TC const *>(sin_ptr),
            first + t, eps, pass + t * RECORD);
      }
    }
    __syncthreads();
  }
  for (int t = 0; t < (INTERLEAVED ? 0 : num_tokens); ++t) { // uniform over the block: every thread runs each store
    bool const own = chunk == 0 && t == row;
    if (!(own || (t >= t_lo && t < t_hi))) {
      continue;
    }
    // v41_swa_kv_store_hopper_impl's row t
    T const *kv = input + t * IN_STRIDE + KV_OFFSET;
    for (int i = threadIdx.x; i < HEAD_DIM; i += blockDim.x) {
      row_f[i] = static_cast<float>(kv[i]);
    }
    __syncthreads();
    v41_rmsnorm_inplace<T, HEAD_DIM>(row_f, static_cast<T const *>(weight_ptr), eps, scratch);
    v41_rope_inplace<T, TC, 1, HEAD_DIM, ROTARY_DIM, INTERLEAVED>(
        row_f, static_cast<TC const *>(cos_ptr), static_cast<TC const *>(sin_ptr), first + t);
    v41_store_record<HEAD_DIM>(row_f, pass + t * RECORD);
    __syncthreads();
  }
  if (chunk == 0) { // row's record into the store's buffer, once per row
    uint8_t *dst = store + ((first + row) % STORE_SLOTS) * RECORD;
    for (int i = threadIdx.x; i < RECORD; i += blockDim.x) {
      dst[i] = pass[row * RECORD + i];
    }
  }
  v41_kv_gather_hopper_impl<T, HEAD_DIM, WINDOW, WINDOW_ROWS, TOPK, NUM_C_SLOTS, PAGE_SIZE, SLIDING, BLOCK,
                            CHUNK_ROWS, BLOCK_SLOTS>(
      swa_ptr, topk_ptr, cache_c_ptr, block_ptr, rows_ptr, valid_ptr, pos_base, ROWS, qo_indptr_buffer_ptr,
      paged_kv_indptr_buffer_ptr, paged_kv_last_page_len_buffer_ptr, offset, pass);
}

} // namespace kernel
