// SuperInfer task for the copied Mirage runtime (Apache-2.0); see NOTICE.
#pragma once
#include "v41_kv_common_hopper.cuh"

// ================= DeepSeek-V4.1 attention row gather ========================
//
// Reference: deepinfer/model_executor/models/v4_modules/attn.py:663
// `_decode_attention`: decode_mla_mqa_sparse reads the sliding-window records
// (key_cache=swa_cache, indices_in_kvcache=kv_swa_index) and, on a sparse
// layer, the top-k compressed records (key_cache_extra=ca_cache,
// indices_in_kvcache_extra=kv_ca_index), each dequantized
// (superinfer/mpk/builders/v41_attention.py `_selected`). This task writes
// them, dequantized, as the rows v41_sparse_mla_split attends over.
//
// Layout, one task per token row of the pass (grid.y; one task at R = 1):
//   swa     uint8 [WINDOW, RECORD]            ring, slot pos % WINDOW
//   topk    int32 [TOPK]                      this row's logical compressed
//                                             positions, -1 = none (nullptr
//                                             if TOPK == 0)
//   cache_c uint8 [NUM_C_SLOTS, RECORD]       compressed records in logical
//                                             order (nullptr if TOPK == 0)
//   rows    T     [WINDOW_ROWS + TOPK, HEAD_DIM]   this row's
//   valid   int32 [WINDOW_ROWS + TOPK]        1 where rows holds a record the
//                                             query sees, else 0 (and rows 0)
//   pos_base int32 [1] or nullptr            the DSpark draft pass: ROWS
//                                             rows at pos_base[0] + t
//                                             (v41_step, patch 0026)
//   row     int                               the row t of the pass
// RECORD = HEAD_DIM + HEAD_DIM / 32 ([E4M3 codes | UE8M0 per 32 lanes]).
// Row t's position is p_t = kv_len - num_tokens + t: the store has written
// the whole pass, and row t attends up to p_t only (causal inside the pass;
// docs/reports/dspark-multirow.md). Rows [0, n) are the last
// n = min(SLIDING, p_t + 1) positions ending at p_t, oldest first; row
// WINDOW_ROWS + j is compressed position topk[j]. SLIDING is the model's
// sliding window, WINDOW_ROWS the rows the plan holds (>= SLIDING; a padded
// width's tail is invalid; the width may pass the ring, the window may not:
// n is also capped at WINDOW, so a ring slot is never read twice). BLOCK (the DSpark draft block, CPU
// dspark_executor.block): every row sees the same rows, the last
// n = min(SLIDING + num_tokens, kv_len) positions, i.e. the committed context
// window and the whole block, bidirectionally. A row t >= num_tokens (a
// pass shorter than the plan's rows, a decode step through an R-row plan)
// returns at once, as do the split and merge of that row. A window row past
// n, and a top-k entry that is -1 or outside the cache, is written as zeros
// with valid 0: the split skips it, as the CPU reference gathers only the rows
// that exist (adapters/cpu/runtime.py _kv_gather).
// No shared memory. Any blockDim.x.

namespace kernel {

template <typename T,
          int HEAD_DIM,
          int WINDOW,
          int WINDOW_ROWS,
          int TOPK,
          int NUM_C_SLOTS,
          int PAGE_SIZE,
          int SLIDING,
          bool BLOCK>
__device__ __forceinline__ void
    v41_kv_gather_hopper_impl(void const *swa_ptr,
                              void const *topk_ptr,
                              void const *cache_c_ptr,
                              void *rows_ptr,
                              void *valid_ptr,
                              int const *pos_base,
                              int pass_rows,
                              int const *qo_indptr_buffer_ptr,
                              int const *paged_kv_indptr_buffer_ptr,
                              int const *paged_kv_last_page_len_buffer_ptr,
                              int row) {
  static_assert(SLIDING <= WINDOW_ROWS && SLIDING <= WINDOW, "");
  constexpr int RECORD = HEAD_DIM + HEAD_DIM / 32;
  uint8_t const *swa = static_cast<uint8_t const *>(swa_ptr);
  int const *topk = static_cast<int const *>(topk_ptr);
  uint8_t const *cache_c = static_cast<uint8_t const *>(cache_c_ptr);
  T *rows = static_cast<T *>(rows_ptr);
  int *valid = static_cast<int *>(valid_ptr);

  int num_tokens, kv_len;
  v41_step<PAGE_SIZE>(pos_base, pass_rows, qo_indptr_buffer_ptr,
                      paged_kv_indptr_buffer_ptr,
                      paged_kv_last_page_len_buffer_ptr, num_tokens, kv_len);
  if (row >= num_tokens) {
    return;
  }
  // the window ends at len (exclusive): the row's own position, or the block's
  int const len = BLOCK ? kv_len : kv_len - num_tokens + row + 1;
  int const n = min(min(WINDOW_ROWS, WINDOW),
                    min(BLOCK ? SLIDING + num_tokens : SLIDING, len));
  for (int k = threadIdx.x; k < (WINDOW_ROWS + TOPK) * HEAD_DIM;
       k += blockDim.x) {
    int const r = k / HEAD_DIM, d = k % HEAD_DIM;
    uint8_t const *record = nullptr;
    if (r < WINDOW_ROWS) {
      if (r < n) {
        record = swa + ((len - n + r) % WINDOW) * RECORD;
      }
    } else {
      int const c = topk[r - WINDOW_ROWS];
      if (c >= 0 && c < NUM_C_SLOTS) {
        record = cache_c + c * RECORD;
      }
    }
    rows[k] = static_cast<T>(record ? v41_record_value<HEAD_DIM>(record, d)
                                    : 0.0f);
    if (d == 0) {
      valid[r] = record != nullptr;
    }
  }
}

} // namespace kernel
