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
// Layout, one task per chunk of CHUNK_ROWS gathered rows (grid.x) and token row
// of the pass (grid.y): the task's offset is row | chunk << 16 (runtime.cc,
// task_metadata.merge_task_offset; patch 0029):
//   swa     uint8 [WINDOW, RECORD]            ring, slot pos % WINDOW
//   topk    int32 [TOPK]                      this row's logical compressed
//                                             positions, -1 = none (nullptr
//                                             if TOPK == 0)
//   cache_c uint8 [NUM_C_SLOTS, RECORD]       compressed records in logical
//                                             order (nullptr if TOPK == 0)
//   block   uint8 [BLOCK_SLOTS, RECORD]       the DSpark draft block's own
//                                             records, slot pos % BLOCK_SLOTS
//                                             (nullptr if BLOCK_SLOTS == 0)
//   rows    T     [CHUNK_ROWS, HEAD_DIM]      this row's, this chunk's
//   valid   int32 [CHUNK_ROWS]                1 where rows holds a record the
//                                             query sees, else 0 (and rows 0)
//   pos_base int32 [1] or nullptr            the DSpark draft pass: ROWS
//                                             rows at pos_base[0] + t
//                                             (v41_step, patch 0026)
//   offset  int                               row t of the pass | chunk << 16
// RECORD = HEAD_DIM + HEAD_DIM / 32 ([E4M3 codes | UE8M0 per 32 lanes]).
// Row t's position is p_t = kv_len - num_tokens + t: the store has written
// the whole pass, and row t attends up to p_t only (causal inside the pass;
// docs/reports/dspark-multirow.md). Rows [0, n) are the last
// n = min(SLIDING, p_t + 1) positions ending at p_t, oldest first; row
// WINDOW_ROWS + j is compressed position topk[j]. SLIDING is the model's
// sliding window, WINDOW_ROWS the rows the plan holds (>= SLIDING; a padded
// width's tail is invalid; the width may pass the ring, the window may not:
// n is also capped at WINDOW, so a ring slot is never read twice). BLOCK (the
// DSpark draft block, CPU _kv_gather with attrs["block"]): every row sees the
// same rows, the last
// n = min(SLIDING + num_tokens, kv_len) positions, i.e. the committed context
// window and the whole block, bidirectionally. With BLOCK_SLOTS > 0 the
// block's positions (kv_len - num_tokens ..) come from `block`, the window's
// from the ring (patch 0038): the draft pass stores its rows there, so they
// never enter the ring, and the ring's last writer is the store of the
// committed rows (the step graph's first shift), which the gather then waits
// for. A row t >= num_tokens (a
// pass shorter than the plan's rows, a decode step through an R-row plan)
// returns at once, as do the split and merge of that row. A window row past
// n, and a top-k entry that is -1 or outside the cache, is written as zeros
// with valid 0: the split skips it, as the CPU reference gathers only the rows
// that exist (adapters/cpu/runtime.py _kv_gather).
// A thread dequantizes 16 lanes of a record at a time: one 16 B load of E4M3
// codes, their UE8M0 byte, two 16 B stores, exactly as v41_record_value (a
// power-of-two scale is a multiply; ldexpf outside the normal exponents).
// That needs 16 B aligned records (RECORD = 33 * 16 at HEAD_DIM 512); other
// head dims take one lane at a time.
// pass_records (patch 0039, v41_swa_store_gather): the records of the pass's rows, row t at t * RECORD, which the
// fused store+gather computed itself; positions >= kv_len - num_tokens read them instead of the ring or the block
// buffer (the same bytes the store writes there). nullptr: as above.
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
          bool BLOCK,
          int CHUNK_ROWS,
          int BLOCK_SLOTS = 0>
__device__ __forceinline__ void
    v41_kv_gather_hopper_impl(void const *swa_ptr,
                              void const *topk_ptr,
                              void const *cache_c_ptr,
                              void const *block_ptr,
                              void *rows_ptr,
                              void *valid_ptr,
                              int const *pos_base,
                              int pass_rows,
                              int const *qo_indptr_buffer_ptr,
                              int const *paged_kv_indptr_buffer_ptr,
                              int const *paged_kv_last_page_len_buffer_ptr,
                              int offset,
                              uint8_t const *pass_records = nullptr) {
  static_assert(SLIDING <= WINDOW_ROWS && SLIDING <= WINDOW, "");
  static_assert(BLOCK_SLOTS == 0 || BLOCK, "a block buffer is the block's");
  static_assert((WINDOW_ROWS + TOPK) % CHUNK_ROWS == 0, "equal chunks");
  static_assert(HEAD_DIM % 32 == 0 && sizeof(T) == 2, "");
  constexpr int RECORD = HEAD_DIM + HEAD_DIM / 32;
  // 16 lanes per step when records stay 16 B aligned (HEAD_DIM % 512 == 0);
  // else one lane per step (the same values, scalar)
  constexpr bool VECTOR = RECORD % 16 == 0;
  constexpr int VEC = VECTOR ? 16 : 1, PER_ROW = HEAD_DIM / VEC;
  int const row = offset & 0xffff, chunk = offset >> 16;
  uint8_t const *swa = static_cast<uint8_t const *>(swa_ptr);
  int const *topk = static_cast<int const *>(topk_ptr);
  uint8_t const *cache_c = static_cast<uint8_t const *>(cache_c_ptr);
  uint8_t const *block = static_cast<uint8_t const *>(block_ptr);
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
  // the ring holds every position read (n <= WINDOW), or with a block buffer
  // the window part (<= SLIDING <= WINDOW) and the buffer the block's
  int const n = min(min(WINDOW_ROWS, BLOCK_SLOTS > 0 ? WINDOW_ROWS : WINDOW),
                    min(BLOCK ? SLIDING + num_tokens : SLIDING, len));
  int const first_block = kv_len - num_tokens; // the block's first position
  for (int u = threadIdx.x; u < CHUNK_ROWS * PER_ROW; u += blockDim.x) {
    int const lr = u / PER_ROW, j = u % PER_ROW;
    int const r = chunk * CHUNK_ROWS + lr; // the row of the whole gather
    uint8_t const *record = nullptr;
    if (r < WINDOW_ROWS) {
      if (r < n) {
        int const q = len - n + r; // the position
        record = pass_records != nullptr && q >= first_block
                     ? pass_records + (q - first_block) * RECORD
                 : BLOCK_SLOTS > 0 && q >= first_block
                     ? block + (q % (BLOCK_SLOTS > 0 ? BLOCK_SLOTS : 1)) * RECORD
                     : swa + (q % WINDOW) * RECORD;
      }
    } else {
      int const c = topk[r - WINDOW_ROWS];
      if (c >= 0 && c < NUM_C_SLOTS) {
        record = cache_c + c * RECORD;
      }
    }
    if constexpr (!VECTOR) {
      rows[lr * HEAD_DIM + j] = static_cast<T>(
          record ? v41_record_value<HEAD_DIM>(record, j) : 0.0f);
    } else {
      uint4 out[2] = {};
      if (record != nullptr) {
        uint4 const codes =
            *reinterpret_cast<uint4 const *>(record + j * VEC);
        uint8_t const *code = reinterpret_cast<uint8_t const *>(&codes);
        int const e = static_cast<int>(record[HEAD_DIM + j * VEC / 32]) - 127;
        T *o = reinterpret_cast<T *>(out);
        if (e >= -126 && e <= 127) {
          float const scale = __int_as_float((e + 127) << 23);
#pragma unroll
          for (int i = 0; i < VEC; ++i) {
            o[i] = static_cast<T>(v41_from_e4m3(code[i]) * scale);
          }
        } else {
#pragma unroll
          for (int i = 0; i < VEC; ++i) {
            o[i] = static_cast<T>(ldexpf(v41_from_e4m3(code[i]), e));
          }
        }
      }
      uint4 *dst = reinterpret_cast<uint4 *>(rows + lr * HEAD_DIM + j * VEC);
      dst[0] = out[0];
      dst[1] = out[1];
    }
    if (j == 0) {
      valid[lr] = record != nullptr;
    }
  }
}

} // namespace kernel
