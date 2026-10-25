// SuperInfer task for the copied Mirage runtime (Apache-2.0); see NOTICE.
#pragma once
#include "../common/utils.cuh"

// ================= DeepSeek-V4.1 inverse RoPE on the attention output =======
//
// Reference: deepinfer/model_executor/models/v4_modules/attn.py
// `_wv_and_o_proj`: rotary_emb(positions, context[..., -rope_dim:],
// conjugate=True), i.e. the conjugate rotation (sin negated) of the last
// ROTARY_DIM lanes of every head, before the wv_group einsum. V4.1 rotates
// interleaved pairs (superinfer/kernels/fused/rope_cast.py: the vLLM kernel the
// SM90 path runs is interleaved); INTERLEAVED = false gives the NeoX halves.
//   interleaved pair (a, b) = (x[2i], x[2i+1]):  a' = a c + b s,  b' = b c - a s
//   NeoX pair (a, b) = (x[i], x[i + R/2]):       same formulas
// with c = cos[pos][i], s = sin[pos][i], i < ROTARY_DIM / 2.
//
// Layout:
//   input, output  T  [num_tokens, IO_STRIDE]; a task owns NUM_HEADS heads of
//                      HEAD_DIM starting at its pointer (grid.x splits heads)
//   cos, sin       TC [max_position, ROTARY_DIM / 2], one entry per frequency
//                      (YaRN or any scaling folded in by whoever fills them)
// Lanes [0, HEAD_DIM - ROTARY_DIM) of each head are copied unchanged.
// The position of token t is the one paged attention uses
// (multitoken_paged_attention_hopper.cuh:111): kv length - num_tokens + t, read
// from the paged-KV metadata of request 0 (the wired plan runs one request).
// Any blockDim.x. No shared memory.

namespace kernel {

template <typename T,
          typename TC,
          int NUM_HEADS,
          int HEAD_DIM,
          int ROTARY_DIM,
          int IO_STRIDE,
          int PAGE_SIZE,
          bool INTERLEAVED>
__device__ __forceinline__ void
    v41_inverse_rope_hopper_impl(void const *input_ptr,
                                 void const *cos_ptr,
                                 void const *sin_ptr,
                                 void *output_ptr,
                                 int const *qo_indptr_buffer_ptr,
                                 int const *paged_kv_indptr_buffer_ptr,
                                 int const *paged_kv_last_page_len_buffer_ptr) {
  static_assert(ROTARY_DIM % 2 == 0 && ROTARY_DIM <= HEAD_DIM, "");
  constexpr int HALF = ROTARY_DIM / 2;
  constexpr int PASS = HEAD_DIM - ROTARY_DIM;
  T const *input = static_cast<T const *>(input_ptr);
  T *output = static_cast<T *>(output_ptr);
  TC const *cos_table = static_cast<TC const *>(cos_ptr);
  TC const *sin_table = static_cast<TC const *>(sin_ptr);

  int const num_tokens = qo_indptr_buffer_ptr[1] - qo_indptr_buffer_ptr[0];
  int const num_pages =
      paged_kv_indptr_buffer_ptr[1] - paged_kv_indptr_buffer_ptr[0];
  int const kv_len =
      (num_pages - 1) * PAGE_SIZE + paged_kv_last_page_len_buffer_ptr[0];

  for (int t = 0; t < num_tokens; ++t) {
    int const pos = kv_len - num_tokens + t;
    TC const *c_row = cos_table + pos * HALF;
    TC const *s_row = sin_table + pos * HALF;
    T const *in = input + t * IO_STRIDE;
    T *out = output + t * IO_STRIDE;
    // one item per pass-through lane or per rotated pair
    constexpr int ITEMS = PASS + HALF;
    for (int k = threadIdx.x; k < NUM_HEADS * ITEMS; k += blockDim.x) {
      int const head = k / ITEMS, j = k % ITEMS;
      T const *h_in = in + head * HEAD_DIM;
      T *h_out = out + head * HEAD_DIM;
      if (j < PASS) {
        h_out[j] = h_in[j];
        continue;
      }
      int const i = j - PASS;
      int const ia = PASS + (INTERLEAVED ? 2 * i : i);
      int const ib = PASS + (INTERLEAVED ? 2 * i + 1 : i + HALF);
      float const c = static_cast<float>(c_row[i]);
      float const s = static_cast<float>(s_row[i]);
      float const a = static_cast<float>(h_in[ia]);
      float const b = static_cast<float>(h_in[ib]);
      h_out[ia] = static_cast<T>(a * c + b * s);
      h_out[ib] = static_cast<T>(b * c - a * s);
    }
  }
}

} // namespace kernel
