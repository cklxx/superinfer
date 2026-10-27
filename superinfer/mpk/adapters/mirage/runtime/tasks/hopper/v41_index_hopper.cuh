// SuperInfer task for the copied Mirage runtime (Apache-2.0); see NOTICE.
#pragma once
#include "../common/utils.cuh"
#include "v41_kv_common_hopper.cuh"
#include <cuda_fp8.h>
#include <stdint.h>

// ================= DeepSeek-V4.1 DSA indexer: logits + top-k =================
//
// Reference: superinfer/mpk/builders/v41_attention.py `index_topk` (tasks
// `v41_sm90_index_logits_fp8`, one per index-K page, then
// `v41_sm90_index_topk_merge`), after torch_candidate_mqa_logits.
//
// logits, one task per page of PAGE_SIZE index-K tokens (grid.x = pages) and
// token row t of the pass (grid.y; `row` = t; a row past num_tokens returns):
//   q        uint8 [NUM_HEADS, HEAD_DIM]     E4M3FN codes of the index query
//   w        fp32  [NUM_HEADS]               head weights, q scales folded in
//   k        uint8 [PAGE_SIZE, HEAD_DIM]     E4M3FN codes, this task's page
//   k_scale  fp32  [PAGE_SIZE]               one scale per index-K token
//   out      T     [PAGE_SIZE]               bf16(sum_h relu(q_h . k_t) w_h)
// with k_t = codes * k_scale[t]. Pages are in logical order: the page-table
// indirection happens where the index-K pages are gathered, not here. Every
// token of the page is scored; the top-k task masks positions >= NUM_VALID.
// Shared memory: (NUM_HEADS * (HEAD_DIM + 1) + PAGE_SIZE * HEAD_DIM) * 4 bytes
// (49.5 KB for 32 heads, 128 dims, 64 tokens). Lane = head, warp = token.
//
// top-k, one task per token row t of the pass (grid.y; `row` = t):
//   logits   T     [N]          logical positions 0..N-1, first num_valid valid
//   out      int32 [TOPK]       positions, highest logit first, ties to the
//                               lower position; -1 past min(num_valid, TOPK)
// num_valid = min(MAX_VALID, (p_t + 1) / RATIO) at run time, p_t = kv_len -
// num_tokens + t from request 0's paged-KV metadata: the compressed rows that
// exist at row t's position (adapters/cpu/runtime.py _index_logits), not the
// plan extent, so an unwritten slot (index logit 0) is never picked and no row
// sees a compressed row a later row of the pass completes. A row t >=
// num_tokens returns at once.
// Exact radix select on the 16-bit order-preserving key of each bf16 logit
// (two 8-bit histogram passes), an ordered compaction of the ties at the
// threshold, then a rank sort of the TOPK survivors. -0 equals +0; NaN ranks
// lowest. Shared memory: 256 * 4 + 32 * 4 + TOPK * 8 + 16 bytes.
// Any blockDim.x that is a multiple of 32, at most 1024.

namespace kernel {

__device__ __forceinline__ float v41_e4m3_to_float(uint8_t code) {
  __nv_fp8_e4m3 v;
  v.__x = code;
  return static_cast<float>(v);
}

template <typename T, int NUM_HEADS, int HEAD_DIM, int PAGE_SIZE>
__device__ __forceinline__ void
    v41_index_logits_hopper_impl(void const *q_ptr,
                                 void const *w_ptr,
                                 void const *k_ptr,
                                 void const *k_scale_ptr,
                                 void *output_ptr,
                                 int const *qo_indptr,
                                 int row) {
  if (row >= qo_indptr[1] - qo_indptr[0]) {
    return;
  }
  constexpr int QS = HEAD_DIM + 1; // padded: lane h reads q[h][d] bank-free
  extern __shared__ char smem[];
  float *q_s = reinterpret_cast<float *>(smem);  // [NUM_HEADS][QS]
  float *k_s = q_s + NUM_HEADS * QS;              // [PAGE_SIZE][HEAD_DIM]
  uint8_t const *q = static_cast<uint8_t const *>(q_ptr);
  float const *w = static_cast<float const *>(w_ptr);
  uint8_t const *k = static_cast<uint8_t const *>(k_ptr);
  float const *k_scale = static_cast<float const *>(k_scale_ptr);
  T *out = static_cast<T *>(output_ptr);
  int const warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  int const num_warps = blockDim.x / 32;

  for (int i = threadIdx.x; i < NUM_HEADS * HEAD_DIM; i += blockDim.x) {
    q_s[(i / HEAD_DIM) * QS + i % HEAD_DIM] = v41_e4m3_to_float(q[i]);
  }
  for (int i = threadIdx.x; i < PAGE_SIZE * HEAD_DIM; i += blockDim.x) {
    k_s[i] = v41_e4m3_to_float(k[i]);
  }
  __syncthreads();

  for (int t = warp; t < PAGE_SIZE; t += num_warps) {
    float const *kt = k_s + t * HEAD_DIM;
    float const scale = k_scale[t];
    float sum = 0.0f;
    for (int h = lane; h < NUM_HEADS; h += 32) {
      float const *qh = q_s + h * QS;
      float dot = 0.0f;
#pragma unroll 8
      for (int d = 0; d < HEAD_DIM; ++d) {
        dot = fmaf(qh[d], kt[d], dot);
      }
      sum += fmaxf(dot * scale, 0.0f) * w[h];
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
      sum += __shfl_xor_sync(0xffffffff, sum, offset);
    }
    if (lane == 0) {
      out[t] = static_cast<T>(sum);
    }
  }
}

// Order-preserving 16-bit key of a bf16 value: larger value, larger key.
__device__ __forceinline__ uint32_t v41_bf16_key(uint16_t bits) {
  if ((bits & 0x7fff) > 0x7f80) {
    return 0; // NaN ranks lowest
  }
  if (bits == 0x8000) {
    bits = 0; // -0 == +0
  }
  return (bits & 0x8000) ? (~bits & 0xffffu) : (bits | 0x8000u);
}

template <typename T, int N, int TOPK, int MAX_VALID, int RATIO, int PAGE_SIZE>
__device__ __forceinline__ void
    v41_index_topk_hopper_impl(void const *logits_ptr,
                               void *output_ptr,
                               int const *qo_indptr_buffer_ptr,
                               int const *paged_kv_indptr_buffer_ptr,
                               int const *paged_kv_last_page_len_buffer_ptr,
                               int row) {
  static_assert(sizeof(T) == 2, "bf16 logits");
  static_assert(MAX_VALID >= 0 && MAX_VALID <= N && RATIO >= 1, "");
  int num_tokens, kv_len;
  v41_step<PAGE_SIZE>(qo_indptr_buffer_ptr, paged_kv_indptr_buffer_ptr,
                      paged_kv_last_page_len_buffer_ptr, num_tokens, kv_len);
  if (row >= num_tokens) {
    return;
  }
  int const NUM_VALID = min(MAX_VALID, (kv_len - num_tokens + row + 1) / RATIO);
  int const K = min(TOPK, NUM_VALID); // positions kept
  extern __shared__ char smem[];
  int *hist = reinterpret_cast<int *>(smem);   // [256]
  int *warp_count = hist + 256;                // [32]
  int *sel_key = warp_count + 32;              // [TOPK]
  int *sel_pos = sel_key + TOPK;               // [TOPK]
  int *state = sel_pos + TOPK;                 // [4]
  uint16_t const *bits = static_cast<uint16_t const *>(logits_ptr);
  int *out = static_cast<int *>(output_ptr);
  int const warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  int const num_warps = blockDim.x / 32;

  // threshold key T: K-th largest key; above = #keys > T, need_eq = K - above
  if (K < NUM_VALID) {
    int prefix = 0, need = K; // high byte found so far, rank still needed
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
      for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        hist[i] = 0;
      }
      __syncthreads();
      for (int i = threadIdx.x; i < NUM_VALID; i += blockDim.x) {
        uint32_t key = v41_bf16_key(bits[i]);
        if (pass == 0) {
          atomicAdd(hist + (key >> 8), 1);
        } else if ((int)(key >> 8) == prefix) {
          atomicAdd(hist + (key & 0xff), 1);
        }
      }
      __syncthreads();
      if (threadIdx.x == 0) {
        int b = 255;
        while (hist[b] < need) {
          need -= hist[b--];
        }
        state[pass] = b;
        state[2] = need;
      }
      __syncthreads();
      prefix = pass == 0 ? state[0] : prefix;
      need = state[2];
    }
    int const threshold = (state[0] << 8) | state[1];
    // ordered compaction: keys above T anywhere, the first `need` ties at T
    if (threadIdx.x == 0) {
      state[2] = 0; // above-T slots used
      state[3] = 0; // ties taken so far
    }
    __syncthreads();
    int const above = K - need;
    for (int base = 0; base < NUM_VALID; base += blockDim.x) {
      int const i = base + threadIdx.x;
      uint32_t key = i < NUM_VALID ? v41_bf16_key(bits[i]) : 0;
      bool const gt = i < NUM_VALID && (int)key > threshold;
      bool const eq = i < NUM_VALID && (int)key == threshold;
      if (gt) {
        int slot = atomicAdd(state + 2, 1);
        sel_key[slot] = key;
        sel_pos[slot] = i;
      }
      unsigned ballot = __ballot_sync(0xffffffff, eq);
      if (lane == 0) {
        warp_count[warp] = __popc(ballot);
      }
      __syncthreads();
      int rank = state[3] + __popc(ballot & ((1u << lane) - 1));
      for (int w = 0; w < warp; ++w) {
        rank += warp_count[w];
      }
      if (eq && rank < need) {
        sel_key[above + rank] = key;
        sel_pos[above + rank] = i;
      }
      __syncthreads();
      if (threadIdx.x == 0) {
        for (int w = 0; w < num_warps; ++w) {
          state[3] += warp_count[w];
        }
      }
      __syncthreads();
    }
  } else {
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
      sel_key[i] = v41_bf16_key(bits[i]);
      sel_pos[i] = i;
    }
    __syncthreads();
  }

  // rank sort of the K survivors: higher key first, then lower position
  for (int i = threadIdx.x; i < K; i += blockDim.x) {
    int const key = sel_key[i], pos = sel_pos[i];
    int rank = 0;
    for (int j = 0; j < K; ++j) {
      int const kj = sel_key[j];
      rank += kj > key || (kj == key && sel_pos[j] < pos);
    }
    out[rank] = pos;
  }
  for (int i = K + threadIdx.x; i < TOPK; i += blockDim.x) {
    out[i] = -1;
  }
}

} // namespace kernel
