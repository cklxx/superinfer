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
// token row t of the pass (grid.y; `row` = t; a row past num_tokens returns),
// the release reference's Indexer.forward scores (inference/model.py at
// 1bae0e1) on its FP4 q and k:
//   q        uint8 [NUM_HEADS, HEAD_DIM]     the index query, index byte layout
//   w        fp32  [NUM_HEADS]               head weights (T values)
//   k        uint8 [PAGE_SIZE, HEAD_DIM]     index K, this task's page, the same
//   k_scale  fp32  [PAGE_SIZE]               not read (the scales are in k)
//   out      T     [PAGE_SIZE]
// (index byte layout: v41_kv_common_hopper.cuh v41_fp4_pack_warp.) Per head h
// and token t: each block of 32 an exact integer dot of twice the E2M1 values
// (dp4a), times 2^(e_q + e_k - 2) in fp32 (exact), the 4 block terms added
// in fp32 in order and rounded to T; relu; times w_h, rounded to T. fp32
// results below 2^-126 flush to 0, as the megakernel's -use_fast_math does.
// Then the REF_MP groups of NUM_HEADS / REF_MP heads (the reference's
// tensor-parallel ranks) each summed in fp32 in head order and rounded to T,
// and the group sums added in fp32 from 0 and rounded to T (the reference
// sums them with a bf16 all_reduce: at most an ulp apart). As
// adapters/cpu/runtime.py _fp4_scores, bit for bit. Pages are in logical
// order: the page-table indirection happens where the index-K pages are
// gathered, not here. Every token of the page is scored; the top-k task masks
// positions >= NUM_VALID. Shared memory: (NUM_HEADS * (HEAD_DIM / 4 + 5) +
// PAGE_SIZE * (HEAD_DIM / 4 + 4)) * 4 bytes (13.6 KB for 32 heads, 128 dims,
// 64 tokens). Lane = head, a warp a token at a time; q and k 4-byte aligned.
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
// (two 8-bit histogram passes, a warp's lanes with one bin adding once), the
// ties at the threshold taken in position order (their counts per 32
// positions, scanned), then the survivors as unique composites key << 16 |
// (0xffff - position), sorted in chunks of 64 by a warp's bitonic network and
// ranked by binary search in every chunk. -0 equals +0; NaN ranks lowest.
// Shared memory: (256 + ceil4(ceil(MAX_VALID / 32)) + 4 + ceil64(TOPK)) * 4 +
// MAX_VALID * 2 bytes (7.8 KB at 2304 valid, top 512; the worker's dynamic
// shared memory). Any blockDim.x that is a multiple of 32, at most 1024.

namespace kernel {

// 4 E2M1 codes (the low 16 bits, element order) -> 4 int8 lanes of twice their values
__device__ __forceinline__ uint32_t v41_e2m1x4_to_s8x4(uint32_t nibbles) {
  uint32_t out = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    uint32_t const c = nibbles >> (4 * j) & 15;
    int const mag = 0xC8643210u >> (4 * (c & 7)) & 15; // 0 1 2 3 4 6 8 12
    out |= static_cast<uint32_t>((c & 8 ? -mag : mag) & 0xFF) << (8 * j);
  }
  return out;
}

template <typename T, int NUM_HEADS, int HEAD_DIM, int PAGE_SIZE, int REF_MP = 4>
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
  static_assert(NUM_HEADS == 32 && HEAD_DIM == 128, "lane = head; 4 blocks of 32 per head");
  static_assert(NUM_HEADS % REF_MP == 0, "the reference's ranks hold NUM_HEADS / REF_MP heads each");
  constexpr int GROUP = NUM_HEADS / REF_MP;
  static_assert((GROUP & (GROUP - 1)) == 0, "a group is lanes [base, base + GROUP)");
  constexpr int WORDS = HEAD_DIM / 4; // int8x4 words of a head or row
  constexpr int BLOCKS = HEAD_DIM / 32;
  constexpr int QS = WORDS + 1;       // q rows padded: lane h's word d sits in bank (h + d) % 32
  constexpr int ROWS = NUM_HEADS + PAGE_SIZE;
  extern __shared__ char smem[];
  uint32_t *q_s = reinterpret_cast<uint32_t *>(smem); // [NUM_HEADS][QS]
  uint32_t *k_s = q_s + NUM_HEADS * QS;               // [PAGE_SIZE][WORDS]
  int *e_s = reinterpret_cast<int *>(k_s + PAGE_SIZE * WORDS); // [ROWS][BLOCKS], q's heads first
  uint8_t const *q = static_cast<uint8_t const *>(q_ptr);
  float const *w = static_cast<float const *>(w_ptr);
  uint8_t const *k = static_cast<uint8_t const *>(k_ptr);
  (void)k_scale_ptr;
  T *out = static_cast<T *>(output_ptr);
  int const warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  int const num_warps = blockDim.x / 32;

  // decode: each code word (8 codes) into two int8x4 words; each row's scale bytes
  for (int i = threadIdx.x; i < ROWS * (WORDS / 2 + 1); i += blockDim.x) {
    int const r = i / (WORDS / 2 + 1), j = i % (WORDS / 2 + 1);
    uint8_t const *src = r < NUM_HEADS ? q + r * HEAD_DIM : k + (r - NUM_HEADS) * HEAD_DIM;
    uint32_t const word = *reinterpret_cast<uint32_t const *>(src + 4 * j);
    if (j < WORDS / 2) {
      uint32_t *dst = r < NUM_HEADS ? q_s + r * QS : k_s + (r - NUM_HEADS) * WORDS;
      dst[2 * j] = v41_e2m1x4_to_s8x4(word & 0xFFFF);
      dst[2 * j + 1] = v41_e2m1x4_to_s8x4(word >> 16);
    } else {
#pragma unroll
      for (int b = 0; b < BLOCKS; ++b) {
        e_s[r * BLOCKS + b] = static_cast<int>(word >> (8 * b) & 0xFF);
      }
    }
  }
  __syncthreads();

  uint32_t qr[WORDS];
#pragma unroll
  for (int d = 0; d < WORDS; ++d) {
    qr[d] = q_s[lane * QS + d];
  }
  int qe[BLOCKS];
#pragma unroll
  for (int b = 0; b < BLOCKS; ++b) {
    qe[b] = e_s[lane * BLOCKS + b];
  }
  float const wh = w[lane];
  for (int t = warp; t < PAGE_SIZE; t += num_warps) {
    uint32_t const *kt = k_s + t * WORDS;
    int const *ke = e_s + (NUM_HEADS + t) * BLOCKS;
    float dot = 0.0f;
#pragma unroll
    for (int b = 0; b < BLOCKS; ++b) {
      int isum = 0;
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        isum = __dp4a(static_cast<int>(qr[8 * b + d]), static_cast<int>(kt[8 * b + d]), isum);
      }
      // times 2^(e_q - 127 + e_k - 127 - 2), exact (|isum| < 2^13) but at the ends of the fp32 range, where
      // it departs from the reference (which neither clamps nor flushes): the factor's exponent byte clamped
      // to [0, 254] (0: a factor below 2^-126 is 0, so a term up to ~2^-115 is dropped; both block scales
      // would have to be below ~2^-60), and the megakernel's -ftz flushes a product below 2^-126 to a signed 0
      int const f = min(max(qe[b] + ke[b] - 129, 0), 254);
      float const term = __fmul_rn(static_cast<float>(isum), __int_as_float(f << 23));
      dot = b == 0 ? term : __fadd_rn(dot, term);
    }
    float const d = v41_round<T>(dot);
    float const m = v41_round<T>(__fmul_rn(d > 0.0f ? d : 0.0f, wh));
    // each reference rank's heads in head order, from its first head's product
    int const base = lane & ~(GROUP - 1);
    float part = __shfl_sync(0xffffffff, m, base);
#pragma unroll
    for (int j = 1; j < GROUP; ++j) {
      part = __fadd_rn(part, __shfl_sync(0xffffffff, m, base + j));
    }
    part = v41_round<T>(part);
    float total = 0.0f;
#pragma unroll
    for (int g = 0; g < NUM_HEADS; g += GROUP) {
      total = __fadd_rn(total, __shfl_sync(0xffffffff, part, g));
    }
    if (lane == 0) {
      out[t] = static_cast<T>(total);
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
  // Each candidate as one unique 32-bit composite, key << 16 | (0xffff - i):
  // a larger composite is a higher key, or the same key at a lower position.
  static_assert(MAX_VALID <= 0xffff, "positions fit the composite's low half");
  constexpr int CHUNKS = (TOPK + 63) / 64; // survivor chunks of 64, a warp each
  constexpr int SEL = CHUNKS * 64;
  constexpr int BLOCKS = (MAX_VALID + 31) / 32;
  extern __shared__ char smem[];
  int *hist = reinterpret_cast<int *>(smem);      // [256]
  int *block_ties = hist + 256; // [BLOCKS] ties per 32 positions, then scanned
  int *state = block_ties + (BLOCKS + 3) / 4 * 4; // [4]
  uint32_t *sel = reinterpret_cast<uint32_t *>(state + 4); // [SEL]
  uint16_t *keys = reinterpret_cast<uint16_t *>(sel + SEL); // [MAX_VALID]
  uint16_t const *bits = static_cast<uint16_t const *>(logits_ptr);
  int *out = static_cast<int *>(output_ptr);
  int const warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  int const num_warps = blockDim.x / 32;
  auto composite = [](uint32_t key, int i) { return key << 16 | (0xffffu - i); };

  if (K < NUM_VALID) {
    // threshold key: the K-th largest, by two 8-bit histogram passes; a warp's
    // lanes with the same bin add once (__match_any_sync)
    int prefix = 0, need = K; // high byte found so far, rank still needed
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
      for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        hist[i] = 0;
      }
      __syncthreads();
      for (int base = 0; base < NUM_VALID; base += blockDim.x) {
        int const i = base + threadIdx.x;
        int bin = 256; // none
        if (i < NUM_VALID) {
          if (pass == 0) {
            uint32_t const key = v41_bf16_key(bits[i]);
            keys[i] = key;
            bin = key >> 8;
          } else if ((int)(keys[i] >> 8) == prefix) {
            bin = keys[i] & 0xff;
          }
        }
        unsigned const peers = __match_any_sync(0xffffffff, bin);
        if (bin < 256 && lane == __ffs(peers) - 1) {
          atomicAdd(hist + bin, __popc(peers));
        }
      }
      __syncthreads();
      if (warp == 0) {
        // the bin holding rank `need` from the top; lane l sums bins 255 - 8 l
        // down to 248 - 8 l
        int counts[8], sum = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          counts[j] = hist[255 - 8 * lane - j];
          sum += counts[j];
        }
        int incl = sum; // bins above and in this lane's 8, from the top
#pragma unroll
        for (int d = 1; d < 32; d *= 2) {
          int const o = __shfl_up_sync(0xffffffff, incl, d);
          if (lane >= d) {
            incl += o;
          }
        }
        int const excl = incl - sum;
        if (excl < need && incl >= need) {
          int left = need - excl, b = 255 - 8 * lane;
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            if (left > counts[j]) {
              left -= counts[j];
              --b;
            } else {
              break;
            }
          }
          state[pass] = b;
          state[2] = left;
        }
      }
      __syncthreads();
      prefix = pass == 0 ? state[0] : prefix;
      need = state[2];
    }
    uint32_t const threshold = (uint32_t)(state[0] << 8 | state[1]);
    int const above = K - need; // keys above the threshold; the first `need` ties at it complete K
    // ties at the threshold in position order: per 32 positions their count,
    // the counts' exclusive scan, then each tie's rank among the ties
    for (int b = warp; b < (NUM_VALID + 31) / 32; b += num_warps) {
      int const i = b * 32 + lane;
      bool const eq = i < NUM_VALID && keys[i] == threshold;
      unsigned const ballot = __ballot_sync(0xffffffff, eq);
      if (lane == 0) {
        block_ties[b] = __popc(ballot);
      }
    }
    if (threadIdx.x == 0) {
      state[3] = 0; // slots taken by keys above the threshold
    }
    __syncthreads();
    if (warp == 0) {
      int carry = 0;
      for (int b0 = 0; b0 < (NUM_VALID + 31) / 32; b0 += 32) {
        int const b = b0 + lane;
        int const c = b < (NUM_VALID + 31) / 32 ? block_ties[b] : 0;
        int incl = c;
#pragma unroll
        for (int d = 1; d < 32; d *= 2) {
          int const o = __shfl_up_sync(0xffffffff, incl, d);
          if (lane >= d) {
            incl += o;
          }
        }
        if (b < (NUM_VALID + 31) / 32) {
          block_ties[b] = carry + incl - c;
        }
        carry += __shfl_sync(0xffffffff, incl, 31);
      }
    }
    __syncthreads();
    for (int b = warp; b < (NUM_VALID + 31) / 32; b += num_warps) {
      int const i = b * 32 + lane;
      uint32_t const key = i < NUM_VALID ? keys[i] : 0;
      bool const gt = i < NUM_VALID && key > threshold;
      bool const eq = i < NUM_VALID && key == threshold;
      unsigned const ballot = __ballot_sync(0xffffffff, eq);
      int const rank = block_ties[b] + __popc(ballot & ((1u << lane) - 1));
      if (gt) {
        sel[atomicAdd(state + 3, 1)] = composite(key, i);
      } else if (eq && rank < need) {
        sel[above + rank] = composite(key, i);
      }
    }
  } else {
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
      sel[i] = composite(v41_bf16_key(bits[i]), i);
    }
  }
  for (int i = K + threadIdx.x; i < SEL; i += blockDim.x) {
    sel[i] = 0; // below every composite (the low half is at least 0xffff - MAX_VALID + 1)
  }
  __syncthreads();

  // each chunk of 64 sorted high to low by a warp: element e = 32 h + lane in
  // register h, a bitonic network (lanes by shuffle, the halves in-thread)
  for (int ch = warp; ch < CHUNKS; ch += num_warps) {
    uint32_t v[2] = {sel[ch * 64 + lane], sel[ch * 64 + 32 + lane]};
#pragma unroll
    for (int k = 2; k <= 64; k *= 2) {
#pragma unroll
      for (int j = k / 2; j > 0; j /= 2) {
        if (j == 32) {
          uint32_t const hi = max(v[0], v[1]), lo = min(v[0], v[1]);
          v[0] = hi;
          v[1] = lo;
          continue;
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          int const e = 32 * h + lane;
          uint32_t const other = __shfl_xor_sync(0xffffffff, v[h], j);
          bool const keep_max = ((e & j) == 0) == ((e & k) == 0 || k == 64);
          v[h] = keep_max ? max(v[h], other) : min(v[h], other);
        }
      }
    }
    sel[ch * 64 + lane] = v[0];
    sel[ch * 64 + 32 + lane] = v[1];
  }
  __syncthreads();

  // rank of each survivor (the composites are unique): how many are larger
  // in every chunk, by binary searches that step through all chunks together
  for (int i = threadIdx.x; i < SEL; i += blockDim.x) {
    uint32_t const c = sel[i];
    if (c == 0) {
      continue; // padding
    }
    int n[CHUNKS]; // chunk ch: sel[64 ch, 64 ch + n[ch]) > c
#pragma unroll
    for (int ch = 0; ch < CHUNKS; ++ch) {
      n[ch] = 0;
    }
#pragma unroll
    for (int step = 64; step > 0; step /= 2) {
#pragma unroll
      for (int ch = 0; ch < CHUNKS; ++ch) {
        if (n[ch] + step <= 64 && sel[ch * 64 + n[ch] + step - 1] > c) {
          n[ch] += step;
        }
      }
    }
    int rank = 0;
#pragma unroll
    for (int ch = 0; ch < CHUNKS; ++ch) {
      rank += n[ch];
    }
    out[rank] = 0xffff - (c & 0xffff);
  }
  for (int i = K + threadIdx.x; i < TOPK; i += blockDim.x) {
    out[i] = -1;
  }
}

} // namespace kernel
