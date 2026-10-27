// SuperInfer task for the copied Mirage runtime (Apache-2.0); see NOTICE.
#pragma once
#include "v41_kv_common_hopper.cuh"
#include <type_traits>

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
//   pos_base int32 [1] or nullptr   the DSpark draft pass: the input's ROWS rows
//                 sit at pos_base[0] + t (v41_step, patch 0026)
//   count   int32 [1] or nullptr    store rows t < count[0] only (the DSpark
//                 draft-window store keeps the accepted rows of a verify pass)
// Interleaved RoPE (the release): a warp per row, v41_kv_record_warp, no
// shared memory; else the rows one at a time with the block-wide helpers in
// (HEAD_DIM + 32) * 4 bytes of shared memory. blockDim.x a multiple of 32.

namespace kernel {

// One KV row's record by one warp: v41_rmsnorm_inplace, v41_rope_inplace
// (interleaved, one head) and v41_store_record's arithmetic in registers, lane
// l holding elements 32 j + l. The sum of squares adds in the block-wide
// helper's order for this blockDim.x (its thread 32 v + l sums the j = v mod
// blockDim.x / 32 in order, then the warp butterfly, then the warps in order),
// so the record's bytes are the block-wide helpers'.
template <typename T, typename TC, int HEAD_DIM, int ROTARY_DIM>
__device__ __forceinline__ void v41_kv_record_warp(T const *kv,
                                                   T const *w,
                                                   TC const *cos_table,
                                                   TC const *sin_table,
                                                   int pos,
                                                   float eps,
                                                   uint8_t *record) {
  constexpr int J = HEAD_DIM / 32, HALF = ROTARY_DIM / 2;
  constexpr int OFFSET = HEAD_DIM - ROTARY_DIM;
  static_assert(HEAD_DIM % 32 == 0 && ROTARY_DIM % 2 == 0 && OFFSET % 2 == 0,
                "");
  int const lane = threadIdx.x % 32, block_warps = blockDim.x / 32;
  constexpr int JR = J - OFFSET / 32; // the j holding rotary lanes
  // every load first: the row, kv_norm and the lane's cos / sin
  float x[J], wt[J], cs[JR], sn[JR];
#pragma unroll
  for (int j = 0; j < J; ++j) {
    x[j] = static_cast<float>(kv[32 * j + lane]);
    wt[j] = static_cast<float>(w[32 * j + lane]);
  }
#pragma unroll
  for (int j = OFFSET / 32; j < J; ++j) {
    int const i = max(32 * j + lane - OFFSET, 0);
    cs[j - OFFSET / 32] = static_cast<float>(cos_table[pos * HALF + i / 2]);
    sn[j - OFFSET / 32] = static_cast<float>(sin_table[pos * HALF + i / 2]);
  }
  // the block's warps' partial sums, their butterflies interleaved when
  // blockDim.x / 32 is known (8: the Hopper worker; 4)
  auto sum_squares = [&](auto warps) {
    constexpr int BW = decltype(warps)::value;
    float ss[BW];
#pragma unroll
    for (int v = 0; v < BW; ++v) {
      ss[v] = 0.0f;
    }
#pragma unroll
    for (int j = 0; j < J; ++j) {
      ss[j % BW] = fmaf(x[j], x[j], ss[j % BW]);
    }
#pragma unroll
    for (int o = 16; o > 0; o /= 2) {
#pragma unroll
      for (int v = 0; v < BW; ++v) {
        ss[v] += __shfl_xor_sync(0xffffffff, ss[v], o);
      }
    }
    float total = 0.0f;
#pragma unroll
    for (int v = 0; v < BW; ++v) {
      total += ss[v];
    }
    return total;
  };
  float total = 0.0f;
  if (block_warps == 8) {
    total = sum_squares(std::integral_constant<int, 8>{});
  } else if (block_warps == 4) {
    total = sum_squares(std::integral_constant<int, 4>{});
  } else {
    for (int v = 0; v < block_warps; ++v) {
      float ss = 0.0f;
#pragma unroll
      for (int j = 0; j < J; ++j) {
        if (j % block_warps == v) {
          ss = fmaf(x[j], x[j], ss);
        }
      }
#pragma unroll
      for (int o = 16; o > 0; o /= 2) {
        ss += __shfl_xor_sync(0xffffffff, ss, o);
      }
      total += ss;
    }
  }
  float const r = rsqrtf(total / HEAD_DIM + eps);
#pragma unroll
  for (int j = 0; j < J; ++j) {
    x[j] = v41_round<T>(v41_round<T>(x[j] * r) * wt[j]);
  }
#pragma unroll
  for (int j = OFFSET / 32; j < J; ++j) {
    float const other = __shfl_xor_sync(0xffffffff, x[j], 1);
    int const i = 32 * j + lane - OFFSET; // lane's place in the rotary lanes
    if (i >= 0) {
      float const c = cs[j - OFFSET / 32], s = sn[j - OFFSET / 32];
      if (i % 2 == 0) {
        float const a = x[j], b = other;
        x[j] = v41_round<T>(a * c - b * s);
      } else {
        float const a = other, b = x[j];
        x[j] = v41_round<T>(a * s + b * c);
      }
    }
  }
#pragma unroll
  for (int j = 0; j < J; ++j) {
    float amax = fabsf(x[j]);
#pragma unroll
    for (int o = 16; o > 0; o /= 2) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
    }
    float const sf = v41_pow2_scale(amax);
    // 1 / sf exactly, with no division (a call, C7509): sf is a power of two
    // in [2^-22, 2^120] for a finite row (amax >= 1e-4), whose reciprocal is
    // its exponent mirrored about 127; an infinite row's is 0
    float const inv =
        isinf(sf) ? 0.0f : __int_as_float(0x7F000000 - __float_as_int(sf));
    record[32 * j + lane] = v41_to_e4m3(x[j] * inv);
    if (lane == 0) {
      record[HEAD_DIM + j] = v41_ue8m0(sf);
    }
  }
}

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
                                 int const *pos_base,
                                 int pass_rows,
                                 int const *count,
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
  v41_step<PAGE_SIZE>(pos_base, pass_rows, qo_indptr_buffer_ptr,
                      paged_kv_indptr_buffer_ptr,
                      paged_kv_last_page_len_buffer_ptr, num_tokens, kv_len);
  int const stored = count != nullptr ? min(count[0], num_tokens) : num_tokens;
  if constexpr (INTERLEAVED) { // a warp per row, no barrier
    // the warp index from lane 0: warp-uniform to the compiler, so the
    // shuffles inline (a divergent shuffle is a call, C7509)
    int const warp = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
    int const num_warps = blockDim.x / 32;
    for (int t = warp; t < stored; t += num_warps) {
      int const pos = kv_len - num_tokens + t;
      v41_kv_record_warp<T, TC, HEAD_DIM, ROTARY_DIM>(
          input + t * IN_STRIDE + KV_OFFSET, static_cast<T const *>(weight_ptr),
          static_cast<TC const *>(cos_ptr), static_cast<TC const *>(sin_ptr),
          pos, eps, cache + (pos % WINDOW) * RECORD);
    }
    return;
  }
  for (int t = 0; t < stored; ++t) {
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
