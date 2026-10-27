// SuperInfer task for the copied Mirage runtime (Apache-2.0); see NOTICE.
#pragma once
#include "../common/utils.cuh"
#include <cuda_fp8.h>
#include <stdint.h>

// ================= DeepSeek-V4.1 KV front end: shared device helpers ========
//
// The steps DeepInfer's fused_norm_rope_hadamard_cast_store_kvcache runs
// (deepinfer/model_executor/layers/tilelang_ops/fused_transform.py:389, the
// unfused reference), with the semantics superinfer/kernels/fused/reference.py
// pins down:
//   RMSNorm   y = T(T(x * rsqrt(mean(x^2) + eps)) * w), fp32 statistics
//   RoPE      on lanes [OFFSET, OFFSET + ROTARY_DIM), fp32 maths, T result;
//             interleaved pairs (x[2i], x[2i+1]) or NeoX halves
//             a' = a cos - b sin, b' = a sin + b cos
//   cast      E4M3FN with one power-of-two scale per group:
//             sf = 2^ceil(log2(max(amax, 1e-4) / 448)), code = RNE(v / sf)
//             saturated to +-448 (tile_kernels per_token_cast, round_sf).
// The position of token t of request 0 is the one paged attention uses
// (multitoken_paged_attention_hopper.cuh:111): kv_len - num_tokens + t.

namespace kernel {

constexpr float V41_FP8_MAX = 448.0f;
constexpr float V41_AMAX_CLAMP = 1e-4f;

template <typename T>
__device__ __forceinline__ float v41_round(float x) {
  return static_cast<float>(static_cast<T>(x));
}

// the dequant scale of a group with this amax: a power of two, as fp32.
// 2^ceil(log2(RN(a / 448))) without the division: __fdiv_rn is an
// out-of-line slowpath call, and any call in worker_kernel makes ptxas
// serialize every wgmma (C7509). For normal a, RN(a / 448) <= 2^k iff
// a <= 448 * 2^k (the rounding margin above 448 * 2^k is 0.875 ulp of a, so
// no fp32 a falls in it): the scale is the least power of two p with
// 448 p >= a, which the rounded product estimates to within one step.
// Bit-identical to the __fdiv_rn form for every fp32 a >= 1e-4 (exhaustive).
__device__ __forceinline__ float v41_pow2_scale(float amax) {
  float const a = fmaxf(amax, V41_AMAX_CLAMP);
  float sf = __int_as_float(
      (__float_as_int(a * (1.0f / V41_FP8_MAX)) + 0x007FFFFF) & 0x7F800000);
  if (V41_FP8_MAX * sf < a) {
    sf *= 2.0f;
  } else if (V41_FP8_MAX * (0.5f * sf) >= a) {
    sf *= 0.5f;
  }
  return sf;
}

// the UE8M0 byte of a power-of-two scale
__device__ __forceinline__ uint8_t v41_ue8m0(float pow2_scale) {
  return static_cast<uint8_t>((__float_as_int(pow2_scale) >> 23) & 0xFF);
}

__device__ __forceinline__ uint8_t v41_to_e4m3(float x) {
  return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float v41_from_e4m3(uint8_t code) {
  __half_raw h = __nv_cvt_fp8_to_halfraw(code, __NV_E4M3);
  return __half2float(__half(h));
}

// a V4.1 FP8 KV record [HEAD_DIM E4M3 codes | HEAD_DIM / 32 UE8M0 bytes] -> value
template <int HEAD_DIM>
__device__ __forceinline__ float v41_record_value(uint8_t const *record,
                                                  int d) {
  int const e = static_cast<int>(record[HEAD_DIM + d / 32]) - 127;
  return ldexpf(v41_from_e4m3(record[d]), e);
}

// tokens this step and the kv length (both from request 0's paged-KV metadata)
template <int PAGE_SIZE>
__device__ __forceinline__ void v41_step(int const *qo_indptr,
                                         int const *kv_indptr,
                                         int const *last_page_len,
                                         int &num_tokens,
                                         int &kv_len) {
  num_tokens = qo_indptr[1] - qo_indptr[0];
  int const pages = kv_indptr[1] - kv_indptr[0];
  kv_len = (pages - 1) * PAGE_SIZE + last_page_len[0];
}

// the same with a position base (the DSpark draft pass; nullptr: the metadata
// as above): ROWS tokens at base[0] .. base[0] + ROWS - 1, so every
// p_t = kv_len - num_tokens + t formula gives base[0] + t
template <int PAGE_SIZE>
__device__ __forceinline__ void v41_step(int const *base,
                                         int rows,
                                         int const *qo_indptr,
                                         int const *kv_indptr,
                                         int const *last_page_len,
                                         int &num_tokens,
                                         int &kv_len) {
  if (base != nullptr) {
    num_tokens = rows;
    kv_len = base[0] + rows;
    return;
  }
  v41_step<PAGE_SIZE>(qo_indptr, kv_indptr, last_page_len, num_tokens, kv_len);
}

// block-wide sum; `scratch` holds 32 floats; every thread gets the total
__device__ __forceinline__ float v41_block_sum(float v, float *scratch) {
  int const lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  int const num_warps = (blockDim.x + 31) / 32;
#pragma unroll
  for (int o = 16; o > 0; o /= 2) {
    v += __shfl_xor_sync(0xffffffff, v, o);
  }
  __syncthreads();
  if (lane == 0) {
    scratch[warp] = v;
  }
  __syncthreads();
  float total = 0.0f;
  for (int w = 0; w < num_warps; ++w) {
    total += scratch[w];
  }
  return total;
}

// row[0, N) (T values held as float in shared memory) -> RMSNorm with weight w,
// in place, every element T-rounded. Ends with __syncthreads.
template <typename T, int N>
__device__ __forceinline__ void v41_rmsnorm_inplace(float *row,
                                                    T const *w,
                                                    float eps,
                                                    float *scratch) {
  float ss = 0.0f;
  for (int i = threadIdx.x; i < N; i += blockDim.x) {
    ss = fmaf(row[i], row[i], ss);
  }
  float const r = rsqrtf(v41_block_sum(ss, scratch) / N + eps);
  for (int i = threadIdx.x; i < N; i += blockDim.x) {
    row[i] = v41_round<T>(v41_round<T>(row[i] * r) * static_cast<float>(w[i]));
  }
  __syncthreads();
}

// forward RoPE on row[HEAD_DIM - ROTARY_DIM, HEAD_DIM) of each of HEADS rows
// at position pos, in place, T-rounded. Ends with __syncthreads.
template <typename T, typename TC, int HEADS, int HEAD_DIM, int ROTARY_DIM,
          bool INTERLEAVED>
__device__ __forceinline__ void v41_rope_inplace(float *rows,
                                                 TC const *cos_table,
                                                 TC const *sin_table,
                                                 int pos) {
  static_assert(ROTARY_DIM % 2 == 0 && ROTARY_DIM <= HEAD_DIM, "");
  constexpr int HALF = ROTARY_DIM / 2;
  constexpr int OFFSET = HEAD_DIM - ROTARY_DIM;
  for (int k = threadIdx.x; k < HEADS * HALF; k += blockDim.x) {
    float *h = rows + (k / HALF) * HEAD_DIM + OFFSET;
    int const i = k % HALF;
    int const ia = INTERLEAVED ? 2 * i : i;
    int const ib = INTERLEAVED ? 2 * i + 1 : i + HALF;
    float const c = static_cast<float>(cos_table[pos * HALF + i]);
    float const s = static_cast<float>(sin_table[pos * HALF + i]);
    float const a = h[ia], b = h[ib];
    h[ia] = v41_round<T>(a * c - b * s);
    h[ib] = v41_round<T>(a * s + b * c);
  }
  __syncthreads();
}

// row[0, HEAD_DIM) -> one V4.1 FP8 KV record (UE8M0 scale per 32 lanes):
// one warp per group of 32. Needs blockDim.x a multiple of 32.
template <int HEAD_DIM>
__device__ __forceinline__ void v41_store_record(float const *row,
                                                 uint8_t *record) {
  static_assert(HEAD_DIM % 32 == 0, "");
  int const lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  int const num_warps = blockDim.x / 32;
  for (int g = warp; g < HEAD_DIM / 32; g += num_warps) {
    float const v = row[g * 32 + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o /= 2) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
    }
    float const sf = v41_pow2_scale(amax);
    record[g * 32 + lane] = v41_to_e4m3(v * (1.0f / sf));
    if (lane == 0) {
      record[HEAD_DIM + g] = v41_ue8m0(sf);
    }
  }
}

// row[0, N) -> N E4M3 codes with one fp32 power-of-two scale over the row,
// computed by the calling warp alone; every lane gets the scale.
template <int N>
__device__ __forceinline__ float v41_cast_row_warp(float const *row,
                                                   uint8_t *codes) {
  int const lane = threadIdx.x % 32;
  float amax = 0.0f;
  for (int i = lane; i < N; i += 32) {
    amax = fmaxf(amax, fabsf(row[i]));
  }
#pragma unroll
  for (int o = 16; o > 0; o /= 2) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
  }
  float const sf = v41_pow2_scale(amax);
  float const inv = 1.0f / sf;
  for (int i = lane; i < N; i += 32) {
    codes[i] = v41_to_e4m3(row[i] * inv);
  }
  return sf;
}

} // namespace kernel
