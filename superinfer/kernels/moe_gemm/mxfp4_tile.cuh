// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Warp-level MXFP4 x fp16 tile for decode-sized M (<= 8 tokens).
//
// One warp owns 16 weight rows and walks K in 64-wide steps. Per step each
// lane loads 16 bytes that are exactly its A fragments for four
// mma.m16n8k16 (the repack in moe_gemm.py puts them there), so weights go
// HBM -> registers with no shared memory. Tokens are the n=8 side.
//
// Each 32-bit word holds the 8 E2M1 values of one A fragment, pre-placed so
// that a mask (plus a shift for three of the four registers) yields fp16x2
// equal to value * 2^-14, subnormal 0.5 included. Activations are staged as
// fp16 scaled by a per-token power of two, so the products are exact; the
// E8M0 group scale is applied in fp32 on the accumulator after each 32-wide
// group, then 2^14 and the token scale are removed at the end.
#pragma once

#include <cuda_fp16.h>

#include <cstdint>

namespace superinfer::moe_gemm {

constexpr int kTileRows = 16;
constexpr int kStepK = 64;
constexpr int kMaxTokens = 8;

__device__ __forceinline__ uint4 ldg_stream(const uint4* ptr) {
  uint4 v;
  asm volatile(
      "ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr));
  return v;
}

// A fragment registers a0..a3 (rows g/g+8 x k 2c../2c+8..) from one word.
// a2/a3 need two shifts (sign and magnitude move by different amounts); the
// multiply adds both shifted copies at once, and they never overlap.
__device__ __forceinline__ void dequant_e2m1(uint32_t q, uint32_t (&a)[4]) {
  a[0] = q & 0x8E008E00u;
  a[1] = (q << 3) & 0x8E008E00u;
  a[2] = ((q & 0x20382038u) * ((1u << 6) + (1u << 2))) & 0x8E008E00u;
  a[3] = ((q & 0x40074007u) * ((1u << 9) + (1u << 1))) & 0x8E008E00u;
}

__device__ __forceinline__ void mma_f16(float (&c)[4], const uint32_t (&a)[4],
                                        uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// One 64-wide K step: words w.x,w.y are group 0, w.z,w.w group 1.
// x0/x1 hold {b0,b1} of MMAs 0,1 and 2,3; sc = scale of
// (row g, grp0), (row g+8, grp0), (row g, grp1), (row g+8, grp1).
__device__ __forceinline__ void tile_step(float (&acc)[4], const uint4& w,
                                          const uint4& x0, const uint4& x1,
                                          const float4& sc) {
  uint32_t a[4];
  float t[4] = {0.f, 0.f, 0.f, 0.f};
  dequant_e2m1(w.x, a);
  mma_f16(t, a, x0.x, x0.y);
  dequant_e2m1(w.y, a);
  mma_f16(t, a, x0.z, x0.w);
  acc[0] = fmaf(sc.x, t[0], acc[0]);
  acc[1] = fmaf(sc.x, t[1], acc[1]);
  acc[2] = fmaf(sc.y, t[2], acc[2]);
  acc[3] = fmaf(sc.y, t[3], acc[3]);
  float u[4] = {0.f, 0.f, 0.f, 0.f};
  dequant_e2m1(w.z, a);
  mma_f16(u, a, x1.x, x1.y);
  dequant_e2m1(w.w, a);
  mma_f16(u, a, x1.z, x1.w);
  acc[0] = fmaf(sc.z, u[0], acc[0]);
  acc[1] = fmaf(sc.z, u[1], acc[1]);
  acc[2] = fmaf(sc.w, u[2], acc[2]);
  acc[3] = fmaf(sc.w, u[3], acc[3]);
}

__device__ __forceinline__ float e8m0_to_float(uint32_t byte) {
  return __uint_as_float(byte << 23);
}

__device__ __forceinline__ float4 e8m0x4_to_float4(uint32_t s) {
  return make_float4(e8m0_to_float(s & 0xFF), e8m0_to_float((s >> 8) & 0xFF),
                     e8m0_to_float((s >> 16) & 0xFF), e8m0_to_float(s >> 24));
}

// Stage one token row of activations (k in [0, steps*64)) into the fragment
// layout xs[step][half][lane] read by tile_step, as fp16 scaled by 2^sigma.
// Called by one warp per token slot; returns 2^-sigma (1 for empty slots).
template <typename Load>
__device__ __forceinline__ float stage_token(uint4* xs, int steps, int token,
                                             bool valid, Load load) {
  const int lane = threadIdx.x & 31;
  const int k_len = steps * kStepK;
  float amax = 0.f;
  if (valid) {
    for (int k = lane * 8; k < k_len; k += 256) {
      float v[8];
      load(k, v);
#pragma unroll
      for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
    }
  }
#pragma unroll
  for (int off = 16; off; off >>= 1)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
  // amax * 2^sigma lands in [2^14, 2^15): bf16 values stay exact in fp16.
  int sigma = 0;
  if (amax > 0.f) {
    sigma = 14 - (int((__float_as_uint(amax) >> 23) & 0xFF) - 127);
    sigma = max(-60, min(60, sigma));
  }
  const float up = __uint_as_float(uint32_t(127 + sigma) << 23);
  uint32_t* xw = reinterpret_cast<uint32_t*>(xs);
  for (int k = lane * 8; k < k_len; k += 256) {
    float v[8];
    if (valid) {
      load(k, v);
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = 0.f;
    }
    const int step = k / kStepK, r = k % kStepK;
    const int mma = r / 16, hi = (r % 16) / 8;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      __half2 h2 = __floats2half2_rn(v[2 * c] * up, v[2 * c + 1] * up);
      const int idx =
          ((step * 2 + mma / 2) * 32 + token * 4 + c) * 4 + (mma % 2) * 2 + hi;
      xw[idx] = *reinterpret_cast<uint32_t*>(&h2);
    }
  }
  return __uint_as_float(uint32_t(127 - sigma) << 23);
}

}  // namespace superinfer::moe_gemm
