// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Warp-level MXFP4 x fp16 tile for decode-sized M (<= 8 tokens), reading the
// weights Humming already stores for vLLM's MXFP4 MoE (no second copy).
//
// Humming's layout for 16-bit activations is int32 [E][K/16][N/64][lane][4]:
// per 16-wide K slab each lane loads 16 bytes, the A fragments of four
// mma.m16n8k16 covering 64 rows, so weights go HBM -> registers with no shared
// memory. Tokens are the n=8 side. In a fragment word, nibble p
// (p = 2 * row half + k half) is the lower-k element of the pair and nibble
// p + 4 the upper one. Masks and shifts turn each nibble pair into fp16x2
// equal to value * 2^-14, subnormal 0.5 included. Activations are staged as
// fp16 scaled by a per-token power of two, so the products are exact; the
// E8M0 group scale ([E][K/32][N], rows permuted so a lane's eight rows are
// eight consecutive bytes) is applied in fp32 on the accumulator after each
// 32-wide group, then 2^14 and the token scale are removed at the end.
#pragma once

#include <cuda_fp16.h>

#include <cstdint>

namespace superinfer::moe_gemm {

constexpr int kFragRows = 64;
constexpr int kSlabK = 16;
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

// A registers a0..a3 (rows g/g+8 x k 2c../2c+8..) take nibble pairs 0,2,1,3.
// Even and odd nibbles are first spread to one per byte in fp16 high-byte
// form (sign bit 7, magnitude bits 1..3); each register is then one byte
// select or mask.
__device__ __forceinline__ void dequant_e2m1(uint32_t q, uint32_t (&a)[4]) {
  const uint32_t even = ((q << 1) & 0x0E0E0E0Eu) | ((q << 4) & 0x80808080u);
  const uint32_t odd = ((q >> 3) & 0x0E0E0E0Eu) | (q & 0x80808080u);
  a[0] = __byte_perm(even, 0u, 0x2404);
  a[1] = even & 0xFF00FF00u;
  a[2] = __byte_perm(odd, 0u, 0x2404);
  a[3] = odd & 0xFF00FF00u;
}

__device__ __forceinline__ void mma_f16(float (&c)[4], const uint32_t (&a)[4],
                                        uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float e8m0_to_float(uint32_t byte) {
  return __uint_as_float(byte << 23);
}

// Eight E8M0 scales (one lane's uint2) as floats.
__device__ __forceinline__ void e8m0x8_to_float(uint2 s, float4 (&f)[2]) {
  f[0] =
      make_float4(e8m0_to_float(s.x & 0xFF), e8m0_to_float((s.x >> 8) & 0xFF),
                  e8m0_to_float((s.x >> 16) & 0xFF), e8m0_to_float(s.x >> 24));
  f[1] =
      make_float4(e8m0_to_float(s.y & 0xFF), e8m0_to_float((s.y >> 8) & 0xFF),
                  e8m0_to_float((s.y >> 16) & 0xFF), e8m0_to_float(s.y >> 24));
}

// One 32-wide K group of a 64-row tile: slabs w0, w1 with activation
// fragments x0, x1 ({b0, b1}); scale 2i / 2i+1 of sc is that of rows
// 16i+g / 16i+8+g.
__device__ __forceinline__ void tile_group(float (&acc)[4][4], const uint4& w0,
                                           const uint4& w1, const uint2& x0,
                                           const uint2& x1,
                                           const float4 (&sc)[2]) {
  const uint32_t w[2][4] = {{w0.x, w0.y, w0.z, w0.w}, {w1.x, w1.y, w1.z, w1.w}};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint32_t a[4];
    float t[4] = {0.f, 0.f, 0.f, 0.f};
    dequant_e2m1(w[0][i], a);
    mma_f16(t, a, x0.x, x0.y);
    dequant_e2m1(w[1][i], a);
    mma_f16(t, a, x1.x, x1.y);
    const float4& s = sc[i / 2];
    const float lo = i % 2 ? s.z : s.x;
    const float hi = i % 2 ? s.w : s.y;
    acc[i][0] = fmaf(lo, t[0], acc[i][0]);
    acc[i][1] = fmaf(lo, t[1], acc[i][1]);
    acc[i][2] = fmaf(hi, t[2], acc[i][2]);
    acc[i][3] = fmaf(hi, t[3], acc[i][3]);
  }
}

// Four e4m3 bytes as fp16x2 of bytes 0, 2 (lo) and 1, 3 (hi), each value
// * 2^-8 (subnormals included).
__device__ __forceinline__ void dequant_e4m3(uint32_t q, uint32_t& lo,
                                             uint32_t& hi) {
  const uint32_t e = q & 0x00FF00FFu, o = (q >> 8) & 0x00FF00FFu;
  lo = ((e & 0x00800080u) << 8) | ((e & 0x007F007Fu) << 7);
  hi = ((o & 0x00800080u) << 8) | ((o & 0x007F007Fu) << 7);
}

// One 16-wide K slab of a 64-row MXFP8 tile in Humming's 16-bit-activation
// layout: the lane's 32 bytes w0, w1 hold word j = row g + 8j at k 2c, 2c+8,
// 2c+1, 2c+9. Scales as in tile_group; products come out * 2^-8.
__device__ __forceinline__ void tile_slab_fp8(float (&acc)[4][4],
                                              const uint4& w0, const uint4& w1,
                                              const uint2& x,
                                              const float4 (&sc)[2]) {
  const uint32_t w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint32_t a[4];
    float t[4] = {0.f, 0.f, 0.f, 0.f};
    dequant_e4m3(w[2 * i], a[0], a[2]);
    dequant_e4m3(w[2 * i + 1], a[1], a[3]);
    mma_f16(t, a, x.x, x.y);
    const float4& s = sc[i / 2];
    const float lo = i % 2 ? s.z : s.x;
    const float hi = i % 2 ? s.w : s.y;
    acc[i][0] = fmaf(lo, t[0], acc[i][0]);
    acc[i][1] = fmaf(lo, t[1], acc[i][1]);
    acc[i][2] = fmaf(hi, t[2], acc[i][2]);
    acc[i][3] = fmaf(hi, t[3], acc[i][3]);
  }
}

// Activation fragment {b0, b1} of 16-wide slab s in stage_token's layout.
__device__ __forceinline__ uint2 x_slab(const uint4* xs, int s, int lane) {
  const uint4 v = xs[((s >> 2) * 2 + ((s >> 1) & 1)) * 32 + lane];
  return (s & 1) ? make_uint2(v.z, v.w) : make_uint2(v.x, v.y);
}

// Stage one token row of activations (k in [0, steps*64)) into the fragment
// layout xs[step][half][lane] read by x_slab, as fp16 scaled by 2^sigma.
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
