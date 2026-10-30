// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// The shared expert (gate_up GEMV, clamped SiLU-and-mul, down GEMV) for decode
// M <= 8 rows, reading the MXFP8 weights vLLM's Humming linear already holds
// (no second copy). Humming's 16-bit-activation layout is int32
// [K/16][N/64][lane][8]: per 16-wide K slab a lane loads 32 bytes, the A
// fragments of four mma.m16n8k16 over 64 rows; word j holds row g + 8j
// (g = lane / 4) at k 2c, 2c+8, 2c+1, 2c+9 (c = lane % 4). E8M0 scales are
// [K/32][N] with a block's rows permuted so lane g's eight rows are eight
// consecutive bytes. Bytes become fp16 by shifts (value * 2^-8, subnormals
// included); activations are fp16 scaled by a per-token power of two, so the
// products are exact and every sum is fp32 in a fixed order.
//
// gate_up: CTA (pair p, split s) sums 64 gate and 64 up rows (n-blocks p and
//   p + 9) over its K split; the last CTA of a pair to finish adds the splits
//   in order, rounds to bf16 as Humming's output, applies the clamp-SiLU and
//   writes h [M][576] bf16. down: CTA nb stages h and writes out rows
//   64 nb.. 64 nb + 63 for all tokens; launched with PDL, it loads its first
//   weights before waiting on gate_up.
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include "mxfp4_tile.cuh"

namespace superinfer::moe_gemm::shared_fp8 {

constexpr int kThreads = 256, kWarps = kThreads / 32;
constexpr int kHidden = 5120, kInter = 576;
constexpr int kPairs = kInter / kFragRows;  // 9
constexpr int kGroups13 = kHidden / 32;     // 160
constexpr int kGroups2 = kInter / 32;       // 18
constexpr int kSplits = 10;                 // gate_up K splits per pair
constexpr int kGroupsPerWarp = kGroups13 / (kSplits * kWarps);  // 2
static_assert(kGroupsPerWarp * kSplits * kWarps == kGroups13, "even split");
constexpr int kTile = kMaxTokens * kFragRows;  // one 64-row x 8-token tile

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;");
#endif
}
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

// fp16x2 of bytes 0, 2 (lo) and 1, 3 (hi) of four e4m3 bytes, each value
// * 2^-8.
__device__ __forceinline__ void e4m3x4_to_f16(uint32_t q, uint32_t& lo,
                                              uint32_t& hi) {
  const uint32_t e = q & 0x00FF00FFu, o = (q >> 8) & 0x00FF00FFu;
  lo = ((e & 0x00800080u) << 8) | ((e & 0x007F007Fu) << 7);
  hi = ((o & 0x00800080u) << 8) | ((o & 0x007F007Fu) << 7);
}

// One 32-wide K group of a 64-row tile: slab words w[slab][8], activation
// fragments x0, x1, the lane's eight row scales sc.
__device__ __forceinline__ void tile_group_fp8(float (&acc)[4][4],
                                               const uint4 (&w)[2][2],
                                               const uint2& x0, const uint2& x1,
                                               const float4 (&sc)[2]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float t[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      const uint4& v = w[s][i / 2];
      const uint32_t q0 = i % 2 ? v.z : v.x, q1 = i % 2 ? v.w : v.y;
      uint32_t a[4];
      e4m3x4_to_f16(q0, a[0], a[2]);
      e4m3x4_to_f16(q1, a[1], a[3]);
      mma_f16(t, a, s ? x1.x : x0.x, s ? x1.y : x0.y);
    }
    const float4& s = sc[i / 2];
    const float lo = i % 2 ? s.z : s.x;
    const float hi = i % 2 ? s.w : s.y;
    acc[i][0] = fmaf(lo, t[0], acc[i][0]);
    acc[i][1] = fmaf(lo, t[1], acc[i][1]);
    acc[i][2] = fmaf(hi, t[2], acc[i][2]);
    acc[i][3] = fmaf(hi, t[3], acc[i][3]);
  }
}

// Lane (g, c) of a tile accumulator holds rows 16i+g (+8) x tokens 2c, 2c+1.
__device__ __forceinline__ void store_tile(float* p, const float (&acc)[4][4]) {
  const int lane = threadIdx.x & 31, g = lane / 4, c = lane % 4;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int row = i * 16 + g;
    p[(2 * c) * kFragRows + row] = acc[i][0];
    p[(2 * c + 1) * kFragRows + row] = acc[i][1];
    p[(2 * c) * kFragRows + row + 8] = acc[i][2];
    p[(2 * c + 1) * kFragRows + row + 8] = acc[i][3];
  }
}

struct Weights {
  const uint4* w;  // int32 [K/16][N_pad/64][32][8] as uint4 [..][32][2]
  const uint2* s;  // e8m0 [K/32][N_pad] as uint2 [..][N_pad/8]
  int n_blocks;    // N_pad / 64
  int n_pad;
  // Lane data of n-block nb, K group kg (two slabs) and its eight scales.
  __device__ void load(int nb, int kg, int lane, uint4 (&v)[2][2],
                       uint2& sc) const {
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      const uint4* p =
          w + ((size_t(2 * kg + s) * n_blocks + nb) * 32 + lane) * 2;
      v[s][0] = ldg_stream(p);
      v[s][1] = ldg_stream(p + 1);
    }
    sc = __ldg(s + (size_t(kg) * n_pad + nb * kFragRows) / 8 + lane / 4);
  }
};

__global__ void __launch_bounds__(kThreads)
    gate_up_act(const __nv_bfloat16* __restrict__ x, int tokens, Weights wt,
                float* __restrict__ part, int* __restrict__ counters,
                __nv_bfloat16* __restrict__ h, float limit, int mutant) {
  pdl_trigger();
  __shared__ uint4 xs[kGroupsPerWarp * kWarps / 2 * 2 * 32];
  __shared__ float inv[kMaxTokens];
  __shared__ float red[kWarps][2][kTile];
  __shared__ bool last;
  const int pair = blockIdx.x / kSplits, split = blockIdx.x % kSplits;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int g0 = split * kGroupsPerWarp * kWarps;  // first K group of the CTA
  constexpr int kSteps = kGroupsPerWarp * kWarps / 2;  // 64-wide steps
  // Issue this warp's weight loads first; x staging overlaps them.
  uint4 v[kGroupsPerWarp][2][2][2];
  uint2 sv[kGroupsPerWarp][2];
#pragma unroll
  for (int j = 0; j < kGroupsPerWarp; ++j) {
    const int kg = g0 + warp * kGroupsPerWarp + j;
    wt.load(pair, kg, lane, v[j][0], sv[j][0]);
    wt.load(pair + kPairs, kg, lane, v[j][1], sv[j][1]);
  }
  const __nv_bfloat16* xrow = x + size_t(warp) * kHidden + g0 * 32;
  const float inv_w =
      stage_token(xs, kSteps, warp, warp < tokens, [&](int k, float* f) {
        const uint4 r = *reinterpret_cast<const uint4*>(xrow + k);
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&r);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 t = __bfloat1622float2(b[i]);
          f[2 * i] = t.x;
          f[2 * i + 1] = t.y;
        }
      });
  if (lane == 0) inv[warp] = inv_w;
  __syncthreads();
  float acc[2][4][4] = {};
#pragma unroll
  for (int j = 0; j < kGroupsPerWarp; ++j) {
    const int lg = warp * kGroupsPerWarp + j;  // K group within the CTA
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      float4 sc[2];
      uint2 s = sv[j][u];
      if (mutant == 1) s = sv[(j + 1) % kGroupsPerWarp][u];
      e8m0x8_to_float(s, sc);
      tile_group_fp8(acc[u], v[j][u], x_slab(xs, 2 * lg, lane),
                     x_slab(xs, 2 * lg + 1, lane), sc);
    }
  }
  store_tile(red[warp][0], acc[0]);
  store_tile(red[warp][1], acc[1]);
  __syncthreads();
  // CTA partial: warps summed in order, 2^8 and token scales applied.
  float* mine = part + size_t(pair * kSplits + split) * 2 * kTile;
  for (int i = threadIdx.x; i < 2 * kTile; i += kThreads) {
    const int u = i / kTile, r = i % kTile, t = r / kFragRows;
    if (t >= tokens) continue;
    float sum = 0.f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) sum += red[w][u][r];
    mine[i] = sum * 256.f * inv[t];
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) last = atomicAdd(&counters[pair], 1) == kSplits - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  const float* all = part + size_t(pair * kSplits) * 2 * kTile;
  for (int i = threadIdx.x; i < tokens * kFragRows; i += kThreads) {
    const int t = i / kFragRows, row = i % kFragRows;
    float gsum = 0.f, usum = 0.f;
    for (int s = 0; s < kSplits; ++s) {
      gsum += __ldcg(all + s * 2 * kTile + t * kFragRows + row);
      usum += __ldcg(all + s * 2 * kTile + kTile + t * kFragRows + row);
    }
    const float gt = fminf(__bfloat162float(__float2bfloat16(gsum)), limit);
    const float ut =
        fmaxf(-limit, fminf(__bfloat162float(__float2bfloat16(usum)), limit));
    // As vLLM's act_and_mul: silu rounded to bf16, then the product.
    const float silu =
        __bfloat162float(__float2bfloat16(gt / (1.f + expf(-gt))));
    h[size_t(t) * kInter + pair * kFragRows + row] =
        __float2bfloat16(silu * ut);
  }
  if (threadIdx.x == 0) counters[pair] = 0;
}

// Warp w takes K groups w, w + 8, w + 16 (< 18) of its CTA's n-block.
constexpr int kMaxGroups2 = (kGroups2 + kWarps - 1) / kWarps;  // 3

__global__ void __launch_bounds__(kThreads)
    down(const __nv_bfloat16* __restrict__ h, int tokens, Weights wt,
         __nv_bfloat16* __restrict__ out, int mutant) {
  __shared__ uint4 hs[kInter / kStepK * 2 * 32];
  __shared__ float inv[kMaxTokens];
  __shared__ float red[kWarps][kTile];
  const int nb = blockIdx.x;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  uint4 v[kMaxGroups2][2][2];
  uint2 sv[kMaxGroups2];
#pragma unroll
  for (int j = 0; j < kMaxGroups2; ++j) {
    const int kg = warp + j * kWarps;
    if (kg < kGroups2) wt.load(nb, kg, lane, v[j], sv[j]);
  }
  pdl_wait();
  const __nv_bfloat16* hrow = h + size_t(warp) * kInter;
  const float inv_w = stage_token(
      hs, kInter / kStepK, warp, warp < tokens, [&](int k, float* f) {
        const uint4 r = *reinterpret_cast<const uint4*>(hrow + k);
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&r);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 t = __bfloat1622float2(b[i]);
          f[2 * i] = t.x;
          f[2 * i + 1] = t.y;
        }
      });
  if (lane == 0) inv[warp] = inv_w;
  __syncthreads();
  float acc[4][4] = {};
#pragma unroll
  for (int j = 0; j < kMaxGroups2; ++j) {
    const int kg = warp + j * kWarps;
    if (kg < kGroups2) {
      float4 sc[2];
      e8m0x8_to_float(mutant == 1 ? sv[0] : sv[j], sc);
      tile_group_fp8(acc, v[j], x_slab(hs, 2 * kg, lane),
                     x_slab(hs, 2 * kg + 1, lane), sc);
    }
  }
  store_tile(red[warp], acc);
  __syncthreads();
  for (int i = threadIdx.x; i < tokens * kFragRows; i += kThreads) {
    const int t = i / kFragRows, row = i % kFragRows;
    float sum = 0.f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) sum += red[w][i];
    out[size_t(t) * kHidden + nb * kFragRows + row] =
        __float2bfloat16(sum * 256.f * inv[t]);
  }
}

// x [M, 5120] bf16 -> out [M, 5120] bf16 through the shared expert whose
// Humming MXFP8 tensors are w13/s13 (gate_up, N 1152 padded to n_pad13) and
// w2/s2 (down, K 576 padded). part / counters / h are scratch (counters zero).
void forward(torch::Tensor x, torch::Tensor w13, torch::Tensor s13,
             torch::Tensor w2, torch::Tensor s2, torch::Tensor part,
             torch::Tensor counters, torch::Tensor h, torch::Tensor out,
             double limit, bool pdl, int64_t mutant) {
  const int tokens = x.size(0);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.size(1) == kHidden &&
              x.is_contiguous());
  TORCH_CHECK(tokens >= 1 && tokens <= kMaxTokens, "tokens must be 1..8");
  TORCH_CHECK(out.sizes() == x.sizes() && out.scalar_type() == at::kBFloat16 &&
              out.is_contiguous());
  TORCH_CHECK(w13.scalar_type() == at::kInt && w2.scalar_type() == at::kInt);
  TORCH_CHECK(s13.element_size() == 1 && s2.element_size() == 1);
  const int n_pad13 = s13.size(1), n_pad2 = s2.size(1);
  TORCH_CHECK(w13.numel() * 4 == int64_t(kHidden) * n_pad13 &&
              s13.size(0) == kGroups13 && n_pad13 >= 2 * kInter &&
              n_pad13 % kFragRows == 0);
  TORCH_CHECK(n_pad2 == kHidden && s2.size(0) * 32 >= kInter &&
              w2.numel() * 4 == int64_t(s2.size(0)) * 32 * kHidden);
  TORCH_CHECK(part.numel() >= int64_t(kPairs) * kSplits * 2 * kTile);
  TORCH_CHECK(counters.numel() >= kPairs && h.numel() >= kMaxTokens * kInter);
  const Weights wt13 = {reinterpret_cast<const uint4*>(w13.data_ptr()),
                        reinterpret_cast<const uint2*>(s13.data_ptr()),
                        n_pad13 / kFragRows, n_pad13};
  const Weights wt2 = {reinterpret_cast<const uint4*>(w2.data_ptr()),
                       reinterpret_cast<const uint2*>(s2.data_ptr()),
                       kHidden / kFragRows, kHidden};
  const c10::cuda::CUDAGuard guard(x.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  int major = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(
      &major, cudaDevAttrComputeCapabilityMajor, x.get_device()));
  auto* hp = reinterpret_cast<__nv_bfloat16*>(h.data_ptr());
  gate_up_act<<<kPairs * kSplits, kThreads, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), tokens, wt13,
      part.data_ptr<float>(), counters.data_ptr<int>(), hp, float(limit),
      int(mutant));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  cudaLaunchAttribute attr;
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t c = {};
  c.gridDim = dim3(kHidden / kFragRows);
  c.blockDim = dim3(kThreads);
  c.stream = stream;
  if (pdl && major >= 9) {
    c.attrs = &attr;
    c.numAttrs = 1;
  }
  C10_CUDA_CHECK(cudaLaunchKernelEx(
      &c, down, static_cast<const __nv_bfloat16*>(hp), tokens, wt2,
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), int(mutant)));
}

}  // namespace superinfer::moe_gemm::shared_fp8

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &superinfer::moe_gemm::shared_fp8::forward);
}
