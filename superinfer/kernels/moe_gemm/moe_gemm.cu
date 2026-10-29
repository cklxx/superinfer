// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// V4.1 routed experts for decode (<= 8 tokens): W13 + clamped SwiGLU, then
// W2 + routing-weighted sum, over the step's expert union. Two launches, no
// align/sort: every expert in the union runs on all tokens (M <= 8 is one
// n=8 MMA column either way) and the weighted sum picks the routed pairs.
//
// w13_act: CTA = (expert, 64 gate + 64 up rows, 1280-wide K chunk), 8 warps
//   x one 16-row tile. fp32 partials; the last CTA of a row block sums the
//   chunks in fixed order, rounds gate/up to bf16, applies the clamped SiLU
//   and writes h (bf16).
// w2_sum: CTA = (expert, 256 output rows), 8 warps x two tiles over the full
//   K. Writes y (bf16); the last CTA of a row block forms
//   out = bf16(sum_k w[t,k] * y[expert(t,k)][t]) in top-k order.
// Both reductions are fixed-order, so outputs are bitwise reproducible. On
// sm_90 w2_sum is a programmatic dependent launch: it loads its weights
// while w13_act drains and waits only before reading h.
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include "mxfp4_tile.cuh"

namespace superinfer::moe_gemm {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
// Build knobs (moe_gemm.py passes them from SI_MOE_* env vars).
#ifndef SI_CHUNK13
  #define SI_CHUNK13 1280
#endif
#ifndef SI_TILES2
  #define SI_TILES2 2
#endif
#ifndef SI_W13_MINB
  #define SI_W13_MINB 2
#endif
#ifndef SI_W2_MINB
  #define SI_W2_MINB 2
#endif
constexpr int kChunk13 = SI_CHUNK13;
constexpr int kSteps13 = kChunk13 / kStepK;
constexpr int kRows13 = kWarps * kTileRows;  // 64 gate + 64 up rows
constexpr int kTiles2 = SI_TILES2;
constexpr int kRows2 = kWarps * kTiles2 * kTileRows;
constexpr int kMaxSlots = 64;
constexpr int kMaxExperts = 1024;

struct Union {
  uint32_t bits[32];
  int prefix[33];
};

// Distinct experts of the step, ascending id. Returns their count.
__device__ int build_union(Union& u, const int* topk_ids, int slots,
                           int num_experts) {
  if (threadIdx.x < 32) u.bits[threadIdx.x] = 0;
  __syncthreads();
  for (int i = threadIdx.x; i < slots; i += blockDim.x) {
    const int e = topk_ids[i];
    if (e >= 0 && e < num_experts) atomicOr(&u.bits[e >> 5], 1u << (e & 31));
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    const int count = __popc(u.bits[threadIdx.x]);
    int inclusive = count;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, inclusive, off);
      if (int(threadIdx.x) >= off) inclusive += v;
    }
    u.prefix[threadIdx.x] = inclusive - count;
    if (threadIdx.x == 31) u.prefix[32] = inclusive;
  }
  __syncthreads();
  return u.prefix[32];
}

__device__ int union_expert(const Union& u, int d) {
  int w = 0;
  while (w < 31 && u.prefix[w + 1] <= d) ++w;
  uint32_t m = u.bits[w];
  for (int n = d - u.prefix[w]; n; --n) m &= m - 1;
  return w * 32 + __ffs(m) - 1;
}

__device__ int union_rank(const Union& u, int e) {
  return u.prefix[e >> 5] + __popc(u.bits[e >> 5] & ((1u << (e & 31)) - 1));
}

__device__ __forceinline__ void load_bf16x8(const __nv_bfloat16* p, float* v) {
  const uint4 raw = *reinterpret_cast<const uint4*>(p);
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(h[i]);
    v[2 * i] = f.x;
    v[2 * i + 1] = f.y;
  }
}

// Opt-in phase stamps (SI_MOE_STAMPS=1): per CTA, thread 0 records
// %globaltimer at entry/exit, %smid and clock64 at phase boundaries.
constexpr int kStampCtas = 8192, kStampSlots = 12;
#ifdef SI_STAMPS
__device__ unsigned long long g_stamps[2][kStampCtas][kStampSlots];
__device__ __forceinline__ unsigned long long* stamp_row(int kernel) {
  return threadIdx.x == 0 && blockIdx.x < kStampCtas
             ? g_stamps[kernel][blockIdx.x]
             : nullptr;
}
__device__ __forceinline__ void stamp_begin(int kernel) {
  if (auto* row = stamp_row(kernel)) {
    unsigned long long t;
    unsigned sm;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    row[0] = t;
    row[1] = sm;
    row[2] = clock64();
  }
}
__device__ __forceinline__ void stamp(int kernel, int phase) {
  if (auto* row = stamp_row(kernel)) row[2 + phase] = clock64();
}
__device__ __forceinline__ void stamp_end(int kernel) {
  if (auto* row = stamp_row(kernel)) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    row[kStampSlots - 1] = t;
  }
}
#else
__device__ __forceinline__ void stamp_begin(int) {}
__device__ __forceinline__ void stamp(int, int) {}
__device__ __forceinline__ void stamp_end(int) {}
#endif

__device__ __forceinline__ float bf16_round(float v) {
  return __bfloat162float(__float2bfloat16_rn(v));
}

// Signals the last CTA of a group; it also re-arms the counter.
__device__ bool arrive_last(int* counter, int expected) {
  __shared__ int last;
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    last = atomicAdd(counter, 1) == expected - 1;
    if (last) *counter = 0;
  }
  __syncthreads();
  if (last) __threadfence();
  return last;
}

__global__ void __launch_bounds__(kThreads, SI_W13_MINB)
    w13_act_kernel(const __nv_bfloat16* __restrict__ x,
                   const int* __restrict__ topk_ids, int slots, int tokens,
                   int hidden, int num_experts, const uint4* __restrict__ w13,
                   const uint32_t* __restrict__ s13, int row_blocks, int chunks,
                   float* __restrict__ part, __nv_bfloat16* __restrict__ h,
                   int* __restrict__ counters, int inter, float limit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;");
#endif
  __shared__ Union u;
  __shared__ uint4 xs[kSteps13 * 2 * 32];
  __shared__ float4 sc[kWarps * kSteps13 * 8];
  __shared__ float inv[kMaxTokens];

  const int chunk = blockIdx.x % chunks;
  const int rb = (blockIdx.x / chunks) % row_blocks;
  const int d = blockIdx.x / (chunks * row_blocks);
  stamp_begin(0);
  if (d >= build_union(u, topk_ids, slots, num_experts)) return;
  const int e = union_expert(u, d);
  stamp(0, 1);

  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const size_t cta = (size_t(e) * row_blocks + rb) * chunks + chunk;
  const uint4* wp = w13 + (cta * kWarps + warp) * kSteps13 * 32 + lane;
  uint4 wq[kSteps13];
#pragma unroll
  for (int j = 0; j < kSteps13; ++j) wq[j] = ldg_stream(wp + j * 32);
  stamp(0, 2);

  const uint32_t* sp = s13 + cta * kWarps * kSteps13 * 8;
  for (int i = threadIdx.x; i < kWarps * kSteps13 * 8; i += kThreads)
    sc[i] = e8m0x4_to_float4(__ldg(sp + i));
  const __nv_bfloat16* xrow =
      x + size_t(warp) * hidden + size_t(chunk) * kChunk13;
  const float inv_w =
      stage_token(xs, kSteps13, warp, warp < tokens,
                  [&](int k, float* v) { load_bf16x8(xrow + k, v); });
  if (lane == 0) inv[warp] = inv_w;
  __syncthreads();
  stamp(0, 3);

  const int g = lane / 4, c = lane % 4;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int j = 0; j < kSteps13; ++j)
    tile_step(acc, wq[j], xs[(j * 2) * 32 + lane], xs[(j * 2 + 1) * 32 + lane],
              sc[(warp * kSteps13 + j) * 8 + g]);

  stamp(0, 4);
  const size_t group = size_t(d) * row_blocks + rb;
  float* pp = part + (group * chunks + chunk) * kMaxTokens * kRows13;
  const int row = warp * kTileRows + g;
  const float f0 = 16384.f * inv[2 * c], f1 = 16384.f * inv[2 * c + 1];
  pp[(2 * c) * kRows13 + row] = acc[0] * f0;
  pp[(2 * c + 1) * kRows13 + row] = acc[1] * f1;
  pp[(2 * c) * kRows13 + row + 8] = acc[2] * f0;
  pp[(2 * c + 1) * kRows13 + row + 8] = acc[3] * f1;

  const bool last = arrive_last(counters + group, chunks);
  stamp(0, 5);
  if (!last) return stamp_end(0);
  const float* pb = part + group * chunks * kMaxTokens * kRows13;
  constexpr int half = kRows13 / 2;
  for (int i = threadIdx.x; i < tokens * half; i += kThreads) {
    const int t = i / half, r = i % half;
    float gate = 0.f, up = 0.f;
    for (int s = 0; s < chunks; ++s) {
      const float* p = pb + (s * kMaxTokens + t) * kRows13;
      gate += __ldcg(p + r);
      up += __ldcg(p + half + r);
    }
    gate = fminf(bf16_round(gate), limit);
    up = fmaxf(-limit, fminf(bf16_round(up), limit));
    const float act = gate / (1.f + expf(-gate)) * up;
    h[(size_t(d) * kMaxTokens + t) * inter + rb * half + r] =
        __float2bfloat16_rn(act);
  }
  stamp(0, 6);
  stamp_end(0);
}

template <int kSteps>
__global__ void __launch_bounds__(kThreads, SI_W2_MINB)
    w2_sum_kernel(const float* __restrict__ topk_weights,
                  const int* __restrict__ topk_ids, int top_k, int tokens,
                  int num_experts, const uint4* __restrict__ w2,
                  const uint32_t* __restrict__ s2, int row_blocks,
                  const __nv_bfloat16* __restrict__ h,
                  __nv_bfloat16* __restrict__ y, int* __restrict__ counters,
                  __nv_bfloat16* __restrict__ out, int hidden) {
  constexpr int inter = kSteps * kStepK;
  __shared__ Union u;
  __shared__ uint4 xs[kSteps * 2 * 32];
  __shared__ float4 sc[kWarps * kTiles2 * kSteps * 8];
  __shared__ float inv[kMaxTokens];

  const int rb = blockIdx.x % row_blocks;
  const int d = blockIdx.x / row_blocks;
  stamp_begin(1);
  const int num_union = build_union(u, topk_ids, tokens * top_k, num_experts);
  if (d >= num_union) return;
  const int e = union_expert(u, d);
  stamp(1, 1);

  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const size_t cta = size_t(e) * row_blocks + rb;
  const uint4* wp = w2 + (cta * kWarps + warp) * kTiles2 * kSteps * 32 + lane;
  uint4 wq[kTiles2][kSteps];
#pragma unroll
  for (int t = 0; t < kTiles2; ++t)
#pragma unroll
    for (int j = 0; j < kSteps; ++j)
      wq[t][j] = ldg_stream(wp + (t * kSteps + j) * 32);

  const uint32_t* sp = s2 + cta * kWarps * kTiles2 * kSteps * 8;
  for (int i = threadIdx.x; i < kWarps * kTiles2 * kSteps * 8; i += kThreads)
    sc[i] = e8m0x4_to_float4(__ldg(sp + i));
  stamp(1, 2);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  stamp(1, 3);
  const __nv_bfloat16* hrow = h + (size_t(d) * kMaxTokens + warp) * inter;
  const float inv_w =
      stage_token(xs, kSteps, warp, warp < tokens,
                  [&](int k, float* v) { load_bf16x8(hrow + k, v); });
  if (lane == 0) inv[warp] = inv_w;
  __syncthreads();
  stamp(1, 4);

  const int g = lane / 4, c = lane % 4;
  const float f0 = 16384.f * inv[2 * c], f1 = 16384.f * inv[2 * c + 1];
  __nv_bfloat16* yd = y + size_t(d) * kMaxTokens * hidden + size_t(rb) * kRows2;
#pragma unroll
  for (int t = 0; t < kTiles2; ++t) {
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int j = 0; j < kSteps; ++j)
      tile_step(acc, wq[t][j], xs[(j * 2) * 32 + lane],
                xs[(j * 2 + 1) * 32 + lane],
                sc[((warp * kTiles2 + t) * kSteps + j) * 8 + g]);
    const int row = (warp * kTiles2 + t) * kTileRows + g;
    yd[size_t(2 * c) * hidden + row] = __float2bfloat16_rn(acc[0] * f0);
    yd[size_t(2 * c + 1) * hidden + row] = __float2bfloat16_rn(acc[1] * f1);
    yd[size_t(2 * c) * hidden + row + 8] = __float2bfloat16_rn(acc[2] * f0);
    yd[size_t(2 * c + 1) * hidden + row + 8] = __float2bfloat16_rn(acc[3] * f1);
  }

  stamp(1, 5);
  const bool last = arrive_last(counters + rb, num_union);
  stamp(1, 6);
  if (!last) return stamp_end(1);
  const unsigned short* ys = reinterpret_cast<const unsigned short*>(y);
  for (int i = threadIdx.x; i < tokens * kRows2; i += kThreads) {
    const int t = i / kRows2, r = rb * kRows2 + i % kRows2;
    float sum = 0.f;
    for (int k = 0; k < top_k; ++k) {
      const int dk = union_rank(u, topk_ids[t * top_k + k]);
      const unsigned short bits =
          __ldcg(ys + (size_t(dk) * kMaxTokens + t) * hidden + r);
      sum += topk_weights[t * top_k + k] *
             __bfloat162float(__ushort_as_bfloat16(bits));
    }
    out[size_t(t) * hidden + r] = __float2bfloat16_rn(sum);
  }
  stamp(1, 7);
  stamp_end(1);
}

void forward(torch::Tensor x, torch::Tensor topk_weights,
             torch::Tensor topk_ids, torch::Tensor w13, torch::Tensor s13,
             torch::Tensor w2, torch::Tensor s2, torch::Tensor part,
             torch::Tensor h, torch::Tensor y, torch::Tensor counters,
             torch::Tensor out, int64_t num_experts, int64_t inter,
             double limit, bool pdl) {
  const int tokens = x.size(0), hidden = x.size(1), top_k = topk_ids.size(1);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 &&
              out.scalar_type() == at::kBFloat16);
  TORCH_CHECK(topk_weights.scalar_type() == at::kFloat);
  TORCH_CHECK(topk_ids.scalar_type() == at::kInt);
  TORCH_CHECK(x.is_contiguous() && out.is_contiguous() &&
              topk_ids.is_contiguous() && topk_weights.is_contiguous());
  TORCH_CHECK(tokens >= 1 && tokens <= kMaxTokens, "tokens must be 1..8");
  TORCH_CHECK(tokens * top_k <= kMaxSlots, "tokens x top_k must be <= 64");
  TORCH_CHECK(num_experts <= kMaxExperts);
  TORCH_CHECK(hidden % kChunk13 == 0 && hidden % kRows2 == 0);
  TORCH_CHECK(inter % (kRows13 / 2) == 0 && inter % kStepK == 0);
  const int row_blocks13 = inter / (kRows13 / 2), chunks = hidden / kChunk13;
  const int row_blocks2 = hidden / kRows2;
  const int max_union = std::min<int64_t>(tokens * top_k, num_experts);
  TORCH_CHECK(part.numel() >= int64_t(kMaxSlots) * row_blocks13 * chunks *
                                  kMaxTokens * kRows13);
  TORCH_CHECK(h.numel() >= int64_t(kMaxSlots) * kMaxTokens * inter);
  TORCH_CHECK(y.numel() >= int64_t(kMaxSlots) * kMaxTokens * hidden);
  TORCH_CHECK(counters.numel() >= kMaxSlots * row_blocks13 + row_blocks2);

  const c10::cuda::CUDAGuard guard(x.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  int major = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(
      &major, cudaDevAttrComputeCapabilityMajor, x.get_device()));
  int* counters13 = counters.data_ptr<int>();
  int* counters2 = counters13 + kMaxSlots * row_blocks13;

  w13_act_kernel<<<max_union * row_blocks13 * chunks, kThreads, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      topk_ids.data_ptr<int>(), tokens * top_k, tokens, hidden, num_experts,
      reinterpret_cast<const uint4*>(w13.data_ptr()),
      reinterpret_cast<const uint32_t*>(s13.data_ptr()), row_blocks13, chunks,
      part.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(h.data_ptr()),
      counters13, inter, float(limit));
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  TORCH_CHECK(inter == 9 * kStepK, "w2_sum is built for intermediate 576");
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(max_union * row_blocks2);
  config.blockDim = dim3(kThreads);
  config.stream = stream;
  cudaLaunchAttribute attr;
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  if (pdl && major >= 9) {
    config.attrs = &attr;
    config.numAttrs = 1;
  }
  C10_CUDA_CHECK(cudaLaunchKernelEx(
      &config, w2_sum_kernel<9>, topk_weights.data_ptr<float>(),
      static_cast<const int*>(topk_ids.data_ptr<int>()), top_k, tokens,
      int(num_experts), reinterpret_cast<const uint4*>(w2.data_ptr()),
      reinterpret_cast<const uint32_t*>(s2.data_ptr()), row_blocks2,
      reinterpret_cast<const __nv_bfloat16*>(h.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), counters2,
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), hidden));
}

// Copies out and clears the phase stamps (empty unless built with them).
torch::Tensor take_stamps() {
#ifdef SI_STAMPS
  auto host = torch::empty({2, kStampCtas, kStampSlots}, torch::kInt64);
  C10_CUDA_CHECK(
      cudaMemcpyFromSymbol(host.data_ptr(), g_stamps, host.nbytes()));
  void* dev = nullptr;
  C10_CUDA_CHECK(cudaGetSymbolAddress(&dev, g_stamps));
  C10_CUDA_CHECK(cudaMemset(dev, 0, host.nbytes()));
  return host;
#else
  return torch::empty({0}, torch::kInt64);
#endif
}

}  // namespace superinfer::moe_gemm

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &superinfer::moe_gemm::forward);
  m.def("take_stamps", &superinfer::moe_gemm::take_stamps);
}
