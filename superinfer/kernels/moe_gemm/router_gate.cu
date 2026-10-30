// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Gate G2 of the fused MoE layer spec: the router phase of a persistent
// layer kernel, timed on its own. A cooperative grid at the fused kernel's
// residency (dynamic smem sized like the ring) computes the gate logits
// (bf16 x [T, 5120] . bf16 W [384, 5120], fp32 partials per 1280-wide K
// chunk), crosses one grid barrier, then every CTA picks each token's top-6
// (sqrt(softplus) scores, + bias for selection) and the distinct-expert count.
// Per-CTA globaltimer stamps: start, after the wait on the previous kernel,
// gate done, barrier passed, top-6 done.
#include <cuda_bf16.h>

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

namespace superinfer::moe_gemm::router_gate {

constexpr int kThreads = 256, kWarps = kThreads / 32, kChunks = 4;
constexpr int kHidden = 5120, kChunkK = kHidden / kChunks, kExperts = 384;
constexpr int kTopK = 6, kMaxTokens = 8, kStamps = 5;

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

__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// Spins ~ns on one CTA, then lets dependents launch: a stand-in for the
// kernel before the MoE layer (F collect).
__global__ void busy(unsigned long long ns, unsigned long long* end) {
  pdl_trigger();
  const unsigned long long t0 = gtimer();
  while (gtimer() - t0 < ns) {
  }
  if (threadIdx.x == 0) *end = gtimer();
}

__global__ void __launch_bounds__(kThreads)
    router(const __nv_bfloat16* __restrict__ x, int tokens,
           const __nv_bfloat16* __restrict__ w, const float* __restrict__ bias,
           float* __restrict__ part, unsigned* __restrict__ arrive,
           int* __restrict__ ids, int* __restrict__ distinct,
           unsigned long long* __restrict__ stamps, bool barrier) {
  extern __shared__ __nv_bfloat16 xs[];  // [tokens][kChunkK], rest padding
  __shared__ float logits[kMaxTokens][kExperts];
  __shared__ unsigned used[kExperts / 32];
  unsigned long long* st = stamps + blockIdx.x * kStamps;
  if (threadIdx.x == 0) st[0] = gtimer();
  pdl_wait();
  if (threadIdx.x == 0) st[1] = gtimer();
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int chunk = blockIdx.x % kChunks;
  const int warps = gridDim.x / kChunks * kWarps;
  const int wi = blockIdx.x / kChunks * kWarps + warp;
  for (int i = threadIdx.x; i < tokens * kChunkK / 8; i += kThreads) {
    const int t = i / (kChunkK / 8), k = i % (kChunkK / 8);
    reinterpret_cast<uint4*>(xs)[i] =
        __ldg(reinterpret_cast<const uint4*>(x + size_t(t) * kHidden +
                                             chunk * kChunkK) +
              k);
  }
  __syncthreads();
  if (!barrier && blockIdx.x == 3) {  // mutant: one late producer CTA
    const unsigned long long t0 = gtimer();
    while (gtimer() - t0 < 20000) {
    }
  }
  for (int e = wi; e < kExperts; e += warps) {
    float acc[kMaxTokens] = {};
    const uint4* wr = reinterpret_cast<const uint4*>(w + size_t(e) * kHidden +
                                                     chunk * kChunkK);
    for (int k = lane; k < kChunkK / 8; k += 32) {
      const uint4 v = __ldg(wr + k);
      const __nv_bfloat162* wv = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
      for (int t = 0; t < kMaxTokens; ++t) {
        if (t >= tokens) break;
        const __nv_bfloat162* xv =
            reinterpret_cast<const __nv_bfloat162*>(xs + t * kChunkK + k * 8);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 a = __bfloat1622float2(wv[j]),
                       b = __bfloat1622float2(xv[j]);
          acc[t] += a.x * b.x + a.y * b.y;
        }
      }
    }
#pragma unroll
    for (int t = 0; t < kMaxTokens; ++t) {
      if (t >= tokens) break;
      float v = acc[t];
#pragma unroll
      for (int o = 16; o; o /= 2) v += __shfl_xor_sync(~0u, v, o);
      if (lane == 0) part[(chunk * kMaxTokens + t) * kExperts + e] = v;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0 && barrier) {
    st[2] = gtimer();
    __threadfence();
    const unsigned old = atomicAdd(arrive, 1u);
    const unsigned target = (old / gridDim.x + 1) * gridDim.x;
    unsigned seen;
    do {
      asm volatile("ld.acquire.gpu.u32 %0, [%1];"
                   : "=r"(seen)
                   : "l"(arrive)
                   : "memory");
      if (int(seen - target) < 0) __nanosleep(32);
    } while (int(seen - target) < 0);
    st[3] = gtimer();
  }
  __syncthreads();
  for (int i = threadIdx.x; i < tokens * kExperts; i += kThreads) {
    const int t = i / kExperts, e = i % kExperts;
    float l = 0.f;
#pragma unroll
    for (int c = 0; c < kChunks; ++c)
      l += __ldcg(part + (c * kMaxTokens + t) * kExperts + e);
    logits[t][e] = l;
  }
  if (threadIdx.x < kExperts / 32) used[threadIdx.x] = 0;
  __syncthreads();
  if (warp < tokens) {
    constexpr int kPer = kExperts / 32;
    float sel[kPer], score[kPer];
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
      const int e = j * 32 + lane;
      score[j] = sqrtf(log1pf(expf(logits[warp][e])));
      sel[j] = score[j] + bias[e];
    }
    float sum = 0.f;
    int mine[kTopK];
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
      float best = -INFINITY;
      int arg = 0;
#pragma unroll
      for (int j = 0; j < kPer; ++j)
        if (sel[j] > best) best = sel[j], arg = j * 32 + lane;
#pragma unroll
      for (int o = 16; o; o /= 2) {
        const float b = __shfl_xor_sync(~0u, best, o);
        const int a = __shfl_xor_sync(~0u, arg, o);
        if (b > best || (b == best && a < arg)) best = b, arg = a;
      }
      mine[k] = arg;
      if (lane == arg % 32) {
        sum += score[arg / 32];
        sel[arg / 32] = -INFINITY;
      }
    }
    if (lane == 0)
      for (int k = 0; k < kTopK; ++k)
        atomicOr(&used[mine[k] / 32], 1u << (mine[k] % 32));
    if (blockIdx.x == 0 && lane == 0)
      for (int k = 0; k < kTopK; ++k) ids[warp * kTopK + k] = mine[k];
    (void)sum;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    int d = 0;
    for (int i = 0; i < kExperts / 32; ++i) d += __popc(used[i]);
    distinct[blockIdx.x] = d;
    st[4] = gtimer();
  }
}

// mode bit 0: cooperative attribute; bit 1: PDL after `busy` (busy_ns);
// bit 2: skip the grid barrier (mutant).
void run(torch::Tensor x, torch::Tensor w, torch::Tensor bias,
         torch::Tensor part, torch::Tensor arrive, torch::Tensor ids,
         torch::Tensor distinct, torch::Tensor stamps, torch::Tensor busy_end,
         int64_t grid, int64_t smem, int64_t mode, int64_t busy_ns) {
  const int tokens = x.size(0);
  TORCH_CHECK(tokens >= 1 && tokens <= kMaxTokens && x.size(1) == kHidden);
  TORCH_CHECK(w.size(0) == kExperts && w.size(1) == kHidden);
  TORCH_CHECK(grid % kChunks == 0 && smem >= tokens * kChunkK * 2);
  const c10::cuda::CUDAGuard guard(x.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  if (mode & 2) {
    busy<<<1, 32, 0, stream>>>(
        busy_ns, reinterpret_cast<unsigned long long*>(busy_end.data_ptr()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  C10_CUDA_CHECK(cudaFuncSetAttribute(
      router, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)));
  cudaLaunchAttribute attrs[2];
  int n = 0;
  if (mode & 1) {
    attrs[n].id = cudaLaunchAttributeCooperative;
    attrs[n++].val.cooperative = 1;
  }
  if (mode & 2) {
    attrs[n].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[n++].val.programmaticStreamSerializationAllowed = 1;
  }
  cudaLaunchConfig_t c = {};
  c.gridDim = dim3(grid);
  c.blockDim = dim3(kThreads);
  c.dynamicSmemBytes = smem;
  c.stream = stream;
  c.attrs = attrs;
  c.numAttrs = n;
  C10_CUDA_CHECK(cudaLaunchKernelEx(
      &c, router, reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), tokens,
      reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()),
      bias.data_ptr<float>(), part.data_ptr<float>(),
      reinterpret_cast<unsigned*>(arrive.data_ptr()), ids.data_ptr<int>(),
      distinct.data_ptr<int>(),
      reinterpret_cast<unsigned long long*>(stamps.data_ptr()), !(mode & 4)));
}

int64_t occupancy(int64_t smem) {
  C10_CUDA_CHECK(cudaFuncSetAttribute(
      router, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)));
  int n = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, router,
                                                               kThreads, smem));
  return n;
}

}  // namespace superinfer::moe_gemm::router_gate

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("run", &superinfer::moe_gemm::router_gate::run);
  m.def("occupancy", &superinfer::moe_gemm::router_gate::occupancy);
}
