// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// The step's expert union (distinct routed experts, ascending id) and small
// bf16 helpers shared by the routed-expert kernels.
#pragma once

#include <cuda_bf16.h>

#include <cstdint>

namespace superinfer::moe_gemm {

struct Union {
  uint32_t bits[32];
  int prefix[33];
};

// Distinct experts of the step, ascending id. Returns their count.
template <typename Id>
__device__ int build_union(Union& u, const Id* topk_ids, int slots,
                           int num_experts) {
  if (threadIdx.x < 32) u.bits[threadIdx.x] = 0;
  __syncthreads();
  for (int i = threadIdx.x; i < slots; i += blockDim.x) {
    const int e = int(topk_ids[i]);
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

__device__ inline int union_expert(const Union& u, int d) {
  int w = 0;
  while (w < 31 && u.prefix[w + 1] <= d) ++w;
  uint32_t m = u.bits[w];
  for (int n = d - u.prefix[w]; n; --n) m &= m - 1;
  return w * 32 + __ffs(m) - 1;
}

__device__ inline int union_rank(const Union& u, int e) {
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

__device__ __forceinline__ float bf16_round(float v) {
  return __bfloat162float(__float2bfloat16_rn(v));
}

}  // namespace superinfer::moe_gemm
