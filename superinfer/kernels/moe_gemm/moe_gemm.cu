// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// V4.1 routed experts for decode (<= 8 tokens): W13 + clamped SwiGLU, then
// W2 + routing-weighted sum, over the step's expert union. Two launches, no
// align/sort: every expert in the union runs on all tokens (M <= 8 is one
// n=8 MMA column either way) and the weighted sum picks the routed pairs.
// Weights are read in place from Humming's packed tensors (mxfp4_tile.cuh).
//
// w13_act: CTA = (expert, 64 gate + 64 up rows, 1280-wide K chunk), 8 warps
//   = (gate or up, K quarter) x one 64-row tile. The CTA sums its quarters
//   into fp32 partials; the last CTA of a row block sums the chunks in fixed
//   order, rounds gate/up to bf16, applies the clamped SiLU and writes h.
// w2_sum: CTA = (expert, 256 output rows), 8 warps = (64-row block, K half).
//   Writes y (bf16); the last CTA of a row block forms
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

#include <type_traits>

#include "mxfp4_tile.cuh"

namespace superinfer::moe_gemm {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
// Build knobs (moe_gemm.py passes them from SI_MOE_* env vars).
#ifndef SI_CHUNK13
  #define SI_CHUNK13 1280
#endif
#ifndef SI_W13_MINB
  #define SI_W13_MINB 2
#endif
#ifndef SI_W2_MINB
  #define SI_W2_MINB 2
#endif
constexpr int kChunk13 = SI_CHUNK13;
constexpr int kSteps13 = kChunk13 / kStepK;
constexpr int kSlabs13 = kChunk13 / 4 / kSlabK;
constexpr int kGroups13 = kSlabs13 / 2;
static_assert(kChunk13 % 128 == 0, "a warp's K quarter is whole 32-groups");
constexpr int kRows13 = 2 * kFragRows;  // 64 gate + 64 up rows
constexpr int kRows2 = 4 * kFragRows;
constexpr int kSlabs2 = 18;  // half of intermediate 576
constexpr int kMaxSlots = 64;
constexpr int kMaxExperts = 1024;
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

template <typename Id>
__global__ void __launch_bounds__(kThreads, SI_W13_MINB)
    w13_act_kernel(const __nv_bfloat16* __restrict__ x,
                   const Id* __restrict__ topk_ids, int slots, int tokens,
                   int hidden, int num_experts, const uint4* __restrict__ w13,
                   const uint2* __restrict__ s13, int n_pad, int row_blocks,
                   int chunks, float* __restrict__ part,
                   __nv_bfloat16* __restrict__ h, int* __restrict__ counters,
                   int inter, float limit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;");
#endif
  __shared__ Union u;
  // xs is dead once the MMAs are done; red reuses it.
  __shared__ union {
    uint4 xs[kSteps13 * 2 * 32];
    float red[4][kMaxTokens][kRows13 + 4];
  } sm;
  __shared__ float4 sc[kWarps][kGroups13][8][2];
  __shared__ float inv[kMaxTokens];

  const int chunk = blockIdx.x % chunks;
  const int rb = (blockIdx.x / chunks) % row_blocks;
  const int d = blockIdx.x / (chunks * row_blocks);
  if (d >= build_union(u, topk_ids, slots, num_experts)) return;
  const int e = union_expert(u, d);

  // Warp = (gate or up block, K quarter of the chunk).
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int half = warp & 1, quarter = warp >> 1;
  const int n_blocks = n_pad / kFragRows, k_slabs = hidden / kSlabK;
  const int slab0 = chunk * (kChunk13 / kSlabK) + quarter * kSlabs13;
  const uint4* wp =
      w13 +
      ((size_t(e) * k_slabs + slab0) * n_blocks + rb + half * row_blocks) * 32 +
      lane;
  uint4 wq[kSlabs13];
#pragma unroll
  for (int j = 0; j < kSlabs13; ++j)
    wq[j] = ldg_stream(wp + size_t(j) * n_blocks * 32);

  const int groups = hidden / 32;
  for (int i = threadIdx.x; i < kWarps * kGroups13 * 8; i += kThreads) {
    const int w = i / (kGroups13 * 8), j = i / 8 % kGroups13, g = i % 8;
    const int grp = chunk * (kChunk13 / 32) + (w >> 1) * kGroups13 + j;
    const int nb = rb + (w & 1) * row_blocks;
    e8m0x8_to_float(
        __ldg(s13 + ((size_t(e) * groups + grp) * n_pad + nb * kFragRows) / 8 +
              g),
        sc[w][j][g]);
  }
  const __nv_bfloat16* xrow =
      x + size_t(warp) * hidden + size_t(chunk) * kChunk13;
  const float inv_w =
      stage_token(sm.xs, kSteps13, warp, warp < tokens,
                  [&](int k, float* v) { load_bf16x8(xrow + k, v); });
  if (lane == 0) inv[warp] = inv_w;
  __syncthreads();

  const int g = lane / 4, c = lane % 4;
  float acc[4][4] = {};
#pragma unroll
  for (int j = 0; j < kGroups13; ++j) {
    const int s = quarter * kSlabs13 + 2 * j;
    tile_group(acc, wq[2 * j], wq[2 * j + 1], x_slab(sm.xs, s, lane),
               x_slab(sm.xs, s + 1, lane), sc[warp][j][g]);
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int row = half * kFragRows + i * 16 + g;
    sm.red[quarter][2 * c][row] = acc[i][0];
    sm.red[quarter][2 * c + 1][row] = acc[i][1];
    sm.red[quarter][2 * c][row + 8] = acc[i][2];
    sm.red[quarter][2 * c + 1][row + 8] = acc[i][3];
  }
  __syncthreads();
  const size_t group = size_t(d) * row_blocks + rb;
  float* pp = part + (group * chunks + chunk) * kMaxTokens * kRows13;
  for (int i = threadIdx.x; i < tokens * kRows13; i += kThreads) {
    const int t = i / kRows13, r = i % kRows13;
    const float sum =
        sm.red[0][t][r] + sm.red[1][t][r] + sm.red[2][t][r] + sm.red[3][t][r];
    pp[t * kRows13 + r] = sum * (16384.f * inv[t]);
  }

  if (!arrive_last(counters + group, chunks)) return;
  const float* pb = part + group * chunks * kMaxTokens * kRows13;
  constexpr int rows = kRows13 / 2;
  for (int i = threadIdx.x; i < tokens * rows; i += kThreads) {
    const int t = i / rows, r = i % rows;
    float gate = 0.f, up = 0.f;
    for (int s = 0; s < chunks; ++s) {
      const float* p = pb + (s * kMaxTokens + t) * kRows13;
      gate += __ldcg(p + r);
      up += __ldcg(p + rows + r);
    }
    gate = fminf(bf16_round(gate), limit);
    up = fmaxf(-limit, fminf(bf16_round(up), limit));
    const float act = gate / (1.f + expf(-gate)) * up;
    h[(size_t(d) * kMaxTokens + t) * inter + rb * rows + r] =
        __float2bfloat16_rn(act);
  }
}

// kSlabs = 16-wide K slabs per warp: each warp takes half of K.
template <int kSlabs, typename Id>
__global__ void __launch_bounds__(kThreads, SI_W2_MINB)
    w2_sum_kernel(const float* __restrict__ topk_weights,
                  const Id* __restrict__ topk_ids, int top_k, int tokens,
                  int num_experts, const uint4* __restrict__ w2,
                  const uint2* __restrict__ s2, int k_pad, int row_blocks,
                  const __nv_bfloat16* __restrict__ h,
                  __nv_bfloat16* __restrict__ y, int* __restrict__ counters,
                  __nv_bfloat16* __restrict__ out, int hidden) {
  constexpr int inter = 2 * kSlabs * kSlabK;
  constexpr int kGroups = kSlabs / 2;
  __shared__ Union u;
  __shared__ uint4 xs[inter / kStepK * 2 * 32];
  __shared__ float4 sc[kWarps][kGroups][8][2];
  __shared__ float red[2][kMaxTokens][kRows2 + 4];
  __shared__ float inv[kMaxTokens];

  const int rb = blockIdx.x % row_blocks;
  const int d = blockIdx.x / row_blocks;
  const int num_union = build_union(u, topk_ids, tokens * top_k, num_experts);
  if (d >= num_union) return;
  const int e = union_expert(u, d);

  // Warp = (64-row block of the CTA's four, K half).
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int quarter = warp & 3, half = warp >> 2;
  const int n_blocks = hidden / kFragRows, k_slabs = k_pad / kSlabK;
  const uint4* wp =
      w2 +
      ((size_t(e) * k_slabs + half * kSlabs) * n_blocks + rb * 4 + quarter) *
          32 +
      lane;
  uint4 wq[kSlabs];
#pragma unroll
  for (int j = 0; j < kSlabs; ++j)
    wq[j] = ldg_stream(wp + size_t(j) * n_blocks * 32);

  const int groups = k_pad / 32;
  for (int i = threadIdx.x; i < kWarps * kGroups * 8; i += kThreads) {
    const int w = i / (kGroups * 8), j = i / 8 % kGroups, g = i % 8;
    const int grp = (w >> 2) * kGroups + j;
    e8m0x8_to_float(__ldg(s2 +
                          ((size_t(e) * groups + grp) * hidden +
                           (rb * 4 + (w & 3)) * kFragRows) /
                              8 +
                          g),
                    sc[w][j][g]);
  }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  const __nv_bfloat16* hrow = h + (size_t(d) * kMaxTokens + warp) * inter;
  const float inv_w =
      stage_token(xs, inter / kStepK, warp, warp < tokens,
                  [&](int k, float* v) { load_bf16x8(hrow + k, v); });
  if (lane == 0) inv[warp] = inv_w;
  __syncthreads();

  const int g = lane / 4, c = lane % 4;
  float acc[4][4] = {};
#pragma unroll
  for (int j = 0; j < kGroups; ++j) {
    const int s = half * kSlabs + 2 * j;
    tile_group(acc, wq[2 * j], wq[2 * j + 1], x_slab(xs, s, lane),
               x_slab(xs, s + 1, lane), sc[warp][j][g]);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int row = quarter * kFragRows + i * 16 + g;
    red[half][2 * c][row] = acc[i][0];
    red[half][2 * c + 1][row] = acc[i][1];
    red[half][2 * c][row + 8] = acc[i][2];
    red[half][2 * c + 1][row + 8] = acc[i][3];
  }
  __syncthreads();
  __nv_bfloat16* yd = y + size_t(d) * kMaxTokens * hidden + size_t(rb) * kRows2;
  for (int i = threadIdx.x; i < tokens * kRows2; i += kThreads) {
    const int t = i / kRows2, r = i % kRows2;
    yd[size_t(t) * hidden + r] =
        __float2bfloat16_rn((red[0][t][r] + red[1][t][r]) * (16384.f * inv[t]));
  }

  if (!arrive_last(counters + rb, num_union)) return;
  const unsigned short* ys = reinterpret_cast<const unsigned short*>(y);
  for (int i = threadIdx.x; i < tokens * kRows2; i += kThreads) {
    const int t = i / kRows2, r = rb * kRows2 + i % kRows2;
    float sum = 0.f;
    for (int k = 0; k < top_k; ++k) {
      const int dk = union_rank(u, int(topk_ids[t * top_k + k]));
      const unsigned short bits =
          __ldcg(ys + (size_t(dk) * kMaxTokens + t) * hidden + r);
      sum += topk_weights[t * top_k + k] *
             __bfloat162float(__ushort_as_bfloat16(bits));
    }
    out[size_t(t) * hidden + r] = __float2bfloat16_rn(sum);
  }
}

// w13/w2 and s13/s2 are Humming's tensors as vLLM's
// convert_to_humming_moe_kernel_format leaves them (int32 / e8m0, padded).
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
  TORCH_CHECK(topk_ids.scalar_type() == at::kInt ||
              topk_ids.scalar_type() == at::kLong);
  TORCH_CHECK(x.is_contiguous() && out.is_contiguous() &&
              topk_ids.is_contiguous() && topk_weights.is_contiguous());
  TORCH_CHECK(tokens >= 1 && tokens <= kMaxTokens, "tokens must be 1..8");
  TORCH_CHECK(tokens * top_k <= kMaxSlots, "tokens x top_k must be <= 64");
  TORCH_CHECK(num_experts <= kMaxExperts);
  TORCH_CHECK(hidden % kChunk13 == 0 && hidden % kRows2 == 0);
  TORCH_CHECK(inter == 2 * kSlabs2 * kSlabK, "w2_sum is built for inter 576");
  TORCH_CHECK(w13.scalar_type() == at::kInt && w2.scalar_type() == at::kInt);
  TORCH_CHECK(s13.element_size() == 1 && s2.element_size() == 1);
  TORCH_CHECK(w13.is_contiguous() && s13.is_contiguous() &&
              w2.is_contiguous() && s2.is_contiguous());
  const int n_pad = s13.size(2), k_pad = s2.size(1) * 32;
  TORCH_CHECK(w13.size(0) >= num_experts && w2.size(0) >= num_experts);
  TORCH_CHECK(n_pad % kFragRows == 0 && n_pad >= 2 * inter);
  TORCH_CHECK(w13.size(1) * kSlabK == hidden && w13.size(2) == 2 * n_pad);
  TORCH_CHECK(s13.size(1) * 32 == hidden);
  TORCH_CHECK(k_pad >= inter && w2.size(1) * kSlabK == k_pad &&
              w2.size(2) == 2 * hidden && s2.size(2) == hidden);
  const int row_blocks13 = inter / kFragRows, chunks = hidden / kChunk13;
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

  auto launch = [&](auto* ids) {
    w13_act_kernel<<<max_union * row_blocks13 * chunks, kThreads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), ids,
        tokens * top_k, tokens, hidden, num_experts,
        reinterpret_cast<const uint4*>(w13.data_ptr()),
        reinterpret_cast<const uint2*>(s13.data_ptr()), n_pad, row_blocks13,
        chunks, part.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(h.data_ptr()), counters13, inter,
        float(limit));
    C10_CUDA_KERNEL_LAUNCH_CHECK();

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
        &config,
        w2_sum_kernel<kSlabs2,
                      std::remove_cv_t<std::remove_pointer_t<decltype(ids)>>>,
        topk_weights.data_ptr<float>(), ids, top_k, tokens, int(num_experts),
        reinterpret_cast<const uint4*>(w2.data_ptr()),
        reinterpret_cast<const uint2*>(s2.data_ptr()), k_pad, row_blocks2,
        reinterpret_cast<const __nv_bfloat16*>(h.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), counters2,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), hidden));
  };
  if (topk_ids.scalar_type() == at::kInt)
    launch(static_cast<const int*>(topk_ids.data_ptr<int>()));
  else
    launch(static_cast<const int64_t*>(topk_ids.data_ptr<int64_t>()));
}

}  // namespace superinfer::moe_gemm

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &superinfer::moe_gemm::forward);
}
