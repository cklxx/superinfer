// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Streaming variant of moe_gemm.cu: same numerics, reads Humming's packed
// tensors in place (mxfp4_tile.cuh), but every warp streams a balanced,
// contiguous range of the step's work through its own cp.async ring in shared
// memory, so loads stay in flight while it computes and HBM never waits on a
// CTA's load -> compute -> reduce -> exit cycle. A warp walks its range with
// pointer steps (one expert lookup per unit) to keep the per-group
// instruction count near the decode's. Reductions run in their own short
// kernels with a warp per output, chained by programmatic dependent launch
// on sm_90:
//
// w13_ring: CTAs are pinned to one of four 1280-wide K chunks (whose x they
//   stage once). Within a chunk the work is units (expert, 64-row n-block;
//   gate blocks 0..8, up blocks 9..17) x 40 groups of 32 K, cut evenly over
//   the chunk's warps. A warp writes one fp32 partial per unit it touches.
// w13_act: per (expert, gate/up block pair, token) sums the pieces in fixed
//   order, applies the clamped SiLU and writes h as fp16 B fragments scaled
//   by a fixed power of two (|h| < limit^2).
// w2_ring: units (expert, 64 output rows) x 18 groups, cut evenly over all
//   warps; one fp32 partial per unit a warp touches. Its first weights load
//   while w13_act runs.
// w2_sum: per (64 output rows, token) out = bf16(sum_k w[t,k] *
//   bf16(y[expert(t,k)][t])) in top-k order.
// All sums are fixed-order, so outputs are bitwise reproducible.
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <algorithm>
#include <type_traits>
#include <vector>

#include "expert_union.cuh"
#include "mxfp4_tile.cuh"

#ifndef SI_MINB
  #define SI_MINB 2
#endif
#ifndef SI_STAGES  // per-warp cp.async ring depth (K groups) in W13 / W2
  #define SI_STAGES 8
#endif
#ifndef SI_STAGES2
  #define SI_STAGES2 7
#endif

namespace superinfer::moe_gemm::stream {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kStages13 = SI_STAGES;
constexpr int kStages2 = SI_STAGES2;
constexpr int kChunks = 4;
constexpr int kChunkK = 1280;
constexpr int kChunkGroups = kChunkK / 32;
constexpr int kChunkSteps = kChunkK / kStepK;
constexpr int kInter = 576;
constexpr int kInterGroups = kInter / 32;
constexpr int kNb13 = 2 * kInter / kFragRows;  // 9 gate + 9 up blocks
constexpr int kPairs = kNb13 / 2;
constexpr int kPartial = kMaxTokens * kFragRows;
constexpr int kPieces = 4;  // pieces of a unit the sums load at once
constexpr int kMaxTopK = 8;
constexpr int kMaxSlots = 64;
constexpr int kMaxExperts = 1024;

// SI_MOE_DIAG=SI_STAMPS: per streaming warp [0] globaltimer start,
// [1] globaltimer streaming start, [2] globaltimer end, [3] smid, [4] items.
constexpr int kStampWarps = 8192;
#ifdef SI_STAMPS
__device__ unsigned long long g_stamps[2][kStampWarps][5];
  #define STAMP(...) __VA_ARGS__
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ void stamp_warp(int k, int w, unsigned long long t0,
                                           unsigned long long t1, int items) {
  if ((threadIdx.x & 31) || w >= kStampWarps) return;
  unsigned smid;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
  unsigned long long* s = g_stamps[k][w];
  s[0] = t0;
  s[1] = t1;
  s[2] = gtimer();
  s[3] = smid;
  s[4] = items;
}
#else
  #define STAMP(...)
#endif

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

// Even split of [0, total) over `warps`: warp w owns [start(w), start(w+1)).
// The host checks total * warps < 2^32. Callers keep warps <= total: the sums
// read every range between a unit's first and last owner, so none may be
// empty.
__device__ __forceinline__ int range_start(int w, int total, int warps) {
  return int(uint32_t(w) * uint32_t(total) / uint32_t(warps));
}
__device__ __forceinline__ int range_owner(int i, int total, int warps) {
  return int((uint32_t(i + 1) * uint32_t(warps) - 1) / uint32_t(total));
}

// One K group of a warp's ring: what lane l copied, read back by lane l only,
// so cp.async.wait_group alone orders it.
struct Slot13 {
  uint4 w[2][32];
  uint2 s[32];
};
struct Slot2 {
  uint4 w[2][32];
  uint2 s[32];
  uint4 x[32];
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
// Copies the first n bytes (16 / 8 or 0) and zero-fills the rest, so a
// prefetch past the end of a range needs no branch.
__device__ __forceinline__ void cp16(void* dst, const void* src, int n) {
  asm volatile(
      "cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(smem_u32(dst)),
      "l"(src), "r"(n)
      : "memory");
}
__device__ __forceinline__ void cp8(void* dst, const void* src, int n) {
  asm volatile(
      "cp.async.ca.shared.global [%0], [%1], 8, %2;" ::"r"(smem_u32(dst)),
      "l"(src), "r"(n)
      : "memory");
}
__device__ __forceinline__ void cp_commit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}
template <int kN>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(kN) : "memory");
}

// Lane (g, c) holds rows 16i+g (+8) x tokens 2c, 2c+1 of a 64-row unit.
__device__ __forceinline__ void store_partial(float* p,
                                              const float (&acc)[4][4],
                                              float f0, float f1) {
  const int lane = threadIdx.x & 31, g = lane / 4, c = lane % 4;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int row = i * 16 + g;
    p[(2 * c) * kFragRows + row] = acc[i][0] * f0;
    p[(2 * c + 1) * kFragRows + row] = acc[i][1] * f1;
    p[(2 * c) * kFragRows + row + 8] = acc[i][2] * f0;
    p[(2 * c + 1) * kFragRows + row + 8] = acc[i][3] * f1;
  }
}

// The partials of unit u (units of `len` items cut over `warps`) at float2
// `off`, summed in warp order. issue() puts the first kPieces loads in
// flight so a caller can overlap several sums; finish() adds the rest.
struct PieceSum {
  float2 v[kPieces];
  int first, last;
};
struct Partials {
  const float* part;
  int len, total, warps, slots;
  __device__ const float2* at(int u, int w, int off) const {
    const int k = u - range_start(w, total, warps) / len;
    return reinterpret_cast<const float2*>(part +
                                           (size_t(w) * slots + k) * kPartial) +
           off;
  }
  __device__ void issue(PieceSum& s, int u, int off) const {
    s.first = range_owner(u * len, total, warps);
    s.last = range_owner(u * len + len - 1, total, warps);
#pragma unroll
    for (int i = 0; i < kPieces; ++i)
      s.v[i] = s.first + i <= s.last ? __ldcg(at(u, s.first + i, off))
                                     : make_float2(0.f, 0.f);
  }
  __device__ float2 finish(const PieceSum& s, int u, int off) const {
    float2 sum = {0.f, 0.f};
#pragma unroll
    for (int i = 0; i < kPieces; ++i) {
      sum.x += s.v[i].x;
      sum.y += s.v[i].y;
    }
    for (int w = s.first + kPieces; w <= s.last; ++w) {
      const float2 v = __ldcg(at(u, w, off));
      sum.x += v.x;
      sum.y += v.y;
    }
    return sum;
  }
};

template <typename Id, int kS>
__global__ void __launch_bounds__(kThreads, SI_MINB)
    w13_ring(const __nv_bfloat16* __restrict__ x,
             const Id* __restrict__ topk_ids, int slots, int tokens, int hidden,
             int num_experts, const uint4* __restrict__ w13,
             const uint2* __restrict__ s13, int n_pad, float* __restrict__ part,
             int unit_slots) {
  static_assert(kS >= 2, "ring needs two stages");
  STAMP(const unsigned long long t_start = gtimer();)
  pdl_trigger();
  __shared__ Union u;
  __shared__ int experts[kMaxSlots];
  __shared__ uint4 xs[kChunkSteps * 2 * 32];
  __shared__ float inv[kMaxTokens];
  extern __shared__ uint4 dyn_smem[];

  const int chunk = blockIdx.x % kChunks;
  const int warps = gridDim.x / kChunks * kWarps;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int wi = blockIdx.x / kChunks * kWarps + warp;
  const int num_union = build_union(u, topk_ids, slots, num_experts);
  for (int d = threadIdx.x; d < num_union; d += kThreads)
    experts[d] = union_expert(u, d);
  __syncthreads();
  const int total = num_union * kNb13 * kChunkGroups;
  const int ranges = min(warps, total), r = min(wi, ranges);
  const int begin = range_start(r, total, ranges);
  const int end = range_start(min(r + 1, ranges), total, ranges);

  const int n_blocks = n_pad / kFragRows, k_slabs = hidden / kSlabK;
  const int groups = hidden / 32;
  const int g = lane / 4;
  Slot13* ring = reinterpret_cast<Slot13*>(dyn_smem) + warp * kS;
  // Issue cursor: item ii = (unit (slot id, block inb), group ig), walked
  // with pointer steps; the expert lookup happens once per unit.
  int ii = begin, ig = begin % kChunkGroups, id = begin / kChunkGroups;
  int inb = id % kNb13;
  id /= kNb13;
  const uint4* wp;
  const uint2* sp;
  auto seek = [&] {
    const int e = experts[min(id, num_union - 1)];
    wp = w13 +
         ((size_t(e) * k_slabs + chunk * (kChunkK / kSlabK) + 2 * ig) *
              n_blocks +
          inb) *
             32 +
         lane;
    sp = s13 +
         ((size_t(e) * groups + chunk * kChunkGroups + ig) * n_pad +
          inb * kFragRows) /
             8 +
         g;
  };
  seek();
  auto issue = [&](int slot) {
    const int n = ii < end ? 16 : 0;
    cp16(&ring[slot].w[0][lane], wp, n);
    cp16(&ring[slot].w[1][lane], wp + n_blocks * 32, n);
    cp8(&ring[slot].s[lane], sp, n / 2);
    cp_commit();
    ++ii;
    if (++ig == kChunkGroups) {
      ig = 0;
      if (++inb == kNb13) inb = 0, ++id;
      seek();
    } else {
      wp += 2 * n_blocks * 32;
      sp += n_pad / 8;
    }
  };

#pragma unroll
  for (int j = 0; j < kS - 1; ++j) issue(j);
  const __nv_bfloat16* xrow =
      x + size_t(warp) * hidden + size_t(chunk) * kChunkK;
  const float inv_w =
      stage_token(xs, kChunkSteps, warp, warp < tokens,
                  [&](int k, float* v) { load_bf16x8(xrow + k, v); });
  if (lane == 0) inv[warp] = inv_w;
  __syncthreads();
  if (begin >= end) return;
  STAMP(const unsigned long long t_stream = gtimer();)

  const int c = lane % 4;
  const float f0 = 16384.f * inv[2 * c], f1 = 16384.f * inv[2 * c + 1];
  float* piece = part + size_t(chunk * warps + wi) * unit_slots * kPartial;
  float acc[4][4] = {};
  int slot = 0, next = kS - 1, grp = begin % kChunkGroups;
  for (int i = begin; i < end; ++i) {
    cp_wait<kS - 2>();
    issue(next);
    next = next == kS - 1 ? 0 : next + 1;
    const Slot13& st = ring[slot];
    slot = slot == kS - 1 ? 0 : slot + 1;
    float4 sc[2];
    e8m0x8_to_float(st.s[lane], sc);
    const uint4 w0 = st.w[0][lane], w1 = st.w[1][lane];
#ifdef SI_NOCOMPUTE
    acc[0][0] +=
        __uint_as_float(
            (w0.x ^ w0.y ^ w0.z ^ w0.w ^ w1.x ^ w1.y ^ w1.z ^ w1.w) & 1) *
        sc[0].x;
#else
    tile_group(acc, w0, w1, x_slab(xs, 2 * grp, lane),
               x_slab(xs, 2 * grp + 1, lane), sc);
#endif
    if (++grp == kChunkGroups || i == end - 1) {
      store_partial(piece, acc, f0, f1);
      piece += kPartial;
      grp = 0;
#pragma unroll
      for (int a = 0; a < 4; ++a)
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[a][q] = 0.f;
    }
  }
  STAMP(stamp_warp(0, chunk * warps + wi, t_start, t_stream, end - begin);)
}

// One warp per (expert slot, gate/up block pair, token); lane = rows
// 2*lane, 2*lane+1 of the pair, written as one fp16x2 of a B fragment (see
// x_slab) scaled by hscale.
template <typename Id>
__global__ void __launch_bounds__(kThreads)
    w13_act(const Id* __restrict__ topk_ids, int slots, int tokens,
            int num_experts, const float* __restrict__ part, int warps13,
            int unit_slots, float limit, float hscale,
            __half2* __restrict__ hfrag) {
  pdl_trigger();
  __shared__ Union u;
  const int num_union = build_union(u, topk_ids, slots, num_experts);
  const int item = blockIdx.x * kWarps + threadIdx.x / 32;
  const int t = item % kMaxTokens, pair = item / kMaxTokens % kPairs;
  const int d = item / (kMaxTokens * kPairs);
  if (d >= num_union || t >= tokens) return;
  pdl_wait();
  const int lane = threadIdx.x % 32;
  const int total = num_union * kNb13 * kChunkGroups;
  const int gate = d * kNb13 + pair, up = gate + kPairs;
  const int off = t * kFragRows / 2 + lane;
  Partials chunk[kChunks];
  PieceSum gs[kChunks], us[kChunks];
#pragma unroll
  for (int ch = 0; ch < kChunks; ++ch) {
    chunk[ch] = {part + size_t(ch * warps13) * unit_slots * kPartial,
                 kChunkGroups, total, min(warps13, total), unit_slots};
    chunk[ch].issue(gs[ch], gate, off);
    chunk[ch].issue(us[ch], up, off);
  }
  float2 gsum = {0.f, 0.f}, usum = {0.f, 0.f};
#pragma unroll
  for (int ch = 0; ch < kChunks; ++ch) {
    const float2 a = chunk[ch].finish(gs[ch], gate, off);
    const float2 b = chunk[ch].finish(us[ch], up, off);
    gsum.x += a.x;
    gsum.y += a.y;
    usum.x += b.x;
    usum.y += b.y;
  }
  auto act = [&](float gv, float uv) {
    const float gt = fminf(bf16_round(gv), limit);
    const float ut = fmaxf(-limit, fminf(bf16_round(uv), limit));
    return bf16_round(gt / (1.f + expf(-gt)) * ut) * hscale;
  };
  const int k = pair * kFragRows + 2 * lane, kk = k % 32, k16 = kk % 16;
  hfrag[((size_t(d) * kInterGroups + k / 32) * 32 + t * 4 + (k16 % 8) / 2) * 4 +
        (kk / 16) * 2 + k16 / 8] =
      __floats2half2_rn(act(gsum.x, usum.x), act(gsum.y, usum.y));
}

// The first kS - 1 groups' weights are issued before the wait on w13_act;
// their h fragments follow as one more group, which the first step waits for
// whole.
template <typename Id, int kS>
__global__ void __launch_bounds__(kThreads, SI_MINB)
    w2_ring(const Id* __restrict__ topk_ids, int slots, int num_experts,
            const uint4* __restrict__ w2, const uint2* __restrict__ s2,
            int k_pad, const uint4* __restrict__ hfrag,
            float* __restrict__ part, int unit_slots, int hidden,
            float yscale) {
  static_assert(kS >= 2, "ring needs two stages");
  STAMP(const unsigned long long t_start = gtimer();)
  pdl_trigger();
  __shared__ Union u;
  __shared__ int experts[kMaxSlots];
  extern __shared__ uint4 dyn_smem[];
  const int warps = gridDim.x * kWarps;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int wi = blockIdx.x * kWarps + warp;
  const int num_union = build_union(u, topk_ids, slots, num_experts);
  for (int d = threadIdx.x; d < num_union; d += kThreads)
    experts[d] = union_expert(u, d);
  __syncthreads();
  const int n_blocks = hidden / kFragRows;
  const int total = num_union * n_blocks * kInterGroups;
  const int ranges = min(warps, total), r = min(wi, ranges);
  const int begin = range_start(r, total, ranges);
  const int end = range_start(min(r + 1, ranges), total, ranges);
  if (begin >= end) return;

  const int k_slabs = k_pad / kSlabK, groups = k_pad / 32;
  const int g = lane / 4;
  Slot2* ring = reinterpret_cast<Slot2*>(dyn_smem) + warp * kS;
  // Issue cursor as in w13_ring; h fragments step with the K group too.
  int ii = begin, ig = begin % kInterGroups, id = begin / kInterGroups;
  int inb = id % n_blocks;
  id /= n_blocks;
  const uint4 *wp, *xp;
  const uint2* sp;
  auto seek = [&] {
    const int d = min(id, num_union - 1), e = experts[d];
    wp = w2 + ((size_t(e) * k_slabs + 2 * ig) * n_blocks + inb) * 32 + lane;
    sp = s2 + ((size_t(e) * groups + ig) * hidden + inb * kFragRows) / 8 + g;
    xp = hfrag + (size_t(d) * kInterGroups + ig) * 32 + lane;
  };
  seek();
  auto advance = [&] {
    ++ii;
    if (++ig == kInterGroups) {
      ig = 0;
      if (++inb == n_blocks) inb = 0, ++id;
      seek();
    } else {
      wp += 2 * n_blocks * 32;
      sp += hidden / 8;
      xp += 32;
    }
  };

  // Prologue: weights of the first kS - 1 groups before the wait on
  // w13_act, then their h fragments as one more group.
#pragma unroll
  for (int j = 0; j < kS - 1; ++j) {
    const int n = ii < end ? 16 : 0;
    cp16(&ring[j].w[0][lane], wp, n);
    cp16(&ring[j].w[1][lane], wp + n_blocks * 32, n);
    cp8(&ring[j].s[lane], sp, n / 2);
    cp_commit();
    advance();
  }
  pdl_wait();
#pragma unroll
  for (int j = 0; j < kS - 1; ++j) {
    const int i = begin + j, unit = i / kInterGroups;
    cp16(&ring[j].x[lane],
         hfrag +
             (size_t(min(unit / n_blocks, num_union - 1)) * kInterGroups +
              i % kInterGroups) *
                 32 +
             lane,
         i < end ? 16 : 0);
  }
  cp_commit();
  STAMP(const unsigned long long t_stream = gtimer();)

  float* piece = part + size_t(wi) * unit_slots * kPartial;
  float acc[4][4] = {};
  int slot = 0, next = kS - 1, grp = begin % kInterGroups;
  for (int i = begin; i < end; ++i) {
    if (i == begin)
      cp_wait<0>();
    else
      cp_wait<kS - 2>();
    const int n = ii < end ? 16 : 0;
    cp16(&ring[next].w[0][lane], wp, n);
    cp16(&ring[next].w[1][lane], wp + n_blocks * 32, n);
    cp8(&ring[next].s[lane], sp, n / 2);
    cp16(&ring[next].x[lane], xp, n);
    cp_commit();
    advance();
    next = next == kS - 1 ? 0 : next + 1;
    const Slot2& st = ring[slot];
    slot = slot == kS - 1 ? 0 : slot + 1;
    float4 sc[2];
    e8m0x8_to_float(st.s[lane], sc);
    const uint4 w0 = st.w[0][lane], w1 = st.w[1][lane], xv = st.x[lane];
#ifdef SI_NOCOMPUTE
    acc[0][0] += __uint_as_float((w0.x ^ w0.y ^ w0.z ^ w0.w ^ w1.x ^ w1.y ^
                                  w1.z ^ w1.w ^ xv.x) &
                                 1) *
                 sc[0].x;
#else
    tile_group(acc, w0, w1, make_uint2(xv.x, xv.y), make_uint2(xv.z, xv.w), sc);
#endif
    if (++grp == kInterGroups || i == end - 1) {
      store_partial(piece, acc, yscale, yscale);
      piece += kPartial;
      grp = 0;
#pragma unroll
      for (int a = 0; a < 4; ++a)
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[a][q] = 0.f;
    }
  }
  STAMP(stamp_warp(1, wi, t_start, t_stream, end - begin);)
}

// One warp per (64 output rows, token); lane = rows 2*lane, 2*lane+1.
template <typename Id>
__global__ void __launch_bounds__(kThreads)
    w2_sum(const float* __restrict__ topk_weights,
           const Id* __restrict__ topk_ids, int top_k, int tokens,
           int num_experts, const float* __restrict__ part, int warps2,
           int unit_slots, __nv_bfloat16* __restrict__ out, int hidden) {
  __shared__ Union u;
  const int num_union = build_union(u, topk_ids, tokens * top_k, num_experts);
  const int n_blocks = hidden / kFragRows;
  const int item = blockIdx.x * kWarps + threadIdx.x / 32;
  const int t = item % kMaxTokens, nb = item / kMaxTokens;
  if (nb >= n_blocks || t >= tokens) return;
  pdl_wait();
  const int lane = threadIdx.x % 32;
  const int total = num_union * n_blocks * kInterGroups;
  const Partials ys = {part, kInterGroups, total, min(warps2, total),
                       unit_slots};
  const int off = t * kFragRows / 2 + lane;
  int unit[kMaxTopK];
  PieceSum y[kMaxTopK];
#pragma unroll
  for (int k = 0; k < kMaxTopK; ++k) {
    if (k < top_k) {
      unit[k] = union_rank(u, int(topk_ids[t * top_k + k])) * n_blocks + nb;
      ys.issue(y[k], unit[k], off);
    }
  }
  float2 sum = {0.f, 0.f};
#pragma unroll
  for (int k = 0; k < kMaxTopK; ++k) {
    if (k < top_k) {
      const float2 v = ys.finish(y[k], unit[k], off);
      const float w = topk_weights[t * top_k + k];
      sum.x += w * bf16_round(v.x);
      sum.y += w * bf16_round(v.y);
    }
  }
  reinterpret_cast<__nv_bfloat162*>(out + size_t(t) * hidden +
                                    nb * kFragRows)[lane] =
      __floats2bfloat162_rn(sum.x, sum.y);
}

#ifdef SI_MERGED
// SI_MOE_DIAG=SI_MERGED (gate G3 of the fused-layer spec, wrong outputs):
// one launch streams each warp's w13_ring range and then its w2_ring range
// with no act and no grid drain between them. h is whatever hfrag holds.
template <typename Id, int kS, int kS2>
__global__ void __launch_bounds__(kThreads, SI_MINB)
    merged_ring(const __nv_bfloat16* __restrict__ x,
                const Id* __restrict__ topk_ids, int slots, int tokens,
                int hidden, int num_experts, const uint4* __restrict__ w13,
                const uint2* __restrict__ s13, int n_pad,
                float* __restrict__ part13, int unit_slots13,
                const uint4* __restrict__ w2, const uint2* __restrict__ s2,
                int k_pad, const uint4* __restrict__ hfrag,
                float* __restrict__ part2, int unit_slots2, float yscale) {
  STAMP(const unsigned long long t_start = gtimer();)
  pdl_trigger();
  __shared__ Union u;
  __shared__ int experts[kMaxSlots];
  __shared__ uint4 xs[kChunkSteps * 2 * 32];
  __shared__ float inv[kMaxTokens];
  extern __shared__ uint4 dyn_smem[];
  constexpr int kWarpBytes = int(sizeof(Slot13)) * kS > int(sizeof(Slot2)) * kS2
                                 ? int(sizeof(Slot13)) * kS
                                 : int(sizeof(Slot2)) * kS2;
  char* warp_smem =
      reinterpret_cast<char*>(dyn_smem) + (threadIdx.x / 32) * kWarpBytes;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int g = lane / 4;
  const int num_union = build_union(u, topk_ids, slots, num_experts);
  for (int d = threadIdx.x; d < num_union; d += kThreads)
    experts[d] = union_expert(u, d);
  __syncthreads();
  STAMP(unsigned long long t_w2 = 0;) {
    const int chunk = blockIdx.x % kChunks;
    const int warps = gridDim.x / kChunks * kWarps;
    const int wi = blockIdx.x / kChunks * kWarps + warp;
    const int total = num_union * kNb13 * kChunkGroups;
    const int ranges = min(warps, total), r = min(wi, ranges);
    const int begin = range_start(r, total, ranges);
    const int end = range_start(min(r + 1, ranges), total, ranges);
    const int n_blocks = n_pad / kFragRows, k_slabs = hidden / kSlabK;
    const int groups = hidden / 32;
    Slot13* ring = reinterpret_cast<Slot13*>(warp_smem);
    int ii = begin, ig = begin % kChunkGroups, id = begin / kChunkGroups;
    int inb = id % kNb13;
    id /= kNb13;
    const uint4* wp;
    const uint2* sp;
    auto seek = [&] {
      const int e = experts[min(id, num_union - 1)];
      wp = w13 +
           ((size_t(e) * k_slabs + chunk * (kChunkK / kSlabK) + 2 * ig) *
                n_blocks +
            inb) *
               32 +
           lane;
      sp = s13 +
           ((size_t(e) * groups + chunk * kChunkGroups + ig) * n_pad +
            inb * kFragRows) /
               8 +
           g;
    };
    seek();
    auto issue = [&](int slot) {
      const int n = ii < end ? 16 : 0;
      cp16(&ring[slot].w[0][lane], wp, n);
      cp16(&ring[slot].w[1][lane], wp + n_blocks * 32, n);
      cp8(&ring[slot].s[lane], sp, n / 2);
      cp_commit();
      ++ii;
      if (++ig == kChunkGroups) {
        ig = 0;
        if (++inb == kNb13) inb = 0, ++id;
        seek();
      } else {
        wp += 2 * n_blocks * 32;
        sp += n_pad / 8;
      }
    };
  #pragma unroll
    for (int j = 0; j < kS - 1; ++j) issue(j);
    const __nv_bfloat16* xrow =
        x + size_t(warp) * hidden + size_t(chunk) * kChunkK;
    const float inv_w =
        stage_token(xs, kChunkSteps, warp, warp < tokens,
                    [&](int k, float* v) { load_bf16x8(xrow + k, v); });
    if (lane == 0) inv[warp] = inv_w;
    __syncthreads();
    STAMP(const unsigned long long t_stream = gtimer();)
    const int c = lane % 4;
    const float f0 = 16384.f * inv[2 * c], f1 = 16384.f * inv[2 * c + 1];
    float* piece =
        part13 + size_t(chunk * warps + wi) * unit_slots13 * kPartial;
    float acc[4][4] = {};
    int slot = 0, next = kS - 1, grp = begin % kChunkGroups;
    for (int i = begin; i < end; ++i) {
      cp_wait<kS - 2>();
      issue(next);
      next = next == kS - 1 ? 0 : next + 1;
      const Slot13& st = ring[slot];
      slot = slot == kS - 1 ? 0 : slot + 1;
      float4 sc[2];
      e8m0x8_to_float(st.s[lane], sc);
      const uint4 w0 = st.w[0][lane], w1 = st.w[1][lane];
      tile_group(acc, w0, w1, x_slab(xs, 2 * grp, lane),
                 x_slab(xs, 2 * grp + 1, lane), sc);
      if (++grp == kChunkGroups || i == end - 1) {
        store_partial(piece, acc, f0, f1);
        piece += kPartial;
        grp = 0;
  #pragma unroll
        for (int a = 0; a < 4; ++a)
  #pragma unroll
          for (int q = 0; q < 4; ++q) acc[a][q] = 0.f;
      }
    }
    cp_wait<0>();
    __syncwarp();
    STAMP(stamp_warp(0, chunk * warps + wi, t_start, t_stream, end - begin);
          t_w2 = gtimer();)
  }
  {
    const int warps = gridDim.x * kWarps;
    const int wi = blockIdx.x * kWarps + warp;
    const int n_blocks = hidden / kFragRows;
    const int total = num_union * n_blocks * kInterGroups;
    const int ranges = min(warps, total), r = min(wi, ranges);
    const int begin = range_start(r, total, ranges);
    const int end = range_start(min(r + 1, ranges), total, ranges);
    if (begin >= end) return;
    const int k_slabs = k_pad / kSlabK, groups = k_pad / 32;
    Slot2* ring = reinterpret_cast<Slot2*>(warp_smem);
    int ii = begin, ig = begin % kInterGroups, id = begin / kInterGroups;
    int inb = id % n_blocks;
    id /= n_blocks;
    const uint4 *wp, *xp;
    const uint2* sp;
    auto seek = [&] {
      const int d = min(id, num_union - 1), e = experts[d];
      wp = w2 + ((size_t(e) * k_slabs + 2 * ig) * n_blocks + inb) * 32 + lane;
      sp = s2 + ((size_t(e) * groups + ig) * hidden + inb * kFragRows) / 8 + g;
      xp = hfrag + (size_t(d) * kInterGroups + ig) * 32 + lane;
    };
    seek();
    auto advance = [&] {
      ++ii;
      if (++ig == kInterGroups) {
        ig = 0;
        if (++inb == n_blocks) inb = 0, ++id;
        seek();
      } else {
        wp += 2 * n_blocks * 32;
        sp += hidden / 8;
        xp += 32;
      }
    };
  #pragma unroll
    for (int j = 0; j < kS2 - 1; ++j) {
      const int n = ii < end ? 16 : 0;
      cp16(&ring[j].w[0][lane], wp, n);
      cp16(&ring[j].w[1][lane], wp + n_blocks * 32, n);
      cp8(&ring[j].s[lane], sp, n / 2);
      cp_commit();
      advance();
    }
  #pragma unroll
    for (int j = 0; j < kS2 - 1; ++j) {
      const int i = begin + j, unit = i / kInterGroups;
      cp16(&ring[j].x[lane],
           hfrag +
               (size_t(min(unit / n_blocks, num_union - 1)) * kInterGroups +
                i % kInterGroups) *
                   32 +
               lane,
           i < end ? 16 : 0);
    }
    cp_commit();
    float* piece = part2 + size_t(wi) * unit_slots2 * kPartial;
    float acc[4][4] = {};
    int slot = 0, next = kS2 - 1, grp = begin % kInterGroups;
    for (int i = begin; i < end; ++i) {
      if (i == begin)
        cp_wait<0>();
      else
        cp_wait<kS2 - 2>();
      const int n = ii < end ? 16 : 0;
      cp16(&ring[next].w[0][lane], wp, n);
      cp16(&ring[next].w[1][lane], wp + n_blocks * 32, n);
      cp8(&ring[next].s[lane], sp, n / 2);
      cp16(&ring[next].x[lane], xp, n);
      cp_commit();
      advance();
      next = next == kS2 - 1 ? 0 : next + 1;
      const Slot2& st = ring[slot];
      slot = slot == kS2 - 1 ? 0 : slot + 1;
      float4 sc[2];
      e8m0x8_to_float(st.s[lane], sc);
      const uint4 w0 = st.w[0][lane], w1 = st.w[1][lane], xv = st.x[lane];
      tile_group(acc, w0, w1, make_uint2(xv.x, xv.y), make_uint2(xv.z, xv.w),
                 sc);
      if (++grp == kInterGroups || i == end - 1) {
        store_partial(piece, acc, yscale, yscale);
        piece += kPartial;
        grp = 0;
  #pragma unroll
        for (int a = 0; a < 4; ++a)
  #pragma unroll
          for (int q = 0; q < 4; ++q) acc[a][q] = 0.f;
      }
    }
    STAMP(stamp_warp(1, wi, t_w2, t_w2, end - begin);)
  }
}
#endif

#ifdef SI_STAMPS
std::vector<int64_t> take_stamps() {
  std::vector<int64_t> host(2 * kStampWarps * 5);
  C10_CUDA_CHECK(cudaMemcpyFromSymbol(host.data(), g_stamps, host.size() * 8));
  return host;
}
#endif

constexpr int kRing13Bytes = kWarps * kStages13 * int(sizeof(Slot13));
constexpr int kRing2Bytes = kWarps * kStages2 * int(sizeof(Slot2));
#ifdef SI_MERGED
  #ifndef SI_STAGES2M
    #define SI_STAGES2M 6
  #endif
constexpr int kStages2M = SI_STAGES2M;
constexpr int kMergedBytes = kWarps * std::max(kStages13 * int(sizeof(Slot13)),
                                               kStages2M* int(sizeof(Slot2)));
#endif

// Most units one warp's range can touch: ceil(len / unit) + 1.
int unit_slots(int64_t total_max, int warps, int unit_len) {
  const int64_t len = (total_max + warps - 1) / warps;
  return int((len + unit_len - 1) / unit_len + 1);
}

// A nonzero w13_event (cudaEvent_t) is recorded right after w13_ring.
void forward(torch::Tensor x, torch::Tensor topk_weights,
             torch::Tensor topk_ids, torch::Tensor w13, torch::Tensor s13,
             torch::Tensor w2, torch::Tensor s2, torch::Tensor part13,
             torch::Tensor part2, torch::Tensor hfrag, torch::Tensor out,
             int64_t num_experts, int64_t inter, double limit, int64_t grid13,
             int64_t grid2, bool pdl, int64_t w13_event) {
  const int tokens = x.size(0), hidden = x.size(1), top_k = topk_ids.size(1);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 &&
              out.scalar_type() == at::kBFloat16);
  TORCH_CHECK(topk_weights.scalar_type() == at::kFloat);
  TORCH_CHECK(topk_ids.scalar_type() == at::kInt ||
              topk_ids.scalar_type() == at::kLong);
  TORCH_CHECK(x.is_contiguous() && out.is_contiguous() &&
              topk_ids.is_contiguous() && topk_weights.is_contiguous());
  TORCH_CHECK(tokens >= 1 && tokens <= kMaxTokens, "tokens must be 1..8");
  TORCH_CHECK(top_k >= 1 && top_k <= kMaxTopK && tokens * top_k <= kMaxSlots,
              "top_k must be 1..8 and tokens x top_k <= 64");
  TORCH_CHECK(num_experts <= kMaxExperts);
  TORCH_CHECK(inter == kInter, "built for intermediate 576");
  TORCH_CHECK(hidden == kChunks * kChunkK && hidden % kFragRows == 0);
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
  TORCH_CHECK(grid13 > 0 && grid13 % kChunks == 0 && grid2 > 0);
  const int max_union = std::min<int64_t>(kMaxSlots, num_experts);
  const int warps13 = grid13 / kChunks * kWarps, warps2 = grid2 * kWarps;
  const int64_t total13 = int64_t(max_union) * kNb13 * kChunkGroups;
  const int64_t total2 =
      int64_t(max_union) * (hidden / kFragRows) * kInterGroups;
  // range_start / range_owner multiply in 32 bits.
  TORCH_CHECK(total13 * warps13 < (1LL << 32) && total2 * warps2 < (1LL << 32));
  const int slots13 = unit_slots(total13, warps13, kChunkGroups);
  const int slots2 = unit_slots(total2, warps2, kInterGroups);
  TORCH_CHECK(part13.numel() >=
              int64_t(kChunks) * warps13 * slots13 * kPartial);
  TORCH_CHECK(part2.numel() >= int64_t(warps2) * slots2 * kPartial);
  TORCH_CHECK(hfrag.numel() >= int64_t(kMaxSlots) * kInterGroups * 32 * 8);
  // |h| < limit^2: the largest power of two keeping it below 2^14 in fp16.
  const float hscale = std::ldexp(
      1.f, 14 - int(std::ceil(std::log2(std::max(1.0, limit * limit)))));

  const c10::cuda::CUDAGuard guard(x.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  int major = 0;
  C10_CUDA_CHECK(cudaDeviceGetAttribute(
      &major, cudaDevAttrComputeCapabilityMajor, x.get_device()));
  cudaLaunchAttribute attr;
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  auto config = [&](int grid) {
    cudaLaunchConfig_t c = {};
    c.gridDim = dim3(grid);
    c.blockDim = dim3(kThreads);
    c.stream = stream;
    if (pdl && major >= 9) {
      c.attrs = &attr;
      c.numAttrs = 1;
    }
    return c;
  };
  const int slots = tokens * top_k;
  const int act_grid = max_union * kPairs * kMaxTokens / kWarps;
  const int sum_grid = hidden / kFragRows * kMaxTokens / kWarps;
  const float* part13_ptr = part13.data_ptr<float>();
  const float* part2_ptr = part2.data_ptr<float>();

  auto launch = [&](auto* ids) {
    using Id = std::remove_cv_t<std::remove_pointer_t<decltype(ids)>>;
#ifdef SI_MERGED
    TORCH_CHECK(grid2 == grid13, "SI_MERGED runs W2 on the W13 grid");
    auto* km = merged_ring<Id, kStages13, kStages2M>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        km, cudaFuncAttributeMaxDynamicSharedMemorySize, kMergedBytes));
    cudaLaunchConfig_t cm = config(grid13);
    cm.dynamicSmemBytes = kMergedBytes;
    C10_CUDA_CHECK(cudaLaunchKernelEx(
        &cm, km, reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), ids,
        slots, tokens, hidden, int(num_experts),
        reinterpret_cast<const uint4*>(w13.data_ptr()),
        reinterpret_cast<const uint2*>(s13.data_ptr()), n_pad,
        part13.data_ptr<float>(), slots13,
        reinterpret_cast<const uint4*>(w2.data_ptr()),
        reinterpret_cast<const uint2*>(s2.data_ptr()), k_pad,
        reinterpret_cast<const uint4*>(hfrag.data_ptr()),
        part2.data_ptr<float>(), slots2, 16384.f / hscale));
    cudaLaunchConfig_t cs = config(sum_grid);
    C10_CUDA_CHECK(cudaLaunchKernelEx(
        &cs, w2_sum<Id>,
        static_cast<const float*>(topk_weights.data_ptr<float>()), ids, top_k,
        tokens, int(num_experts), part2_ptr, warps2, slots2,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), hidden));
    return;
#endif
    auto* k13 = w13_ring<Id, kStages13>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        k13, cudaFuncAttributeMaxDynamicSharedMemorySize, kRing13Bytes));
    k13<<<grid13, kThreads, kRing13Bytes, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), ids, slots,
        tokens, hidden, num_experts,
        reinterpret_cast<const uint4*>(w13.data_ptr()),
        reinterpret_cast<const uint2*>(s13.data_ptr()), n_pad,
        part13.data_ptr<float>(), slots13);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (w13_event)
      C10_CUDA_CHECK(cudaEventRecord(
          reinterpret_cast<cudaEvent_t>(static_cast<intptr_t>(w13_event)),
          stream));
    cudaLaunchConfig_t c = config(act_grid);
    C10_CUDA_CHECK(cudaLaunchKernelEx(
        &c, w13_act<Id>, ids, slots, tokens, int(num_experts), part13_ptr,
        warps13, slots13, float(limit), hscale,
        reinterpret_cast<__half2*>(hfrag.data_ptr())));
    auto* k2 = w2_ring<Id, kStages2>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        k2, cudaFuncAttributeMaxDynamicSharedMemorySize, kRing2Bytes));
    c = config(grid2);
    c.dynamicSmemBytes = kRing2Bytes;
    C10_CUDA_CHECK(cudaLaunchKernelEx(
        &c, k2, ids, slots, int(num_experts),
        reinterpret_cast<const uint4*>(w2.data_ptr()),
        reinterpret_cast<const uint2*>(s2.data_ptr()), k_pad,
        reinterpret_cast<const uint4*>(hfrag.data_ptr()),
        part2.data_ptr<float>(), slots2, hidden, 16384.f / hscale));
    c = config(sum_grid);
    C10_CUDA_CHECK(cudaLaunchKernelEx(
        &c, w2_sum<Id>,
        static_cast<const float*>(topk_weights.data_ptr<float>()), ids, top_k,
        tokens, int(num_experts), part2_ptr, warps2, slots2,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), hidden));
  };
  if (topk_ids.scalar_type() == at::kInt)
    launch(static_cast<const int*>(topk_ids.data_ptr<int>()));
  else
    launch(static_cast<const int64_t*>(topk_ids.data_ptr<int64_t>()));
}

// Resident CTAs per SM of the W13 and W2 ring kernels; 0 where a CTA's
// shared memory does not fit.
std::vector<int64_t> occupancy() {
  int device = 0, smem_max = 0;
  C10_CUDA_CHECK(cudaGetDevice(&device));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(
      &smem_max, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
  auto blocks = [&](auto* kernel, int ring_bytes) -> int64_t {
    cudaFuncAttributes attr;
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, kernel));
    if (int(attr.sharedSizeBytes) + ring_bytes > smem_max) return 0;
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, ring_bytes));
    int n = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &n, kernel, kThreads, ring_bytes));
    return n;
  };
#ifdef SI_MERGED
  const int64_t merged =
      blocks(merged_ring<int, kStages13, kStages2M>, kMergedBytes);
  return {merged, merged};
#endif
  return {blocks(w13_ring<int, kStages13>, kRing13Bytes),
          blocks(w2_ring<int, kStages2>, kRing2Bytes)};
}

}  // namespace superinfer::moe_gemm::stream

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &superinfer::moe_gemm::stream::forward);
  m.def("occupancy", &superinfer::moe_gemm::stream::occupancy);
#ifdef SI_STAMPS
  m.def("take_stamps", &superinfer::moe_gemm::stream::take_stamps);
#endif
}
