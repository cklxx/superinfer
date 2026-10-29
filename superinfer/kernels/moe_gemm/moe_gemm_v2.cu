// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// v2: one persistent, warp-specialized launch for the V4.1 routed experts
// (W13 + clamped SwiGLU, then W2 + routing-weighted sum), same numerics and
// fixed-order reductions as moe_gemm.cu.
//
// Each CTA owns a contiguous run of W13 units (expert, 64 gate + 64 up rows,
// 1280-wide K chunk) and then of W2 units (expert, 128 output rows). A
// producer warp streams every unit's weights + E8M0 scales, repacked into
// contiguous stages, through a shared-memory ring (cp.async.bulk + mbarrier
// on sm_90, cp.async on sm_89), so loads stay in flight across units and
// across the W13 -> W2 boundary. Consumer warps come in groups that take
// alternate stages; each warp owns two 16-row tiles. The expert union is
// built once per CTA; the activation chunk is staged only when it changes.
//
// W13 partials go to global memory; the last CTA of an (expert, row block)
// sums the chunks in order, applies the SwiGLU and bumps the expert's ready
// flag. A W2 unit waits on that flag only before staging h; its producer has
// already prefetched the weights. The last W2 unit of a row block forms the
// top-k sum. The grid never exceeds co-resident capacity, so the flag waits
// cannot deadlock.
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include "mxfp4_tile.cuh"

#ifndef SI_STAGES
  #define SI_STAGES 4
#endif
#ifndef SI_GROUPS
  #define SI_GROUPS 2
#endif

namespace superinfer::moe_gemm {

constexpr int kStages = SI_STAGES;
constexpr int kGroups = SI_GROUPS;
constexpr int kGroupWarps = 4;
constexpr int kConsumerWarps = kGroups * kGroupWarps;
constexpr int kConsumers = kConsumerWarps * 32;
// Consumer warps, then one producer warp and one epilogue warp.
constexpr int kThreadsV2 = kConsumers + 64;
constexpr int kEpi = 8;  // units in flight between consumers and epilogue
static_assert(kGroups == 1 || kGroups == 2);
constexpr int kUnitTiles = 2 * kGroupWarps;  // 8 tiles = 128 rows per unit
constexpr int kUnitRows = kUnitTiles * kTileRows;
constexpr int kChunk = 1280;
constexpr int kSteps13 = kChunk / kStepK;
constexpr int kStageSteps13 = 4, kStageSteps2 = 3;
constexpr int kStages13 = kSteps13 / kStageSteps13;
constexpr int kSteps2 = 9;
constexpr int kStages2 = kSteps2 / kStageSteps2;
constexpr int kTileStepBytes = 32 * 16;
constexpr int kScaleWordsPerTileStep = 8;
__host__ __device__ constexpr int stage_weight_bytes(int steps) {
  return kUnitTiles * steps * kTileStepBytes;
}
__host__ __device__ constexpr int stage_bytes(int steps) {
  return stage_weight_bytes(steps) +
         kUnitTiles * steps * kScaleWordsPerTileStep * 4;
}
constexpr int kStageBytes13 = stage_bytes(kStageSteps13);
constexpr int kStageBytes2 = stage_bytes(kStageSteps2);
constexpr int kSlotBytes = kStageBytes13;
constexpr int kMaxSlotsV2 = 64;
constexpr int kMaxExpertsV2 = 1024;

static_assert(kSteps13 % kStageSteps13 == 0 && kSteps2 % kStageSteps2 == 0);
static_assert(kSlotBytes >= kStageBytes2 && kSlotBytes % 128 == 0);

// Opt-in (SI_MOE_STAMPS=1) per-CTA counters: [0] globaltimer start, [1] smid,
// [2] consumer warp 0 clocks waiting for full stages, [3] its total clocks,
// [4] producer clocks waiting for empty slots, [5] globaltimer W13 done,
// [6] globaltimer first h staged, [7] globaltimer end.
constexpr int kStampCtasV2 = 4096;
#ifdef SI_STAMPS
__device__ unsigned long long g_v2[kStampCtasV2][8];
  #define V2_STAMP(...) __VA_ARGS__
#else
  #define V2_STAMP(...)
#endif
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

struct UnionV2 {
  uint32_t bits[32];
  int prefix[33];
};

struct Smem {
  alignas(128) unsigned char ring[kStages][kSlotBytes];
  // x chunk during W13, then h of the current expert during W2.
  uint4 xs[kSteps13 * 2 * 32];
  float4 scales[kConsumerWarps][2][kStageSteps13 * 8];
  float merge[kGroupWarps][2][4][32];
  alignas(8) uint64_t full[kStages];
  alignas(8) uint64_t empty[kStages];
  alignas(8) uint64_t unit_full[kEpi];
  alignas(8) uint64_t unit_free[kEpi];
  UnionV2 u;
  float inv_x[kMaxTokens];
  float inv_h[kMaxTokens];
};

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(smem_addr(bar)),
               "r"(count));
}

__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
  const uint32_t addr = smem_addr(bar);
  uint32_t done = 0;
  while (!done) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], "
        "%2; selp.u32 %0, 1, 0, p; }"
        : "=r"(done)
        : "r"(addr), "r"(parity)
        : "memory");
#else
    asm volatile(
        "{ .reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [%1], %2; "
        "selp.u32 %0, 1, 0, p; }"
        : "=r"(done)
        : "r"(addr), "r"(parity)
        : "memory");
    if (!done) __nanosleep(20);
#endif
  }
}

__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(smem_addr(bar))
               : "memory");
}

// One stage global -> shared, completing on `bar`. Called by the whole
// producer warp.
__device__ __forceinline__ void copy_stage(void* dst, const void* src,
                                           int bytes, uint64_t* bar) {
  const int lane = threadIdx.x & 31;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  if (lane == 0) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(
                     smem_addr(bar)),
                 "r"(bytes)
                 : "memory");
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
        "[%0], [%1], %2, [%3];" ::"r"(smem_addr(dst)),
        "l"(src), "r"(bytes), "r"(smem_addr(bar))
        : "memory");
  }
#else
  for (int off = lane * 16; off < bytes; off += 32 * 16)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(
                     smem_addr(static_cast<char*>(dst) + off)),
                 "l"(static_cast<const char*>(src) + off)
                 : "memory");
  asm volatile(
      "cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(smem_addr(bar))
      : "memory");
#endif
}

__device__ __forceinline__ void consumer_sync() {
  asm volatile("bar.sync 1, %0;" ::"n"(kConsumers) : "memory");
}

__device__ __forceinline__ void named_sync(int id, int threads) {
  asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(threads) : "memory");
}

__device__ __forceinline__ void named_arrive(int id, int threads) {
  asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(threads) : "memory");
}

__device__ int build_union_v2(UnionV2& u, const int* topk_ids, int slots,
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

__device__ int union_expert_v2(const UnionV2& u, int d) {
  int w = 0;
  while (w < 31 && u.prefix[w + 1] <= d) ++w;
  uint32_t m = u.bits[w];
  for (int n = d - u.prefix[w]; n; --n) m &= m - 1;
  return w * 32 + __ffs(m) - 1;
}

__device__ int union_rank_v2(const UnionV2& u, int e) {
  return u.prefix[e >> 5] + __popc(u.bits[e >> 5] & ((1u << (e & 31)) - 1));
}

__device__ __forceinline__ void load_bf16x8_cg(const __nv_bfloat16* p,
                                               float* v) {
  const uint4 raw = __ldcg(reinterpret_cast<const uint4*>(p));
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(h[i]);
    v[2 * i] = f.x;
    v[2 * i + 1] = f.y;
  }
}

// Experts split into waves; each CTA runs W13 of every wave, then W2 of every
// wave, so a wave's h is finished well before its W2 units need it.
constexpr int kWaves = 2;

struct Plan {
  int num_union, row_blocks13, chunks, row_blocks2;
  int d0[kWaves], nd[kWaves];
  int64_t begin13[kWaves], end13[kWaves], begin2[kWaves], end2[kWaves];
};

__device__ Plan make_plan(int num_union, int inter, int hidden) {
  Plan p;
  p.num_union = num_union;
  p.row_blocks13 = inter / (kUnitRows / 2);
  p.chunks = hidden / kChunk;
  p.row_blocks2 = hidden / kUnitRows;
  const int64_t grid = gridDim.x, c = blockIdx.x;
  for (int w = 0; w < kWaves; ++w) {
    p.d0[w] = w * num_union / kWaves;
    p.nd[w] = (w + 1) * num_union / kWaves - p.d0[w];
    const int64_t units13 = int64_t(p.nd[w]) * p.row_blocks13 * p.chunks;
    const int64_t units2 = int64_t(p.nd[w]) * p.row_blocks2;
    p.begin13[w] = c * units13 / grid;
    p.end13[w] = (c + 1) * units13 / grid;
    // W2 remainders go to the other end of the grid, evening out totals.
    p.begin2[w] = units2 - (grid - c) * units2 / grid;
    p.end2[w] = units2 - (grid - c - 1) * units2 / grid;
  }
  return p;
}

struct Unit13 {
  int chunk, d, rb;
};

__device__ __forceinline__ Unit13 unit13(const Plan& p, int w, int64_t u) {
  const int per_chunk = p.nd[w] * p.row_blocks13;
  const int r = int(u % per_chunk);
  return {int(u / per_chunk), p.d0[w] + r / p.row_blocks13, r % p.row_blocks13};
}

__global__ void __launch_bounds__(kThreadsV2) moe_v2_kernel(
    const __nv_bfloat16* __restrict__ x, const float* __restrict__ topk_weights,
    const int* __restrict__ topk_ids, int top_k, int tokens, int hidden,
    int inter, int num_experts, const unsigned char* __restrict__ w13,
    const unsigned char* __restrict__ w2, float* __restrict__ part,
    __nv_bfloat16* __restrict__ h, __nv_bfloat16* __restrict__ y,
    int* __restrict__ counters13, int* __restrict__ counters2,
    int* __restrict__ ready, int* __restrict__ done,
    __nv_bfloat16* __restrict__ out, float limit) {
  // Cast straight from the shared array so loads stay LDS (an integer
  // round-trip for alignment would make them generic).
  extern __shared__ __align__(128) unsigned char smem_raw[];
  Smem& sm = *reinterpret_cast<Smem*>(smem_raw);
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const bool producer = warp == kConsumerWarps;

  if (threadIdx.x == 0) {
    for (int s = 0; s < kStages; ++s) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
      mbar_init(&sm.full[s], 1);
#else
      mbar_init(&sm.full[s], 32);
#endif
      mbar_init(&sm.empty[s], kGroupWarps);
    }
    for (int k = 0; k < kEpi; ++k) {
      mbar_init(&sm.unit_full[k], kGroupWarps);
      mbar_init(&sm.unit_free[k], 1);
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
  }
  const int num_union =
      build_union_v2(sm.u, topk_ids, tokens * top_k, num_experts);
  V2_STAMP(
      unsigned long long* st =
          threadIdx.x % 32 == 0 && blockIdx.x < kStampCtasV2 ? g_v2[blockIdx.x]
                                                             : nullptr;
      unsigned long long wait_clk = 0, t_begin = clock64();
      if (threadIdx.x == 0) {
        unsigned smid;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        st[0] = gtimer();
        st[1] = smid;
      })
  const Plan p = make_plan(num_union, inter, hidden);

  if (producer) {
    int slot = 0;
    uint32_t phase = 0;
    auto push = [&](const unsigned char* src, int bytes) {
      V2_STAMP(const unsigned long long w0 = clock64());
      mbar_wait(&sm.empty[slot], phase ^ 1);
      V2_STAMP(wait_clk += clock64() - w0);
      copy_stage(sm.ring[slot], src, bytes, &sm.full[slot]);
      if (++slot == kStages) slot = 0, phase ^= 1;
    };
    for (int w = 0; w < kWaves; ++w)
      for (int64_t u = p.begin13[w]; u < p.end13[w]; ++u) {
        const Unit13 n = unit13(p, w, u);
        const int e = union_expert_v2(sm.u, n.d);
        const unsigned char* src =
            w13 + ((int64_t(e) * p.row_blocks13 + n.rb) * p.chunks + n.chunk) *
                      kStages13 * kStageBytes13;
        for (int s = 0; s < kStages13; ++s)
          push(src + s * kStageBytes13, kStageBytes13);
      }
    for (int w = 0; w < kWaves; ++w)
      for (int64_t v = p.begin2[w]; v < p.end2[w]; ++v) {
        const int d = p.d0[w] + int(v / p.row_blocks2);
        const int rb = int(v % p.row_blocks2);
        const int e = union_expert_v2(sm.u, d);
        const unsigned char* src =
            w2 + (int64_t(e) * p.row_blocks2 + rb) * kStages2 * kStageBytes2;
        for (int s = 0; s < kStages2; ++s)
          push(src + s * kStageBytes2, kStageBytes2);
      }
    V2_STAMP(if (st) st[4] = wait_clk);
  } else if (warp < kConsumerWarps) {
    const int group = warp / kGroupWarps, gw = warp % kGroupWarps;
    const int g = lane / 4, c = lane % 4;
    int slot = 0;
    uint32_t phase = 0;
    int64_t stage_count = 0, seq = 0;
    // Runs `steps` per stage over `stages` stages of the current unit for
    // tiles gw and gw + 4; this group takes every kGroups-th stage.
    auto run_unit = [&](int stages, int steps, const uint4* act,
                        float (&acc0)[4], float (&acc1)[4]) {
      for (int s = 0; s < stages; ++s, ++stage_count) {
        if (stage_count % kGroups == group) {
          V2_STAMP(const unsigned long long w0 = clock64());
          mbar_wait(&sm.full[slot], phase);
          V2_STAMP(wait_clk += clock64() - w0);
          const unsigned char* base = sm.ring[slot];
          const uint4* wv = reinterpret_cast<const uint4*>(base);
          const uint32_t* sv = reinterpret_cast<const uint32_t*>(
              base + stage_weight_bytes(steps));
          const int words = steps * 8;
          if (lane < words) {
            sm.scales[warp][0][lane] = e8m0x4_to_float4(sv[gw * words + lane]);
            sm.scales[warp][1][lane] =
                e8m0x4_to_float4(sv[(gw + kGroupWarps) * words + lane]);
          }
          __syncwarp();
#ifndef SI_NOCOMPUTE
  #pragma unroll 4
          for (int jj = 0; jj < steps; ++jj) {
            const int j = s * steps + jj;
            const uint4 x0 = act[(j * 2) * 32 + lane];
            const uint4 x1 = act[(j * 2 + 1) * 32 + lane];
            tile_step(acc0, wv[(gw * steps + jj) * 32 + lane], x0, x1,
                      sm.scales[warp][0][jj * 8 + g]);
            tile_step(acc1, wv[((gw + kGroupWarps) * steps + jj) * 32 + lane],
                      x0, x1, sm.scales[warp][1][jj * 8 + g]);
          }
#endif
          __syncwarp();
          if (lane == 0) mbar_arrive(&sm.empty[slot]);
        }
        if (++slot == kStages) slot = 0, phase ^= 1;
      }
    };
    // Group 1 hands its sums to group 0 through a pair of named barriers
    // per warp pair (no CTA-wide stall); group 0 adds them in fixed order.
    auto merge = [&](float (&acc0)[4], float (&acc1)[4]) {
      if (kGroups == 1) return;
      if (group == 1) {
        if (seq > 0) named_sync(6 + gw, 64);
        for (int i = 0; i < 4; ++i) {
          sm.merge[gw][0][i][lane] = acc0[i];
          sm.merge[gw][1][i][lane] = acc1[i];
        }
        named_arrive(2 + gw, 64);
      } else {
        named_sync(2 + gw, 64);
        for (int i = 0; i < 4; ++i) {
          acc0[i] += sm.merge[gw][0][i][lane];
          acc1[i] += sm.merge[gw][1][i][lane];
        }
        named_arrive(6 + gw, 64);
      }
    };
    // Group 0 publishes a finished unit to the epilogue warp.
    auto publish = [&]() {
      __syncwarp();
      if (lane == 0) {
        const int k = int(seq % kEpi);
        mbar_wait(&sm.unit_free[k], uint32_t(seq / kEpi & 1) ^ 1);
        mbar_arrive(&sm.unit_full[k]);
      }
    };

    int staged_chunk = -1;
    for (int w = 0; w < kWaves; ++w)
      for (int64_t u = p.begin13[w]; u < p.end13[w]; ++u, ++seq) {
        const Unit13 n = unit13(p, w, u);
        if (n.chunk != staged_chunk) {
          consumer_sync();
          for (int t = warp; t < kMaxTokens; t += kConsumerWarps) {
            const __nv_bfloat16* xrow =
                x + size_t(t) * hidden + size_t(n.chunk) * kChunk;
            const float inv = stage_token(
                sm.xs, kSteps13, t, t < tokens,
                [&](int k, float* v) { load_bf16x8_cg(xrow + k, v); });
            if (lane == 0) sm.inv_x[t] = inv;
          }
          consumer_sync();
          staged_chunk = n.chunk;
        }
        float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
        run_unit(kStages13, kStageSteps13, sm.xs, acc0, acc1);
        merge(acc0, acc1);
        if (group != 0) continue;
        const int64_t group13 = int64_t(n.d) * p.row_blocks13 + n.rb;
        float* pp =
            part + (group13 * p.chunks + n.chunk) * kMaxTokens * kUnitRows;
        const float f0 = 16384.f * sm.inv_x[2 * c];
        const float f1 = 16384.f * sm.inv_x[2 * c + 1];
#pragma unroll
        for (int t = 0; t < 2; ++t) {
          const float* a = t ? acc1 : acc0;
          const int row = (gw + t * kGroupWarps) * kTileRows + g;
          pp[(2 * c) * kUnitRows + row] = a[0] * f0;
          pp[(2 * c + 1) * kUnitRows + row] = a[1] * f1;
          pp[(2 * c) * kUnitRows + row + 8] = a[2] * f0;
          pp[(2 * c + 1) * kUnitRows + row + 8] = a[3] * f1;
        }
        publish();
      }

    V2_STAMP(if (threadIdx.x == 0) st[5] = gtimer());
    int staged_d = -1;
    for (int w = 0; w < kWaves; ++w)
      for (int64_t v = p.begin2[w]; v < p.end2[w]; ++v, ++seq) {
        const int d = p.d0[w] + int(v / p.row_blocks2);
        const int rb = int(v % p.row_blocks2);
        if (d != staged_d) {
          consumer_sync();
          if (threadIdx.x == 0) {
            while (atomicAdd(ready + d, 0) < p.row_blocks13) __nanosleep(256);
            __threadfence();
          }
          consumer_sync();
          for (int t = warp; t < kMaxTokens; t += kConsumerWarps) {
            const __nv_bfloat16* hrow =
                h + (size_t(d) * kMaxTokens + t) * inter;
            const float inv = stage_token(
                sm.xs, kSteps2, t, t < tokens,
                [&](int k, float* v) { load_bf16x8_cg(hrow + k, v); });
            if (lane == 0) sm.inv_h[t] = inv;
          }
          consumer_sync();
          V2_STAMP(if (threadIdx.x == 0 && !st[6]) st[6] = gtimer());
          staged_d = d;
        }
        float acc0[4] = {0.f, 0.f, 0.f, 0.f}, acc1[4] = {0.f, 0.f, 0.f, 0.f};
        run_unit(kStages2, kStageSteps2, sm.xs, acc0, acc1);
        merge(acc0, acc1);
        if (group != 0) continue;
        const float f0 = 16384.f * sm.inv_h[2 * c];
        const float f1 = 16384.f * sm.inv_h[2 * c + 1];
        __nv_bfloat16* yd =
            y + size_t(d) * kMaxTokens * hidden + size_t(rb) * kUnitRows;
#pragma unroll
        for (int t = 0; t < 2; ++t) {
          const float* a = t ? acc1 : acc0;
          const int row = (gw + t * kGroupWarps) * kTileRows + g;
          yd[size_t(2 * c) * hidden + row] = __float2bfloat16_rn(a[0] * f0);
          yd[size_t(2 * c + 1) * hidden + row] = __float2bfloat16_rn(a[1] * f1);
          yd[size_t(2 * c) * hidden + row + 8] = __float2bfloat16_rn(a[2] * f0);
          yd[size_t(2 * c + 1) * hidden + row + 8] =
              __float2bfloat16_rn(a[3] * f1);
        }
        publish();
      }
    if (kGroups > 1 && group == 1 && seq > 0) named_sync(6 + gw, 64);
  } else {
    // Epilogue warp: arrival counting and the fixed-order reductions, off
    // the consumers' path.
    int64_t seq = 0;
    auto take = [&](int* counter, int expected) {
      const int k = int(seq % kEpi);
      mbar_wait(&sm.unit_full[k], uint32_t(seq / kEpi & 1));
      ++seq;
      int last = 0;
      if (lane == 0) {
        mbar_arrive(&sm.unit_free[k]);
        __threadfence();
        last = atomicAdd(counter, 1) == expected - 1;
        if (last) *counter = 0;
      }
      last = __shfl_sync(0xffffffffu, last, 0);
      if (last) __threadfence();
      return last != 0;
    };
    for (int w = 0; w < kWaves; ++w)
      for (int64_t u = p.begin13[w]; u < p.end13[w]; ++u) {
        const Unit13 n = unit13(p, w, u);
        const int64_t group13 = int64_t(n.d) * p.row_blocks13 + n.rb;
        if (!take(counters13 + group13, p.chunks)) continue;
        const float* pb = part + group13 * p.chunks * kMaxTokens * kUnitRows;
        constexpr int half = kUnitRows / 2;
        for (int i = lane; i < tokens * half; i += 32) {
          const int t = i / half, r = i % half;
          float gate = 0.f, up = 0.f;
          for (int s = 0; s < p.chunks; ++s) {
            const float* q = pb + (s * kMaxTokens + t) * kUnitRows;
            gate += __ldcg(q + r);
            up += __ldcg(q + half + r);
          }
          gate = fminf(__bfloat162float(__float2bfloat16_rn(gate)), limit);
          up = fmaxf(-limit,
                     fminf(__bfloat162float(__float2bfloat16_rn(up)), limit));
          const float act = gate / (1.f + expf(-gate)) * up;
          h[(size_t(n.d) * kMaxTokens + t) * inter + n.rb * half + r] =
              __float2bfloat16_rn(act);
        }
        __syncwarp();
        if (lane == 0) {
          __threadfence();
          atomicAdd(ready + n.d, 1);
        }
      }
    const unsigned short* ys = reinterpret_cast<const unsigned short*>(y);
    for (int w = 0; w < kWaves; ++w)
      for (int64_t v = p.begin2[w]; v < p.end2[w]; ++v) {
        const int rb = int(v % p.row_blocks2);
        if (!take(counters2 + rb, num_union)) continue;
        for (int i = lane; i < tokens * kUnitRows; i += 32) {
          const int t = i / kUnitRows, r = rb * kUnitRows + i % kUnitRows;
          float sum = 0.f;
          for (int k = 0; k < top_k; ++k) {
            const int dk = union_rank_v2(sm.u, topk_ids[t * top_k + k]);
            const unsigned short bits =
                __ldcg(ys + (size_t(dk) * kMaxTokens + t) * hidden + r);
            sum += topk_weights[t * top_k + k] *
                   __bfloat162float(__ushort_as_bfloat16(bits));
          }
          out[size_t(t) * hidden + r] = __float2bfloat16_rn(sum);
        }
      }
  }

  V2_STAMP(if (threadIdx.x == 0) {
    st[2] = wait_clk;
    st[3] = clock64() - t_begin;
    st[7] = gtimer();
  })
  // The last CTA out re-arms the ready flags for the next launch.
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    if (atomicAdd(done, 1) == int(gridDim.x) - 1) {
      for (int d = 0; d < num_union; ++d) ready[d] = 0;
      *done = 0;
    }
  }
}

torch::Tensor take_stamps_v2() {
#ifdef SI_STAMPS
  auto host = torch::empty({kStampCtasV2, 8}, torch::kInt64);
  C10_CUDA_CHECK(cudaMemcpyFromSymbol(host.data_ptr(), g_v2, host.nbytes()));
  void* dev = nullptr;
  C10_CUDA_CHECK(cudaGetSymbolAddress(&dev, g_v2));
  C10_CUDA_CHECK(cudaMemset(dev, 0, host.nbytes()));
  return host;
#else
  return torch::empty({0}, torch::kInt64);
#endif
}

int smem_bytes() { return int(sizeof(Smem)); }

void forward_v2(torch::Tensor x, torch::Tensor topk_weights,
                torch::Tensor topk_ids, torch::Tensor w13, torch::Tensor w2,
                torch::Tensor part, torch::Tensor h, torch::Tensor y,
                torch::Tensor counters, torch::Tensor out, int64_t num_experts,
                int64_t inter, double limit, int64_t grid) {
  const int tokens = x.size(0), hidden = x.size(1), top_k = topk_ids.size(1);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 &&
              out.scalar_type() == at::kBFloat16);
  TORCH_CHECK(topk_weights.scalar_type() == at::kFloat);
  TORCH_CHECK(topk_ids.scalar_type() == at::kInt);
  TORCH_CHECK(x.is_contiguous() && out.is_contiguous() &&
              topk_ids.is_contiguous() && topk_weights.is_contiguous());
  TORCH_CHECK(tokens >= 1 && tokens <= kMaxTokens, "tokens must be 1..8");
  TORCH_CHECK(tokens * top_k <= kMaxSlotsV2, "tokens x top_k must be <= 64");
  TORCH_CHECK(num_experts <= kMaxExpertsV2);
  TORCH_CHECK(hidden % kChunk == 0 && hidden % kUnitRows == 0);
  TORCH_CHECK(inter == kSteps2 * kStepK, "v2 is built for intermediate 576");
  const int row_blocks13 = inter / (kUnitRows / 2), chunks = hidden / kChunk;
  const int row_blocks2 = hidden / kUnitRows;
  TORCH_CHECK(part.numel() >= int64_t(kMaxSlotsV2) * row_blocks13 * chunks *
                                  kMaxTokens * kUnitRows);
  TORCH_CHECK(h.numel() >= int64_t(kMaxSlotsV2) * kMaxTokens * inter);
  TORCH_CHECK(y.numel() >= int64_t(kMaxSlotsV2) * kMaxTokens * hidden);
  TORCH_CHECK(counters.numel() >=
              kMaxSlotsV2 * row_blocks13 + row_blocks2 + kMaxSlotsV2 + 1);

  const c10::cuda::CUDAGuard guard(x.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  int* counters13 = counters.data_ptr<int>();
  int* counters2 = counters13 + kMaxSlotsV2 * row_blocks13;
  int* ready = counters2 + row_blocks2;
  int* done = ready + kMaxSlotsV2;
  const int smem = smem_bytes();
  C10_CUDA_CHECK(cudaFuncSetAttribute(
      moe_v2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  int per_sm = 0, sms = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &per_sm, moe_v2_kernel, kThreadsV2, smem));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount,
                                        x.get_device()));
  // Ready-flag waits need every CTA resident at once.
  TORCH_CHECK(grid >= 1 && grid <= int64_t(per_sm) * sms,
              "grid exceeds co-resident CTAs: ", grid, " > ", per_sm, " x ",
              sms);
  moe_v2_kernel<<<int(grid), kThreadsV2, smem, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
      topk_weights.data_ptr<float>(), topk_ids.data_ptr<int>(), top_k, tokens,
      hidden, int(inter), int(num_experts), w13.data_ptr<uint8_t>(),
      w2.data_ptr<uint8_t>(), part.data_ptr<float>(),
      reinterpret_cast<__nv_bfloat16*>(h.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), counters13, counters2,
      ready, done, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      float(limit));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Co-resident CTAs per SM at the kernel's shared-memory footprint.
int64_t occupancy() {
  const int smem = smem_bytes();
  C10_CUDA_CHECK(cudaFuncSetAttribute(
      moe_v2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  int blocks = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &blocks, moe_v2_kernel, kThreadsV2, smem));
  return blocks;
}

}  // namespace superinfer::moe_gemm

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &superinfer::moe_gemm::forward_v2);
  m.def("occupancy", &superinfer::moe_gemm::occupancy);
  m.def("take_stamps", &superinfer::moe_gemm::take_stamps_v2);
  m.def("stage_bytes", [] {
    return std::make_pair(superinfer::moe_gemm::kStageBytes13,
                          superinfer::moe_gemm::kStageBytes2);
  });
}
