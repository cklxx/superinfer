// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// One pipelined launch per MoE layer (PIPELINE.md, CLAIMS record 6): routed
// W13 -> act -> W2 -> top-k sum plus the shared expert, as one persistent
// grid of one CTA per SM. Prototype (P0): the shared expert is a stand-in of
// two route-independent MXFP4 experts read from a second weight tensor.
//
// Work is a fixed topological list of claims (kinds below). A CTA takes
// claims from a global counter (dynamic) or a strided slice (static). Waits
// are per expert or per output block, never grid-wide:
//   W13 claim (slot, pair, K chunk) -> fp32 partial; the 8th chunk of a pair
//     hands (slot, pair) to a finisher warp: fixed-order sum, clamped SiLU,
//     h fragments, then h_ready[slot] += 1.
//   W2 claim (slot, output blocks) waits for h_ready[slot] == kPairs (only
//     its h copy waits; weights load at once) -> fp32 y per block; the last
//     slot of a block hands it to a finisher: top-k sum + shared, bf16 out.
// Every claim's list position precedes all claims that wait on it, so any
// claimed work completes whichever CTAs are resident.
//
// Warp roles (384 threads): warp 0 claims and loads weights and scales;
// warp 1 stages x (CTAs 0..31), then loads each claim's activation slice
// (x or h) after its event; warps 2-3 run finishers; warps 4-11 consume.
// sm_90 loads with cp.async.bulk + mbarrier tx counts and splits registers
// with setmaxnreg; the reduced sm_89 build (correctness only) loads with
// cp.async on the same barriers and smaller claims.
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <vector>

#include "expert_union.cuh"
#include "mxfp4_tile.cuh"

#ifndef SI_PIPE_MUTANT  // 0 = none; see the P0 mutants in PIPELINE.md
  #define SI_PIPE_MUTANT 0
#endif
#ifndef SI_PIPE_REDUCED  // sm_89 correctness build: smaller claims and ring
  #define SI_PIPE_REDUCED 0
#endif

namespace superinfer::moe_gemm::pipe {

constexpr int kThreads = 384;
constexpr int kConsumerWarps = 8;
constexpr int kConsumerThreads = kConsumerWarps * 32;
constexpr int kHidden = 5120;
constexpr int kInter = 576;
constexpr int kNb2 = kHidden / kFragRows;    // 80 W2 output blocks
constexpr int kInterGroups = kInter / 32;    // 18
constexpr int kPairs = kInter / kFragRows;   // 9 (gate p, up p + 9)
constexpr int kKGroups = kHidden / 32;       // 160
constexpr int kXChunk = 1280;                // x scaling chunk (as ring)
constexpr int kXChunks = kHidden / kXChunk;  // 4
constexpr int kXSteps = kXChunk / kStepK;    // 20
constexpr int kStandIn = 2;                  // P0 shared stand-in slots
constexpr int kMaxSlots = 64;
constexpr int kMaxQ = kMaxSlots + kStandIn;
constexpr int kMaxTopK = 8;
constexpr int kMaxExperts = 1024;
constexpr int kPartial = kMaxTokens * kFragRows;  // floats per 64-row block
constexpr int kLag = 3;                           // W2(e) after W13(e + 3)

#if SI_PIPE_REDUCED
constexpr int kG13 = 10;  // K groups per W13 claim (320 K)
constexpr int kNbW2 = 1;  // output blocks per W2 main claim
constexpr int kRing = 3;
#else
constexpr int kG13 = 20;  // 640 K: two claims per x scaling chunk
constexpr int kNbW2 = 2;
constexpr int kRing = 4;
#endif
constexpr int kKc = kKGroups / kG13;  // W13 K chunks per pair
static_assert(kXChunk % (kG13 * 32) == 0, "claim inside one x chunk");

// Claim slot layout in shared memory.
constexpr int kW13Weights = 2 * 2 * kG13 * 512;  // gate+up blocks
constexpr int kW13Scales = 2 * kG13 * 64;
constexpr int kW13Act = kG13 * 512;  // x fragments
constexpr int kW2Weights = kNbW2 * 2 * kInterGroups * 512;
constexpr int kW2Scales = kNbW2 * kInterGroups * 64;
constexpr int kW2Act = kInterGroups * 512;  // h fragments
constexpr int kW13Bytes = kW13Weights + kW13Scales + kW13Act;
constexpr int kW2Bytes = kW2Weights + kW2Scales + kW2Act;
constexpr int kSlotBytes = kW13Bytes > kW2Bytes ? kW13Bytes : kW2Bytes;
constexpr int kRingBytes = kRing * kSlotBytes;
// After consumption a slot holds the 8 warps' accumulators for reduction.
static_assert(kConsumerWarps * kPartial * 4 <= kSlotBytes, "scratch fits");

enum Kind : int { kW13 = 0, kW2 = 1, kEnd = 2 };

struct Claim {
  int kind, slot, a, b;  // W13: a = pair, b = K chunk; W2: a = nb0, b = count
};

// Global scratch, sized for kMaxQ slots; counters reset by the last CTA.
struct Sync {
  unsigned head, done, x_ready, pad;
  unsigned cnt13[kMaxQ * kPairs];
  unsigned h_ready[kMaxQ];
  unsigned cnt2[kNb2];
};

struct Params {
  const __nv_bfloat16* x;
  const void* topk_ids;
  const float* topk_weights;
  int ids64, tokens, top_k, num_experts;
  const uint4* w13;
  const uint2* s13;
  const uint4* w2;
  const uint2* s2;
  const uint4* sw13;  // stand-in experts, same layouts
  const uint2* ss13;
  const uint4* sw2;
  const uint2* ss2;
  int n_pad, k_pad;
  uint4* xfrag;   // [kXChunks][kXSteps * 2 * 32]
  float* inv;     // [kMaxTokens][kXChunks]
  float* part13;  // [kMaxQ][kPairs][kKc][2][kPartial]
  uint4* hfrag;   // [kMaxQ][kInterGroups][32]
  float* ybuf;    // [kMaxQ][kNb2][kPartial]
  Sync* sync;
  __nv_bfloat16* out;
  float limit, hscale, yscale;
  // Null, or per CTA [1 + kMaxStampClaims][4]: row 0 {start, end, smid,
  // claims}; claim rows {desc, consume start, consume end, act-load wait}.
  unsigned long long* stamps;
  unsigned long long* events;  // null, or [kEventStamps] after the CTA rows
};
constexpr int kMaxStampClaims = 127;
constexpr int kStampRow = 4 * (1 + kMaxStampClaims);
// x_ready, then h_ready per slot, then combine per output block.
constexpr int kEventStamps = 1 + kMaxQ + kNb2;

// ---- PTX helpers -----------------------------------------------------------
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mbar_init(uint64_t* b, int count) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(smem_u32(b)),
               "r"(count));
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
  asm volatile("{ .reg .b64 st; mbarrier.arrive.shared.b64 st, [%0]; }" ::"r"(
                   smem_u32(b))
               : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, int parity) {
  const uint32_t a = smem_u32(b);
  uint32_t ok = 0;
  do {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "{ .reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], %2;"
        " selp.u32 %0, 1, 0, p; }"
        : "=r"(ok)
        : "r"(a), "r"(parity)
        : "memory");
#else
    asm volatile(
        "{ .reg .pred p; mbarrier.test_wait.parity.shared.b64 p, [%1], %2;"
        " selp.u32 %0, 1, 0, p; }"
        : "=r"(ok)
        : "r"(a), "r"(parity)
        : "memory");
#endif
  } while (!ok);
}
__device__ __forceinline__ unsigned ld_acquire(const unsigned* p) {
  unsigned v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
               : "=r"(v)
               : "l"(p)
               : "memory");
  return v;
}
__device__ __forceinline__ unsigned atom_add_acq_rel(unsigned* p, unsigned v) {
  unsigned old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
               : "=r"(old)
               : "l"(p), "r"(v)
               : "memory");
  return old;
}
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ unsigned smid() {
  unsigned s;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
  return s;
}

// Loader: one barrier phase per claim. sm_90: lane 0 of warp 0 posts the
// byte count, every copy completes bytes; warp 1 lane 0 arrives once. sm_89:
// all 64 lanes of warps 0-1 arrive when their cp.async copies land.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
constexpr int kFullCount = 2;
__device__ __forceinline__ void copy_async(void* dst, const void* src,
                                           int bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
      "[%0], [%1], %2, [%3];" ::"r"(smem_u32(dst)),
      "l"(src), "r"(bytes), "r"(smem_u32(bar))
      : "memory");
}
__device__ __forceinline__ void post_bytes(uint64_t* bar, int bytes) {
  asm volatile(
      "{ .reg .b64 st; mbarrier.arrive.expect_tx.shared.b64 st, [%0], %1; }" ::
          "r"(smem_u32(bar)),
      "r"(bytes)
      : "memory");
}
__device__ __forceinline__ void loader_done(uint64_t* bar, bool posted) {
  if ((threadIdx.x & 31) == 0 && !posted) mbar_arrive(bar);
}
__device__ __forceinline__ void proxy_fence() {
  asm volatile("fence.proxy.async.global;" ::: "memory");
}
#else
constexpr int kFullCount = 64;
// One thread copies `bytes` (a multiple of 16), as the sm_90 bulk copy does.
__device__ __forceinline__ void copy_async(void* dst, const void* src,
                                           int bytes, uint64_t*) {
  for (int o = 0; o < bytes; o += 16)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(
                     smem_u32(static_cast<char*>(dst) + o)),
                 "l"(static_cast<const char*>(src) + o)
                 : "memory");
}
__device__ __forceinline__ void post_bytes(uint64_t*, int) {}
__device__ __forceinline__ void loader_done(uint64_t* bar, bool) {
  asm volatile(
      "cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(smem_u32(bar))
      : "memory");
}
__device__ __forceinline__ void proxy_fence() {}
#endif

// Generic-proxy writes to a slot (reduction scratch) before the next bulk
// copy into it.
__device__ __forceinline__ void smem_proxy_fence() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
}

// The activation slice: lane 0 alone on sm_90, all 32 lanes share it on sm_89.
__device__ __forceinline__ void copy_act(void* dst, const void* src, int bytes,
                                         uint64_t* bar) {
  const int lane = threadIdx.x & 31;
  if (kFullCount == 2) {
    if (lane == 0) copy_async(dst, src, bytes, bar);
  } else {
    const int piece = bytes / 32;
    copy_async(static_cast<char*>(dst) + lane * piece,
               static_cast<const char*>(src) + lane * piece, piece, bar);
  }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && \
    defined(__CUDA_ARCH_FEAT_SM90_ALL)
  #define SI_SETMAXNREG(op, n) \
    asm volatile("setmaxnreg." #op ".sync.aligned.u32 " #n ";")
#else
  #define SI_SETMAXNREG(op, n)
#endif

// ---- The claim list --------------------------------------------------------
// 1 stand-in W13 (route-independent); 2 for k < D: W13(k), then W2(k - lag)
// main claims; 3 stand-in W2 main claims; 4 W2 of the last lag experts in
// single blocks. Positions are cumulative; decode walks the segments.
constexpr int kW13PerSlot = kPairs * kKc;
constexpr int kW2PerSlot = kNb2 / kNbW2;

__device__ __forceinline__ int list_size(int d) {
  const int tail = min(d, kLag);
  return (d + kStandIn) * kW13PerSlot + (d - tail + kStandIn) * kW2PerSlot +
         tail * kNb2;
}

__device__ Claim decode(int i, int d) {
  const int total = list_size(d);
  if (i >= total) return {kEnd, 0, 0, 0};
  auto w13 = [&](int slot, int j) {
    return Claim{kW13, slot, j / kKc, j % kKc};
  };
  auto w2 = [&](int slot, int j, int per) {
    return Claim{kW2, slot, j * per, per};
  };
  int n = kStandIn * kW13PerSlot;
  if (i < n) return w13(d + i / kW13PerSlot, i % kW13PerSlot);
  i -= n;
  const int tail = min(d, kLag);
  for (int k = 0; k < d; ++k) {
    if (i < kW13PerSlot) return w13(k, i);
    i -= kW13PerSlot;
    if (k >= kLag) {
      if (i < kW2PerSlot) return w2(k - kLag, i, kNbW2);
      i -= kW2PerSlot;
    }
  }
  n = kStandIn * kW2PerSlot;
  if (i < n) return w2(d + i / kW2PerSlot, i % kW2PerSlot, kNbW2);
  i -= n;
  return w2(d - tail + i / kNb2, i % kNb2, 1);
}

// ---- Shared state per CTA ---------------------------------------------------
struct alignas(16) Smem {
  uint64_t full[kRing], empty[kRing], posted[kRing];
  Claim desc[kRing];
  Union u;
  int experts[kMaxSlots];
  int num_union;
  // Finisher mailbox: jobs (kind << 16 | index), consumers push, warps 2-3
  // pop. Index for W13 = slot * kPairs + pair, for W2 = nb.
  int jobs[64];
  int job_head, job_tail, consumers_done;
};

template <int kPolicy>  // 0 dynamic counter, 1 static strided slice
struct Scheduler {
  int next_static;
  __device__ int first(Sync* s) {
    if (kPolicy == 0) return int(atomicAdd(&s->head, 1u));
    next_static = blockIdx.x;
    return next_static;
  }
  __device__ int next(Sync* s) {
    if (kPolicy == 0) return int(atomicAdd(&s->head, 1u));
    next_static += gridDim.x;
    return next_static;
  }
};

__device__ __forceinline__ const uint4* w13_base(const Params& p, int slot,
                                                 int d, const Smem& sm) {
  return slot < d ? p.w13 + size_t(sm.experts[slot]) * (kHidden / kSlabK) *
                                (p.n_pad / kFragRows) * 32
                  : p.sw13 + size_t(slot - d) * (kHidden / kSlabK) *
                                 (p.n_pad / kFragRows) * 32;
}

// ---- Producer: warp 0
// ---------------------------------------------------------
template <int kPolicy, int kAhead>
__device__ void producer(const Params& p, Smem& sm, uint8_t* ring) {
  const int lane = threadIdx.x & 31, d = sm.num_union;
  Scheduler<kPolicy> sched;
  int queue[kAhead + 1];
  if (lane == 0) {
    queue[0] = sched.first(p.sync);
#pragma unroll
    for (int a = 1; a <= kAhead; ++a) queue[a] = sched.next(p.sync);
  }
  const int n_blocks13 = p.n_pad / kFragRows, groups13 = kHidden / 32;
  const int groups2 = p.k_pad / 32, k_slabs2 = p.k_pad / kSlabK;
  for (int round = 0;; ++round) {
    const int s = round % kRing, parity = (round / kRing) & 1;
    if (round >= kRing) mbar_wait(&sm.empty[s], parity ^ 1);
    int cur = 0;
    if (lane == 0) {
      cur = queue[0];
#pragma unroll
      for (int a = 0; a < kAhead; ++a) queue[a] = queue[a + 1];
      queue[kAhead] = cur < list_size(d) ? sched.next(p.sync) : cur;
    }
    cur = __shfl_sync(0xffffffffu, cur, 0);
    const Claim c = decode(cur, d);
    if (lane == 0) sm.desc[s] = c;
    __syncwarp();
    uint8_t* slot = ring + s * kSlotBytes;
    if (c.kind == kEnd) {
      if (lane == 0) {
        post_bytes(&sm.full[s], 0);
        mbar_arrive(&sm.posted[s]);
      }
      loader_done(&sm.full[s], true);
      return;
    }
    if (c.kind == kW13) {
      if (lane == 0) {
        post_bytes(&sm.full[s], kW13Bytes);
        mbar_arrive(&sm.posted[s]);
      }
      __syncwarp();
      const uint4* base = w13_base(p, c.slot, d, sm);
      const uint2* sbase =
          c.slot < d
              ? p.s13 + size_t(sm.experts[c.slot]) * groups13 * p.n_pad / 8
              : p.ss13 + size_t(c.slot - d) * groups13 * p.n_pad / 8;
      const int g0 = c.b * kG13;
      // 2 blocks x 2 kG13 slabs of 512 B, then 2 x kG13 scale rows of 64 B.
      for (int j = lane; j < 2 * 2 * kG13 + 2 * kG13; j += 32) {
        if (j < 4 * kG13) {
          const int nbsel = j / (2 * kG13), slab = j % (2 * kG13);
          const int nb = c.a + nbsel * kPairs;
          copy_async(slot + j * 512,
                     base + (size_t(2 * g0 + slab) * n_blocks13 + nb) * 32, 512,
                     &sm.full[s]);
        } else {
          const int k = j - 4 * kG13, nbsel = k / kG13, g = k % kG13;
          const int nb = c.a + nbsel * kPairs;
          copy_async(slot + kW13Weights + k * 64,
                     sbase + (size_t(g0 + g) * p.n_pad + nb * kFragRows) / 8,
                     64, &sm.full[s]);
        }
      }
    } else {
      if (lane == 0) {
        post_bytes(&sm.full[s], kW2Bytes - (kNbW2 - c.b) * (kW2Weights / kNbW2 +
                                                            kW2Scales / kNbW2));
        mbar_arrive(&sm.posted[s]);
      }
      __syncwarp();
      const size_t e =
          c.slot < d ? size_t(sm.experts[c.slot]) : size_t(c.slot - d);
      const uint4* base =
          (c.slot < d ? p.w2 : p.sw2) + e * k_slabs2 * kNb2 * 32;
      const uint2* sbase =
          (c.slot < d ? p.s2 : p.ss2) + e * groups2 * kHidden / 8;
      const int per = 2 * kInterGroups;
      for (int j = lane; j < c.b * per + c.b * kInterGroups; j += 32) {
        if (j < c.b * per) {
          const int nbsel = j / per, slab = j % per;
          copy_async(slot + j * 512,
                     base + (size_t(slab) * kNb2 + c.a + nbsel) * 32, 512,
                     &sm.full[s]);
        } else {
          const int k = j - c.b * per, nbsel = k / kInterGroups,
                    g = k % kInterGroups;
          copy_async(
              slot + kW2Weights + k * 64,
              sbase + (size_t(g) * kHidden + (c.a + nbsel) * kFragRows) / 8, 64,
              &sm.full[s]);
        }
      }
    }
    loader_done(&sm.full[s], true);
  }
}

// ---- Activation loader: warp 1
// ------------------------------------------------
template <typename Id>
__device__ void stage_x(const Params& p) {
  const int job = blockIdx.x;  // CTAs 0..31: (token slot, x chunk)
  const int t = job / kXChunks, chunk = job % kXChunks;
  const bool valid = t < p.tokens;
  const __nv_bfloat16* row = p.x + size_t(t) * kHidden + chunk * kXChunk;
  const float inv_w =
      stage_token(p.xfrag + chunk * kXSteps * 2 * 32, kXSteps, t, valid,
                  [&](int k, float* v) { load_bf16x8(row + k, v); });
  if ((threadIdx.x & 31) == 0) {
    p.inv[t * kXChunks + chunk] = inv_w;
    __threadfence();
    if (atomicAdd(&p.sync->x_ready, 1u) == 31u && p.events)
      p.events[0] = gtimer();
  }
}

__device__ void act_loader(const Params& p, Smem& sm, uint8_t* ring,
                           unsigned long long* stamp_row) {
  const int lane = threadIdx.x & 31;
  bool x_seen = false;
  for (int round = 0;; ++round) {
    const int s = round % kRing, parity = (round / kRing) & 1;
    mbar_wait(&sm.posted[s], parity);
    const Claim c = sm.desc[s];
    if (c.kind == kEnd) {
      loader_done(&sm.full[s], false);
      return;
    }
    uint8_t* slot = ring + s * kSlotBytes;
    const unsigned* flag =
        c.kind == kW13 ? &p.sync->x_ready : &p.sync->h_ready[c.slot];
    const unsigned need = c.kind == kW13 ? 32u : unsigned(kPairs);
    if ((c.kind == kW2 && SI_PIPE_MUTANT != 1) || (c.kind == kW13 && !x_seen)) {
      if (lane == 0) {
        const unsigned long long t0 = stamp_row ? gtimer() : 0;
        while (ld_acquire(flag) < need) __nanosleep(64);
        if (stamp_row && round < kMaxStampClaims)
          stamp_row[4 * (1 + round) + 3] = gtimer() - t0;
      }
      __syncwarp();
      proxy_fence();
      x_seen |= c.kind == kW13;
    }
    if (c.kind == kW13) {
      const int k0 = c.b * kG13 * 32, chunk = k0 / kXChunk;
      const int step0 = (k0 % kXChunk) / kStepK;
      copy_act(slot + kW13Weights + kW13Scales,
               p.xfrag + (chunk * kXSteps + step0) * 2 * 32, kW13Act,
               &sm.full[s]);
    } else {
      copy_act(slot + kW2Weights + kW2Scales,
               p.hfrag + size_t(c.slot) * kInterGroups * 32, kW2Act,
               &sm.full[s]);
    }
    loader_done(&sm.full[s], false);
  }
}

// ---- Consumers: warps 4-11
// ------------------------------------------------------ Fragment-layout store
// of a 64-row x 8-token accumulator (stream.cu layout).
__device__ __forceinline__ void store_acc(float* p, const float (&acc)[4][4],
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

__device__ __forceinline__ void consumer_bar() {
  asm volatile("bar.sync 1, %0;" ::"n"(kConsumerThreads) : "memory");
}

__device__ void push_job(Smem& sm, int job) {
  const int at = atomicAdd(&sm.job_head, 1);
  volatile int* jobs = sm.jobs;
  jobs[at % 64] = job + 1;  // 0 = empty
}

__device__ void consumer(const Params& p, Smem& sm, uint8_t* ring,
                         unsigned long long* stamp_row) {
  const int warp = threadIdx.x / 32 - 4, lane = threadIdx.x & 31;
  const int tid = threadIdx.x - 128, d = sm.num_union;
  const int c4 = lane % 4;
  for (int round = 0;; ++round) {
    const int s = round % kRing, parity = (round / kRing) & 1;
    mbar_wait(&sm.full[s], parity);
    const Claim c = sm.desc[s];
    if (c.kind == kEnd) {
      if (stamp_row && tid == 0) stamp_row[3] = round;
      return;
    }
    if (stamp_row && tid == 0 && round < kMaxStampClaims) {
      stamp_row[4 * (1 + round) + 0] = (unsigned long long)c.kind << 56 |
                                       (unsigned long long)c.slot << 40 |
                                       (unsigned long long)c.a << 20 | c.b;
      stamp_row[4 * (1 + round) + 1] = gtimer();
    }
    uint8_t* slot = ring + s * kSlotBytes;
    const uint4* wv = reinterpret_cast<const uint4*>(slot);
    float acc[4][4] = {};
    const int nbs = c.kind == kW13 ? 2 : c.b;
    const int groups = c.kind == kW13 ? kG13 : kInterGroups;
    const int per_nb = kConsumerWarps / nbs, nbsel = warp / per_nb;
    const int wi = warp % per_nb;
    const int g_begin = wi * groups / per_nb,
              g_end = (wi + 1) * groups / per_nb;
    float f0 = 1.f, f1 = 1.f;
    if (c.kind == kW13) {
      const uint2* sc = reinterpret_cast<const uint2*>(slot + kW13Weights);
      const uint4* xs =
          reinterpret_cast<const uint4*>(slot + kW13Weights + kW13Scales);
      for (int g = g_begin; g < g_end; ++g) {
        float4 scf[2];
        e8m0x8_to_float(sc[(nbsel * kG13 + g) * 8 + lane / 4], scf);
        tile_group(acc, wv[(nbsel * 2 * kG13 + 2 * g) * 32 + lane],
                   wv[(nbsel * 2 * kG13 + 2 * g + 1) * 32 + lane],
                   x_slab(xs, 2 * g, lane), x_slab(xs, 2 * g + 1, lane), scf);
      }
      const int chunk = c.b * kG13 * 32 / kXChunk;
      f0 = 16384.f * p.inv[(2 * c4) * kXChunks + chunk];
      f1 = 16384.f * p.inv[(2 * c4 + 1) * kXChunks + chunk];
    } else {
      const uint2* sc = reinterpret_cast<const uint2*>(slot + kW2Weights);
      const uint4* hs =
          reinterpret_cast<const uint4*>(slot + kW2Weights + kW2Scales);
      for (int g = g_begin; g < g_end; ++g) {
        float4 scf[2];
        e8m0x8_to_float(sc[(nbsel * kInterGroups + g) * 8 + lane / 4], scf);
        const uint4 xv = hs[g * 32 + lane];
        tile_group(acc, wv[(nbsel * 2 * kInterGroups + 2 * g) * 32 + lane],
                   wv[(nbsel * 2 * kInterGroups + 2 * g + 1) * 32 + lane],
                   make_uint2(xv.x, xv.y), make_uint2(xv.z, xv.w), scf);
      }
      f0 = f1 = p.yscale;
    }
    // Every warp is done reading the slot; reuse it as reduction scratch.
    consumer_bar();
    float* scratch = reinterpret_cast<float*>(slot);
    store_acc(scratch + warp * kPartial, acc, f0, f1);
    consumer_bar();
    // Sum each block's warps in warp order into global (partial or y).
    for (int i = tid; i < nbs * kPartial; i += kConsumerThreads) {
      const int nb = i / kPartial, o = i % kPartial;
      float v = 0.f;
      for (int w = 0; w < per_nb; ++w)
        v += scratch[(nb * per_nb + w) * kPartial + o];
      if (c.kind == kW13)
        p.part13[((size_t(c.slot) * kPairs + c.a) * kKc + c.b) * 2 * kPartial +
                 nb * kPartial + o] = v;
      else
        p.ybuf[(size_t(c.slot) * kNb2 + c.a + nb) * kPartial + o] = v;
    }
    smem_proxy_fence();
    consumer_bar();
    if (tid == 0) {
      __threadfence();
      if (c.kind == kW13) {
        const int idx = c.slot * kPairs + c.a;
        if (atom_add_acq_rel(&p.sync->cnt13[idx], 1u) ==
            unsigned(kKc - 1 - (SI_PIPE_MUTANT == 3)))
          push_job(sm, idx);
      } else {
        for (int nb = c.a; nb < c.a + c.b; ++nb)
          if (atom_add_acq_rel(&p.sync->cnt2[nb], 1u) ==
              unsigned(d + kStandIn - 1))
            push_job(sm, 1 << 16 | nb);
      }
      mbar_arrive(&sm.empty[s]);
      if (stamp_row && round < kMaxStampClaims)
        stamp_row[4 * (1 + round) + 2] = gtimer();
    }
  }
}

// ---- Finishers: warps 2-3
// ---------------------------------------------------------
template <typename Id>
__device__ void finish_act(const Params& p, int idx) {
  const int lane = threadIdx.x & 31, slot = idx / kPairs, pair = idx % kPairs;
  const float* base =
      p.part13 + (size_t(slot) * kPairs + pair) * kKc * 2 * kPartial;
  __half2* h = reinterpret_cast<__half2*>(p.hfrag);
  if (SI_PIPE_MUTANT == 4 && lane == 0) atomicAdd(&p.sync->h_ready[slot], 1u);
  for (int t = 0; t < p.tokens; ++t) {
    const int off = t * kFragRows / 2 + lane;
    float2 gs = {0.f, 0.f}, us = {0.f, 0.f};
    for (int kc = 0; kc < kKc; ++kc) {
      const float2 a = __ldcg(
          reinterpret_cast<const float2*>(base + kc * 2 * kPartial) + off);
      const float2 b = __ldcg(
          reinterpret_cast<const float2*>(base + (kc * 2 + 1) * kPartial) +
          off);
      gs.x += a.x;
      gs.y += a.y;
      us.x += b.x;
      us.y += b.y;
    }
    auto act = [&](float gv, float uv) {
      const float gt = fminf(bf16_round(gv), p.limit);
      const float ut = fmaxf(-p.limit, fminf(bf16_round(uv), p.limit));
      return bf16_round(gt / (1.f + expf(-gt)) * ut) * p.hscale;
    };
    const int k = pair * kFragRows + 2 * lane, kk = k % 32, k16 = kk % 16;
    h[((size_t(slot) * kInterGroups + k / 32) * 32 + t * 4 + (k16 % 8) / 2) *
          4 +
      (kk / 16) * 2 + k16 / 8] =
        __floats2half2_rn(act(gs.x, us.x), act(gs.y, us.y));
  }
  __syncwarp();
  if (lane == 0 && SI_PIPE_MUTANT != 4) {
    __threadfence();
    if (atomicAdd(&p.sync->h_ready[slot], 1u) == unsigned(kPairs - 1) &&
        p.events)
      p.events[1 + slot] = gtimer();
  }
}

template <typename Id>
__device__ void finish_sum(const Params& p, const Smem& sm, int nb) {
  const int lane = threadIdx.x & 31, d = sm.num_union;
  const Id* ids = static_cast<const Id*>(p.topk_ids);
  const int off = lane;  // float2 index within a token row of 64
  for (int t = 0; t < p.tokens; ++t) {
    float2 sum = {0.f, 0.f};
    for (int k = 0; k < p.top_k; ++k) {
      const int r = union_rank(sm.u, int(ids[t * p.top_k + k]));
      const float2 v = __ldcg(
          reinterpret_cast<const float2*>(
              p.ybuf + (size_t(r) * kNb2 + nb) * kPartial + t * kFragRows) +
          off);
      const float w = p.topk_weights[t * p.top_k + k];
      sum.x += w * bf16_round(v.x);
      sum.y += w * bf16_round(v.y);
    }
    float2 sh = {0.f, 0.f};
    for (int j = 0; j < kStandIn; ++j) {
      const float2 v = __ldcg(
          reinterpret_cast<const float2*>(
              p.ybuf + (size_t(d + j) * kNb2 + nb) * kPartial + t * kFragRows) +
          off);
      sh.x += bf16_round(v.x);
      sh.y += bf16_round(v.y);
    }
    reinterpret_cast<__nv_bfloat162*>(p.out + size_t(t) * kHidden +
                                      nb * kFragRows)[lane] =
        __floats2bfloat162_rn(bf16_round(sum.x) + bf16_round(sh.x),
                              bf16_round(sum.y) + bf16_round(sh.y));
  }
  if (p.events) {
    __syncwarp();
    if (lane == 0) p.events[1 + kMaxQ + nb] = gtimer();
  }
}

template <typename Id>
__device__ void finisher(const Params& p, Smem& sm) {
  const int lane = threadIdx.x & 31;
  volatile int* jobs = sm.jobs;
  while (true) {
    int job = 0, at = -1;
    if (lane == 0) {
      // Claim the next mailbox entry; exit once consumers are done and empty.
      while (true) {
        const int tail = *(volatile int*)&sm.job_tail;
        if (tail < *(volatile int*)&sm.job_head) {
          if (atomicCAS(&sm.job_tail, tail, tail + 1) == tail) {
            at = tail;
            break;
          }
          continue;
        }
        if (*(volatile int*)&sm.consumers_done &&
            tail >= *(volatile int*)&sm.job_head)
          break;
        __nanosleep(64);
      }
      if (at >= 0) {
        while ((job = jobs[at % 64]) == 0) __nanosleep(32);
        jobs[at % 64] = 0;
      }
    }
    job = __shfl_sync(0xffffffffu, job, 0);
    if (job == 0) return;
    --job;
    __threadfence();
    if (job >> 16)
      finish_sum<Id>(p, sm, job & 0xFFFF);
    else
      finish_act<Id>(p, job);
  }
}

// ---- Kernel
// -------------------------------------------------------------------------
template <typename Id, int kPolicy, int kAhead, bool kStamp>
__global__ void __maxnreg__(152) moe_pipeline(const Params p) {
  extern __shared__ __align__(128) uint8_t dyn[];
  __shared__ Smem sm;
  const int warp = threadIdx.x / 32;
  unsigned long long* stamp_row =
      kStamp && p.stamps ? p.stamps + size_t(blockIdx.x) * kStampRow : nullptr;
  if (stamp_row && threadIdx.x == 0) {
    stamp_row[0] = gtimer();
    stamp_row[2] = smid();
  }
  if (threadIdx.x == 0) {
    for (int s = 0; s < kRing; ++s) {
      mbar_init(&sm.full[s], kFullCount);
      mbar_init(&sm.empty[s], 1);
      mbar_init(&sm.posted[s], 1);
    }
    sm.job_head = sm.job_tail = sm.consumers_done = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
  }
  for (int i = threadIdx.x; i < 64; i += kThreads) sm.jobs[i] = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  const Id* ids = static_cast<const Id*>(p.topk_ids);
  const int d = build_union(sm.u, ids, p.tokens * p.top_k, p.num_experts);
  for (int i = threadIdx.x; i < d; i += kThreads)
    sm.experts[i] = union_expert(sm.u, i);
  if (threadIdx.x == 0) sm.num_union = d;
  __syncthreads();

  if (warp < 4) {
    SI_SETMAXNREG(dec, 56);
    if (warp == 0) {
      if (kAhead == 1)
        producer<kPolicy, 1>(p, sm, dyn);
      else
        producer<kPolicy, 2>(p, sm, dyn);
    } else if (warp == 1) {
      if (blockIdx.x < kMaxTokens * kXChunks) stage_x<Id>(p);
      act_loader(p, sm, dyn, stamp_row);
    } else {
      finisher<Id>(p, sm);
    }
  } else {
    SI_SETMAXNREG(inc, 200);
    consumer(p, sm, dyn, stamp_row);
    consumer_bar();
    if (threadIdx.x == 128) *(volatile int*)&sm.consumers_done = 1;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    if (stamp_row) {
      stamp_row[1] = gtimer();
    }
    __threadfence();
    if (atomicAdd(&p.sync->done, 1u) == gridDim.x - 1) {
      // Last CTA out: every claim, finisher and event of this launch is done.
      Sync* s = p.sync;
      for (int i = 0; i < (d + kStandIn) * kPairs; ++i) s->cnt13[i] = 0;
      for (int i = 0; i < d + kStandIn; ++i) s->h_ready[i] = 0;
      if (SI_PIPE_MUTANT != 2)
        for (int i = 0; i < kNb2; ++i) s->cnt2[i] = 0;
      s->head = 0;
      s->x_ready = 0;
      __threadfence();
      s->done = 0;
    }
  }
}

// ---- Host
// -------------------------------------------------------------------------------
int ring_bytes() { return kRingBytes; }

int64_t stamp_words(int64_t grid) { return grid * kStampRow + kEventStamps; }

int64_t sync_bytes() { return sizeof(Sync); }

int64_t scratch_bytes() {
  return int64_t(kXChunks) * kXSteps * 2 * 32 * 16 + kMaxTokens * kXChunks * 4 +
         int64_t(kMaxQ) * kPairs * kKc * 2 * kPartial * 4 +
         int64_t(kMaxQ) * kInterGroups * 32 * 16 +
         int64_t(kMaxQ) * kNb2 * kPartial * 4;
}

template <typename Id, int kPolicy, int kAhead, bool kStamp>
void launch_one(const Params& prm, int grid, cudaStream_t stream, bool pdl) {
  auto* k = moe_pipeline<Id, kPolicy, kAhead, kStamp>;
  C10_CUDA_CHECK(cudaFuncSetAttribute(
      k, cudaFuncAttributeMaxDynamicSharedMemorySize, kRingBytes));
  C10_CUDA_CHECK(
      cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout,
                           cudaSharedmemCarveoutMaxShared));
  cudaLaunchConfig_t c = {};
  c.gridDim = dim3(grid);
  c.blockDim = dim3(kThreads);
  c.dynamicSmemBytes = kRingBytes;
  c.stream = stream;
  cudaLaunchAttribute attr;
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  if (pdl) {
    c.attrs = &attr;
    c.numAttrs = 1;
  }
  C10_CUDA_CHECK(cudaLaunchKernelEx(&c, k, prm));
}

void forward(torch::Tensor x, torch::Tensor topk_weights,
             torch::Tensor topk_ids, torch::Tensor w13, torch::Tensor s13,
             torch::Tensor w2, torch::Tensor s2, torch::Tensor sw13,
             torch::Tensor ss13, torch::Tensor sw2, torch::Tensor ss2,
             torch::Tensor scratch, torch::Tensor sync, torch::Tensor out,
             torch::Tensor stamps, int64_t num_experts, double limit,
             int64_t grid, int64_t policy, int64_t ahead, bool pdl) {
  const int tokens = x.size(0), top_k = topk_ids.size(1);
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 &&
              out.scalar_type() == at::kBFloat16);
  TORCH_CHECK(x.size(1) == kHidden && tokens >= 1 && tokens <= 6,
              "built for hidden 5120 and <= 6 tokens");
  TORCH_CHECK(top_k >= 1 && top_k <= kMaxTopK && tokens * top_k <= kMaxSlots);
  TORCH_CHECK(topk_weights.scalar_type() == at::kFloat);
  TORCH_CHECK(num_experts <= kMaxExperts);
  TORCH_CHECK(w13.size(1) * kSlabK == kHidden && s13.size(1) * 32 == kHidden);
  const int n_pad = s13.size(2), k_pad = s2.size(1) * 32;
  TORCH_CHECK(n_pad >= 2 * kInter && n_pad % kFragRows == 0 && k_pad >= kInter);
  TORCH_CHECK(sw13.size(0) == kStandIn && sw2.size(0) == kStandIn);
  TORCH_CHECK(sync.numel() * sync.element_size() >= int64_t(sizeof(Sync)));
  const int64_t xfrag = int64_t(kXChunks) * kXSteps * 2 * 32 * 16;
  const int64_t inv = kMaxTokens * kXChunks * 4;
  const int64_t part = int64_t(kMaxQ) * kPairs * kKc * 2 * kPartial * 4;
  const int64_t hf = int64_t(kMaxQ) * kInterGroups * 32 * 16;
  const int64_t yb = int64_t(kMaxQ) * kNb2 * kPartial * 4;
  TORCH_CHECK(scratch.numel() * scratch.element_size() >=
              xfrag + inv + part + hf + yb);
  uint8_t* base = static_cast<uint8_t*>(scratch.data_ptr());
  Params prm;
  prm.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  prm.topk_ids = topk_ids.data_ptr();
  prm.topk_weights = topk_weights.data_ptr<float>();
  prm.ids64 = topk_ids.scalar_type() == at::kLong;
  prm.tokens = tokens;
  prm.top_k = top_k;
  prm.num_experts = num_experts;
  prm.w13 = reinterpret_cast<const uint4*>(w13.data_ptr());
  prm.s13 = reinterpret_cast<const uint2*>(s13.data_ptr());
  prm.w2 = reinterpret_cast<const uint4*>(w2.data_ptr());
  prm.s2 = reinterpret_cast<const uint2*>(s2.data_ptr());
  prm.sw13 = reinterpret_cast<const uint4*>(sw13.data_ptr());
  prm.ss13 = reinterpret_cast<const uint2*>(ss13.data_ptr());
  prm.sw2 = reinterpret_cast<const uint4*>(sw2.data_ptr());
  prm.ss2 = reinterpret_cast<const uint2*>(ss2.data_ptr());
  prm.n_pad = n_pad;
  prm.k_pad = k_pad;
  prm.xfrag = reinterpret_cast<uint4*>(base);
  prm.inv = reinterpret_cast<float*>(base + xfrag);
  prm.part13 = reinterpret_cast<float*>(base + xfrag + inv);
  prm.hfrag = reinterpret_cast<uint4*>(base + xfrag + inv + part);
  prm.ybuf = reinterpret_cast<float*>(base + xfrag + inv + part + hf);
  prm.sync = reinterpret_cast<Sync*>(sync.data_ptr());
  prm.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  prm.limit = float(limit);
  prm.hscale = std::ldexp(
      1.f, 14 - int(std::ceil(std::log2(std::max(1.0, limit * limit)))));
  prm.yscale = 16384.f / prm.hscale;
  prm.stamps = nullptr;
  prm.events = nullptr;
  if (stamps.numel()) {
    TORCH_CHECK(stamps.scalar_type() == at::kLong && stamps.is_contiguous() &&
                    stamps.numel() >= stamp_words(grid),
                "stamps: int64, stamp_words(grid) long");
    prm.stamps = reinterpret_cast<unsigned long long*>(stamps.data_ptr());
    prm.events = prm.stamps + grid * kStampRow;
  }
  TORCH_CHECK(grid >= kMaxTokens * kXChunks, "x staging needs 32 CTAs");
  const c10::cuda::CUDAGuard guard(x.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  const bool stamp = prm.stamps != nullptr;
  TORCH_CHECK(policy == 0 || policy == 1, "policy: 0 dynamic, 1 static");
  TORCH_CHECK(ahead == 1 || (ahead == 2 && policy == 0),
              "claim-ahead 1 or 2 (dynamic)");
  auto go = [&](auto id_tag) {
    using Id = decltype(id_tag);
    if (stamp) {
      if (policy == 1)
        return launch_one<Id, 1, 1, true>(prm, grid, stream, pdl);
      if (ahead == 2) return launch_one<Id, 0, 2, true>(prm, grid, stream, pdl);
      return launch_one<Id, 0, 1, true>(prm, grid, stream, pdl);
    }
    if (policy == 1) return launch_one<Id, 1, 1, false>(prm, grid, stream, pdl);
    if (ahead == 2) return launch_one<Id, 0, 2, false>(prm, grid, stream, pdl);
    return launch_one<Id, 0, 1, false>(prm, grid, stream, pdl);
  };
  if (prm.ids64)
    go(int64_t{});
  else
    go(int{});
}

template <typename K>
std::vector<int64_t> resources_of(K* k, int threads, int dyn) {
  cudaFuncAttributes a;
  C10_CUDA_CHECK(cudaFuncGetAttributes(&a, k));
  if (dyn)
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        k, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn));
  int n = 0;
  C10_CUDA_CHECK(
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, k, threads, dyn));
  return {a.numRegs, int64_t(a.sharedSizeBytes), dyn, int64_t(a.localSizeBytes),
          n};
}

// [numRegs, static smem, dynamic smem, local bytes, CTAs/SM] of the int32-id
// instantiation a launch with these arguments uses.
std::vector<int64_t> resources(int64_t policy, int64_t ahead, bool stamp) {
  auto pick = [&](auto s) {
    constexpr bool kS = decltype(s)::value;
    if (policy == 1)
      return resources_of(moe_pipeline<int, 1, 1, kS>, kThreads, kRingBytes);
    if (ahead == 2)
      return resources_of(moe_pipeline<int, 0, 2, kS>, kThreads, kRingBytes);
    return resources_of(moe_pipeline<int, 0, 1, kS>, kThreads, kRingBytes);
  };
  return stamp ? pick(std::true_type{}) : pick(std::false_type{});
}

// ---- R1 probe: resource twin of mhc_pre_big_fuse (6 x 96 threads, 56
// registers, 96 B static shared, default carveout). Each CTA stamps {start,
// end, smid, checksum} on globaltimer and spins for spin_ns.
constexpr int kProbeThreads = 96, kProbeLive = 48;

__global__ void __maxnreg__(56)
    r1_probe_kernel(unsigned long long* stamps, long long spin_ns) {
  __shared__ unsigned long long box[12];
  const unsigned long long t0 = gtimer();
  float v[kProbeLive];
#pragma unroll
  for (int i = 0; i < kProbeLive; ++i) v[i] = threadIdx.x + i;
  unsigned long long now = t0;
  while (now - t0 < (unsigned long long)spin_ns) {
#pragma unroll
    for (int i = 0; i < kProbeLive; ++i)
      v[i] = fmaf(v[i], 0.999f, v[(i + 7) % kProbeLive]);
    now = gtimer();
  }
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < kProbeLive; ++i) sum += v[i];
  if (threadIdx.x < 12) box[threadIdx.x] = __float_as_uint(sum);
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned long long* row = stamps + blockIdx.x * 4;
    row[0] = t0;
    row[1] = gtimer();
    row[2] = smid();
    row[3] = box[0] ^ box[11];
  }
}

void r1_probe(torch::Tensor stamps, int64_t ctas, int64_t spin_ns) {
  TORCH_CHECK(stamps.scalar_type() == at::kLong && stamps.numel() >= 4 * ctas);
  const c10::cuda::CUDAGuard guard(stamps.device());
  r1_probe_kernel<<<ctas, kProbeThreads, 0,
                    c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<unsigned long long*>(stamps.data_ptr()), spin_ns);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// P0 route producer: copies one layer's recorded routes into the buffers the
// MoE launch reads, standing in for the router's top-k under one kernel name.
__global__ void route_producer(const int* src_ids, const float* src_w, int* ids,
                               float* w, int n) {
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    ids[i] = src_ids[i];
    w[i] = src_w[i];
  }
}

void route_copy(torch::Tensor src_ids, torch::Tensor src_w, torch::Tensor ids,
                torch::Tensor w) {
  TORCH_CHECK(
      src_ids.scalar_type() == at::kInt && ids.scalar_type() == at::kInt &&
      src_w.scalar_type() == at::kFloat && w.scalar_type() == at::kFloat);
  const int n = ids.numel();
  TORCH_CHECK(src_ids.numel() == n && src_w.numel() == n && w.numel() == n);
  const c10::cuda::CUDAGuard guard(ids.device());
  route_producer<<<1, 64, 0, c10::cuda::getCurrentCUDAStream()>>>(
      src_ids.data_ptr<int>(), src_w.data_ptr<float>(), ids.data_ptr<int>(),
      w.data_ptr<float>(), n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// P0 router stand-in (record 6 addendum, fixture ruling (b)): a few small
// CTAs on the main stream between the layer fork and the route producer,
// spinning so routes are ready about 9.15 us after the fork as in serving.
// The spin is read from device memory so captured graphs can be retuned.
__global__ void router_proxy(const long long* spin_ns) {
  const unsigned long long t0 = gtimer();
  const unsigned long long spin = (unsigned long long)*spin_ns;
  while (gtimer() - t0 < spin) __nanosleep(100);
}

void router_spin(int64_t ctas, torch::Tensor spin_ns) {
  TORCH_CHECK(ctas >= 1 && ctas <= 6, "router stand-in: <= 6 CTAs");
  TORCH_CHECK(spin_ns.scalar_type() == at::kLong && spin_ns.numel() == 1);
  const c10::cuda::CUDAGuard guard(spin_ns.device());
  router_proxy<<<ctas, 32, 0, c10::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const long long*>(spin_ns.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::vector<int64_t> probe_resources() {
  return resources_of(r1_probe_kernel, kProbeThreads, 0);
}

}  // namespace superinfer::moe_gemm::pipe

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("forward", &superinfer::moe_gemm::pipe::forward);
  m.def("resources", &superinfer::moe_gemm::pipe::resources);
  m.def("r1_probe", &superinfer::moe_gemm::pipe::r1_probe);
  m.def("route_copy", &superinfer::moe_gemm::pipe::route_copy);
  m.def("router_spin", &superinfer::moe_gemm::pipe::router_spin);
  m.def("probe_resources", &superinfer::moe_gemm::pipe::probe_resources);
  m.def("stamp_words", &superinfer::moe_gemm::pipe::stamp_words);
  m.def("ring_bytes", &superinfer::moe_gemm::pipe::ring_bytes);
  m.def("sync_bytes", &superinfer::moe_gemm::pipe::sync_bytes);
  m.def("scratch_bytes", &superinfer::moe_gemm::pipe::scratch_bytes);
  m.def("stand_in", [] { return superinfer::moe_gemm::pipe::kStandIn; });
}
