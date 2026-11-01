// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Back half of a DeepSeek V4.1 attention layer at decode (DESIGN.md §4.5
// step 1) in one persistent launch, one CTA an SM:
//   A   sparse MLA, a task per (token, 64-key chunk) over the SWA window and
//       the compressed top-k, both from 584 B fp8_ds_mla records;
//   A2  a task per (token, head): split combine with the attention sink,
//       bf16 round, inverse GPT-J RoPE, bf16 round;
//   B   wo_a, a task per 16 rows, -> bf16 z;
//   C   wo_b, tiles of 16 rows, -> the bf16 TP partial;
//       both W8A16 as Humming runs MXFP8 below SM120: FP8 weights dequantized
//       in registers, bf16 mma against the bf16 activation, fp32 sums.
// Stages hand off through device-scope counters (release / acquire); the last
// CTA to finish resets them, so the launch is CUDA-graph safe. Weights are
// repacked once (back_half.py) into per-tile blobs in mma fragment order: on
// SM90 each CTA bulk-copies its wo_a tile into shared memory and prefetches
// its wo_b tiles into L2 after its MLA tasks (issued at launch, those
// copies slow the MLA's dependent index loads), copied in once its wo_a is
// done; other GPUs read them from global (correctness only).

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <torch/extension.h>

namespace attn_back_half {

using bf16 = __nv_bfloat16;

constexpr int kHeads = 16, kDim = 512, kNope = 448, kHalfRope = 32;
constexpr int kRecData = 576, kRecScales = 8;
constexpr int kKeys = 64;
constexpr int kMaxT = 8, kMaxChunks = 16;
constexpr int kThreads = 256, kWarps = kThreads / 32;
constexpr int kGroupWidth = 4096, kZ = 2048, kHidden = 5120;
constexpr int kWaTiles = kZ / 16, kWbTiles = kHidden / 16;
constexpr int kWaTileBytes = 16 * kGroupWidth + 16 * (kGroupWidth / 32);
constexpr int kWbTileBytes = 16 * kZ + 16 * (kZ / 32);
constexpr int kWbBatch = 3;
constexpr int kQLora = 1280, kQkv = kQLora + kDim;
constexpr int kF1Tiles = kQkv / 16, kQbTiles = kHeads * kDim / 16;
constexpr int kF1TileBytes = 16 * kHidden + 16 * (kHidden / 32);
constexpr int kQbTileBytes = 16 * kQLora + 16 * (kQLora / 32);
constexpr int kQbBatch = 4;
constexpr float kLog2e = 1.4426950408889634f;
// mHC coefficients (DSV4.1, hc 4): the residual [T][4 * 5120] times fn
// [24][20480], in kSSplits column splits; the config's epsilons and Sinkhorn
// passes.
constexpr int kHc = 4, kMix = kHc * (kHc + 2), kSCols = kHc * kHidden;
constexpr int kSSplits = 16, kSSplitCols = kSCols / kSSplits;
constexpr float kRmsEps = 1e-20f, kHcEps = 1e-6f, kPostMult = 2.f;
constexpr int kSinkhorn = 20;

constexpr int kQStride = kDim + 8;
constexpr int kPStride = kKeys + 8;
constexpr int kOStride = kGroupWidth + 8;
constexpr int kZStride = kZ + 8;
constexpr int kXStride = kHidden + 8;
constexpr int kQrStride = kQLora + 8;

constexpr int kProfPoints = 17;

enum {
  kCntA = 0,
  kCntA2 = kMaxT,
  kCntB = kMaxT + 2,
  kCntDone = kMaxT + 3,
  kCntF1 = kMaxT + 4,
  kCntQ = kMaxT + 5,
  kCntKV = kMaxT + 6,
  kCntS = kMaxT + 7,
  kNumCounters = 16
};

#ifdef BH_FRONT_VARIANTS
template <bool kStage, bool kVar = false>
#else
template <bool kStage>
#endif
struct Layout {
  static constexpr int kWa = 0;
  static constexpr int kU = kStage ? kWaTileBytes : 0;
  // A view
  static constexpr int kQ = 0;
  static constexpr int kK = kQ + kHeads * kQStride * 2;
  static constexpr int kP = kK + kKeys * kQStride * 2;
  static constexpr int kRed = kP + kHeads * kPStride * 2;
  static constexpr int kKeyBlk = kRed + 2 * kWarps * kHeads * 4;
  static constexpr int kKeyOff = kKeyBlk + kKeys * 4;
  static constexpr int kAEnd = kKeyOff + kKeys * 4;
  // B view
  static constexpr int kO = 0;
  static constexpr int kRedB = kO + kMaxT * kOStride * 2;
  static constexpr int kBEnd = kRedB + kWarps * 32 * 16;
  // C view
  static constexpr int kWb = 0;
  static constexpr int kZAct = kStage ? kWbBatch * kWbTileBytes : 0;
  static constexpr int kRedC = kZAct + kMaxT * kZStride * 2;
  static constexpr int kCEnd = kRedC + kWarps * 32 * 16;
  static constexpr int kUSize = kAEnd > kBEnd ? (kAEnd > kCEnd ? kAEnd : kCEnd)
                                              : (kBEnd > kCEnd ? kBEnd : kCEnd);
#ifdef BH_FRONT_VARIANTS
  // G1 staging (kVar): raw K records, the 16 B holding each key's scale
  // byte group, key block / offset; after the front-half views, so only
  // stage C's buffers (written after the MLA tasks) overlap it.
  static constexpr int kGRec = (kStage ? kF1TileBytes : 0) +
                               kMaxT * (kHidden + 8) * 2 + kWarps * 32 * 16;
  static constexpr int kGSc = kGRec + kKeys * kRecData;
  static constexpr int kGBlk = kGSc + kKeys * 16;
  static constexpr int kGOff = kGBlk + kKeys * 4;
  static constexpr int kGEnd = kGOff + kKeys * 4;
  static constexpr int kBar0 = kU + ((kUSize + 15) / 16) * 16;
  static constexpr int kBar = kVar && kStage && kGEnd > kBar0
                                  ? ((kGEnd + 15) / 16) * 16
                                  : kBar0;
  static constexpr int kTotal = kBar + (kVar ? 48 : 32);
  static_assert(kTotal <= 232448);
#else
  static constexpr int kBar = kU + ((kUSize + 15) / 16) * 16;
  static constexpr int kTotal = kBar + 32;
#endif
  // Front half, from offset 0 (before any wo_a copy): fused_wqa_wkv view
  static constexpr int kF1W = 0;
  static constexpr int kX = kStage ? kF1TileBytes : 0;
  static constexpr int kRedF = kX + kMaxT * kXStride * 2;
  static constexpr int kFEnd = kRedF + kWarps * 32 * 16;
  // wq_b view
  static constexpr int kQbW = 0;
  static constexpr int kQr = kStage ? kQbBatch * kQbTileBytes : 0;
  static constexpr int kRedQ = kQr + kMaxT * kQrStride * 2;
  static constexpr int kQEnd = kRedQ + kWarps * 32 * 16;
  static_assert(kFEnd <= kBar && kQEnd <= kBar);
#ifdef BH_FRONT_VARIANTS
  static_assert(!kVar || kFEnd <= kGRec);
#endif
  // mHC coefficient task, before any front-half copy: its fn columns (fp32,
  // SM90 only; other GPUs read them from global) and x columns (bf16).
  static constexpr int kSFn = 0;
  static constexpr int kSX = kStage ? kMix * kSSplitCols * 4 : 0;
  static_assert(kSX + kMaxT * kSSplitCols * 2 <= kBar);
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
  #define BH_STAGE 0
#else
  #define BH_STAGE 1
#endif

struct Params {
  const bf16* q;
  int64_t q_st, q_sh;
  const uint8_t* swa;
  int64_t swa_bs;
  int swa_page;
  const int* swa_idx;
  int64_t swa_idx_st;
  const int* swa_len;
  int swa_width;
  const uint8_t* cmp;
  int64_t cmp_bs;
  int cmp_page;
  const int* topk;
  int64_t topk_st;
  int topk_k;
  const int* tok2req;
  const int* bt;
  int64_t bt_st;
  const bool* valid;
  const float* sink;
  float scale_log2;
  const int64_t* pos;
  const float* cs;
  int64_t cs_st;
  const uint8_t* wa;
  const uint8_t* wb;
  float* ws_o;
  float* ws_ml;
  bf16* ws_orot;
  bf16* ws_z;
  int* cnt;
  bf16* out;
  int T, nsw, ncmp;
  // Optional timeline: [CTA][kProfPoints][globaltimer ns, clock64].
  uint64_t* prof;
  // Experiment: issue the weight copies at kernel start, before the MLA.
  int early_weights;
  // Front half (x != nullptr): fused_wqa_wkv, q / kv RMSNorm, wq_b, the SWA
  // insert; the MLA then reads q from ws_q and applies its RoPE.
  const bf16* x;
  int64_t x_st;
  const uint8_t* wqkv;
  const uint8_t* wqb;
  const bf16* q_norm_w;
  const bf16* kv_norm_w;
  float eps;
  uint8_t* swa_w;
  const int64_t* slot;
  bf16* ws_qkv;
  bf16* ws_q;
  int rope_q;
  // With the front half, optionally the next sublayer's mHC coefficients
  // (s_x != nullptr): residual s_x, fn, hc_scale, hc_base -> post, comb, pre.
  const bf16* s_x;
  const float* s_fn;
  const float* s_scale;
  const float* s_base;
  float* s_post;
  float* s_comb;
  float* s_pre;
  float* ws_s;
#if defined(BH_FRONT_VARIANTS) || defined(BH_TAIL_ONLY)
  // Measurement (si-attn/front-g1, back_half_kernel<true> only): bits
  // 1 = each MLA CTA's first task gathers its K records at launch (G1),
  // 2 = the SWA insert and wq_b tiles off the mHC CTAs (T1), 4 = the F1 copy
  // before the key resolve (I1), 8 = G1 without re-loading this step's SWA
  // slots (mutant). prof_tail[CTA] = (ns, clock64) after the done counter.
  int front_variant;
  uint64_t* prof_tail;
  uint8_t* gather_scratch;  // SM89 functional check; SM90 uses shared memory.
#endif
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], uint32_t addr) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
      : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
      : "r"(addr));
}

__device__ __forceinline__ void ldsm_x2(uint32_t (&r)[2], uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(addr));
}

__device__ __forceinline__ void mma_bf16(float (&c)[4], const uint32_t (&a)[4],
                                         uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.s32 %0, [%1];"
               : "=r"(v)
               : "l"(p)
               : "memory");
  return v;
}

__device__ __forceinline__ void red_release(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v)
               : "memory");
}

// Thread 0 spins, then the CTA proceeds; callers read the produced data with
// L1-bypassing loads.
__device__ __forceinline__ void wait_count(const int* p, int target) {
  if (threadIdx.x == 0)
    while (ld_acquire(p) < target) __nanosleep(64);
  __syncthreads();
}

__device__ __forceinline__ void signal(int* p, int v = 1) {
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    red_release(p, v);
  }
}

__device__ __forceinline__ void mark(const Params& p, int point) {
  if (p.prof == nullptr || threadIdx.x != 0) return;
  uint64_t ns;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
  uint64_t* slot = p.prof + (int64_t(blockIdx.x) * kProfPoints + point) * 2;
  slot[0] = ns;
  slot[1] = clock64();
}

__device__ __forceinline__ void mbar_init(uint64_t* bar) {
#if BH_STAGE
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(smem_u32(bar)));
#endif
}

__device__ __forceinline__ void mbar_expect(uint64_t* bar, int bytes) {
#if BH_STAGE
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(
                   smem_u32(bar)),
               "r"(bytes)
               : "memory");
#endif
}

__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, int bytes,
                                         uint64_t* bar) {
#if BH_STAGE
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
      "[%0], [%1], %2, [%3];" ::"r"(smem_u32(dst)),
      "l"(src), "r"(bytes), "r"(smem_u32(bar))
      : "memory");
#endif
}

__device__ __forceinline__ void mbar_wait(uint64_t* bar, int parity) {
#if BH_STAGE
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "W: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
      "@!p bra W;\n"
      "}\n" ::"r"(smem_u32(bar)),
      "r"(parity)
      : "memory");
#endif
}

__device__ __forceinline__ void prefetch_l2(const void* src, int bytes) {
#if BH_STAGE
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src),
               "r"(bytes)
               : "memory");
#endif
}

// Shared memory about to be overwritten by the async proxy.
__device__ __forceinline__ void fence_proxy_async() {
#if BH_STAGE
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
}

__device__ __forceinline__ float e8m0_to_float(uint8_t e) {
  return e == 0 ? __uint_as_float(0x00400000u)
                : __uint_as_float(uint32_t(e) << 23);
}

__device__ __forceinline__ uint32_t e4m3x2_to_bf16x2(uint32_t v16) {
  __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(
      static_cast<__nv_fp8x2_storage_t>(v16 & 0xFFFFu), __NV_E4M3);
  float2 f = __half22float2(*reinterpret_cast<__half2*>(&h));
  __nv_bfloat162 b = __float22bfloat162_rn(f);
  return *reinterpret_cast<uint32_t*>(&b);
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  __nv_bfloat162 b = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&b);
}

// Loads through L2 of data other CTAs of this launch wrote. Volatile with a
// memory clobber: __ldcg is an asm the compiler may hoist above the
// wait_count that orders it after the writes.
__device__ __forceinline__ uint4 ld_cg_v4(const void* p) {
  uint4 v;
  asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p)
               : "memory");
  return v;
}

__device__ __forceinline__ float2 ld_cg_f2(const void* p) {
  float2 v;
  asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];"
               : "=f"(v.x), "=f"(v.y)
               : "l"(p)
               : "memory");
  return v;
}

__device__ __forceinline__ float ld_cg_f32(const void* p) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ float2 ld_cg_bf16x2(const void* p) {
  uint32_t v;
  asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v));
}

__device__ __forceinline__ uint8_t ld_cg_u8(const void* p) {
  uint16_t v;
  asm volatile("ld.global.cg.u8 %0, [%1];" : "=h"(v) : "l"(p) : "memory");
  return uint8_t(v);
}

// 16 B global -> shared through L2 (coherent with other CTAs' writes).
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_u32(dst)),
               "l"(src)
               : "memory");
}

__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_all;" ::: "memory");
}

// ---------------------------------------------------------------- stage A
// Key (block, offset) of thread tid < 64 for task (t, c), from the step's
// indices only, so the front half's CTAs resolve it at launch.
//
// FlashMLA's rule: a key is live iff its index is not -1 and its position
// is below the row's length; the compressed length counts the live local
// indices (compute_global_topk_indices_and_lens), 0 on padding tokens.
__device__ void mla_keys(const Params& p, int t, int c, int& blk, int& off) {
  const int tid = threadIdx.x;
  const bool cmp = c >= p.nsw;
  int count = 0;
  if (cmp) {
    for (int i0 = 0; i0 < p.topk_k; i0 += kThreads) {
      int i = i0 + tid;
      count +=
          __syncthreads_count(i < p.topk_k && p.topk[t * p.topk_st + i] >= 0);
    }
    if (!p.valid[t]) count = 0;
  }
  blk = -1;
  off = 0;
  if (tid < kKeys) {
    if (!cmp) {
      int i = c * kKeys + tid;
      if (i < p.swa_width && i < p.swa_len[t]) {
        int idx = p.swa_idx[t * p.swa_idx_st + i];
        if (idx != -1) {
          blk = int(uint32_t(idx) / uint32_t(p.swa_page));
          off = int(uint32_t(idx) % uint32_t(p.swa_page));
        }
      }
    } else {
      int i = (c - p.nsw) * kKeys + tid;
      if (i < p.topk_k && i < count) {
        int local = p.topk[t * p.topk_st + i];
        if (local >= 0) {
          blk = p.bt[p.tok2req[t] * p.bt_st + local / p.cmp_page];
          off = local % p.cmp_page;
        }
      }
    }
  }
}

#ifdef BH_FRONT_VARIANTS
// Only the first MLA task per CTA is staged; later tasks use the normal gather.
template <bool kStage, bool kVar>
__device__ void gather_early(const Params& p, uint8_t* dst, uint64_t* bar,
                             int c, int blk, int off) {
  using L = Layout<kStage, kVar>;
  const int tid = threadIdx.x;
  const bool live = tid < kKeys && blk >= 0;
  const int count = __syncthreads_count(live);
  if constexpr (kStage) {
    if (tid == 0) mbar_expect(bar, count * (kRecData + 16));
    __syncthreads();
  }
  if (live) {
    const bool cmp = c >= p.nsw;
    const int page = cmp ? p.cmp_page : p.swa_page;
    const uint8_t* base =
        (cmp ? p.cmp : p.swa) + int64_t(blk) * (cmp ? p.cmp_bs : p.swa_bs);
    uint8_t* rec = dst + tid * kRecData;
    uint8_t* sc = dst + L::kGSc - L::kGRec + tid * 16;
    const uint8_t* src = base + off * kRecData;
    const uint8_t* scales = base + page * kRecData + (off & ~1) * kRecScales;
    if constexpr (kStage) {
      bulk_g2s(rec, src, kRecData, bar);
      bulk_g2s(sc, scales, 16, bar);
    } else {
      for (int i = 0; i < kRecData; i += 16)
        *reinterpret_cast<uint4*>(rec + i) = ld_cg_v4(src + i);
      *reinterpret_cast<uint4*>(sc) = ld_cg_v4(scales);
    }
  }
  if constexpr (!kStage) __syncthreads();
}

#endif
// With the front half, the K gather waits for this step's SWA record and
// runs before the wait for Q.
#ifdef BH_FRONT_VARIANTS
template <bool kStage, bool kVar = false>
#else
template <bool kStage>
#endif
__device__ void mla_task(const Params& p, uint8_t* sU, int t, int c,
#ifdef BH_FRONT_VARIANTS
                         int key_blk, int key_off, uint8_t* staged = nullptr,
                         uint64_t* gather_bar = nullptr) {
  using L = Layout<kStage, kVar>;
#else
                         int key_blk, int key_off) {
  using L = Layout<kStage>;
#endif
  bf16* sQ = reinterpret_cast<bf16*>(sU + L::kQ);
  bf16* sK = reinterpret_cast<bf16*>(sU + L::kK);
  bf16* sP = reinterpret_cast<bf16*>(sU + L::kP);
  float* sMax = reinterpret_cast<float*>(sU + L::kRed);
  float* sSum = sMax + kWarps * kHeads;
  int* sBlk = reinterpret_cast<int*>(sU + L::kKeyBlk);
  int* sOff = reinterpret_cast<int*>(sU + L::kKeyOff);
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const bool cmp = c >= p.nsw;

  if (tid < kKeys) {
    sBlk[tid] = key_blk;
    sOff[tid] = key_off;
  }
  mark(p, 9);
  const bf16* q = p.q + t * p.q_st;
  auto load_q = [&] {
    for (int i = tid; i < kHeads * kDim / 8; i += kThreads) {
      int h = i / (kDim / 8), ch = i % (kDim / 8);
      cp_async16(sQ + h * kQStride + ch * 8, q + h * p.q_sh + ch * 8);
    }
  };
  if (p.x)
    wait_count(p.cnt + kCntKV, 1);
  else
    load_q();
  __syncthreads();

#ifdef BH_FRONT_VARIANTS
  if constexpr (kVar && kStage) {
    if (staged) mbar_wait(gather_bar, 0);
  }
#endif
  const uint8_t* cache = cmp ? p.cmp : p.swa;
  const int64_t bs = cmp ? p.cmp_bs : p.swa_bs;
  const int page = cmp ? p.cmp_page : p.swa_page;
  // All of a thread's record loads are issued before any is converted.
  constexpr int kChunks = kRecData / 16;  // 28 NoPE + 8 RoPE
  constexpr int kPer = kKeys * kChunks / kThreads;
  static_assert(kKeys * kChunks % kThreads == 0);
  uint4 v[kPer];
  uint8_t e[kPer];
#pragma unroll
  for (int r = 0; r < kPer; ++r) {
    const int i = tid + r * kThreads, j = i / kChunks, ch = i % kChunks,
              blk = sBlk[j];
    v[r] = make_uint4(0, 0, 0, 0);
    e[r] = 0;
    if (blk >= 0) {
      const uint8_t* block = cache + int64_t(blk) * bs;
      const int col =
          ch < kNope / 16 ? ch * 16 : kNope + (ch - kNope / 16) * 16;
      // Through L2: with the front half, this launch wrote the SWA record.
#ifdef BH_FRONT_VARIANTS
      bool cached = false;
      if constexpr (kVar) {
        cached = staged != nullptr;
        if (cached && !cmp && !(p.front_variant & 8)) {
          const int64_t idx = int64_t(blk) * page + sOff[j];
          for (int tt = 0; tt < p.T; ++tt)
            if (idx == p.slot[tt]) cached = false;
        }
      }
      if (cached) {
        v[r] = *reinterpret_cast<const uint4*>(staged + j * kRecData + col);
        if (ch < kNope / 16)
          e[r] = staged[L::kGSc - L::kGRec + j * 16 +
                        (sOff[j] & 1) * kRecScales + ch / 4];
      } else {
        v[r] = ld_cg_v4(block + sOff[j] * kRecData + col);
        if (ch < kNope / 16)
          e[r] =
              ld_cg_u8(block + page * kRecData + sOff[j] * kRecScales + ch / 4);
      }
#else
      v[r] = ld_cg_v4(block + sOff[j] * kRecData + col);
      if (ch < kNope / 16)
        e[r] =
            ld_cg_u8(block + page * kRecData + sOff[j] * kRecScales + ch / 4);
#endif
    }
  }
#pragma unroll
  for (int r = 0; r < kPer; ++r) {
    const int i = tid + r * kThreads, j = i / kChunks, ch = i % kChunks;
    bf16* dst = sK + j * kQStride;
    if (ch < kNope / 16) {
      // FlashMLA: bf16(fp8) * bf16(2^e), exact; 0 for dead keys.
      const float sc = e[r] ? e8m0_to_float(e[r]) : 0.f;
      const uint32_t w[4] = {v[r].x, v[r].y, v[r].z, v[r].w};
      uint32_t o8[8];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(
              static_cast<__nv_fp8x2_storage_t>((w[k] >> (16 * h)) & 0xFFFFu),
              __NV_E4M3);
          float2 f = __half22float2(*reinterpret_cast<__half2*>(&hr));
          o8[2 * k + h] = pack_bf16x2(f.x * sc, f.y * sc);
        }
      }
      *reinterpret_cast<uint4*>(dst + ch * 16) =
          make_uint4(o8[0], o8[1], o8[2], o8[3]);
      *reinterpret_cast<uint4*>(dst + ch * 16 + 8) =
          make_uint4(o8[4], o8[5], o8[6], o8[7]);
    } else {
      *reinterpret_cast<uint4*>(dst + kNope + (ch - kNope / 16) * 8) = v[r];
    }
  }
  if (p.x) {
    wait_count(p.cnt + kCntQ, kQbTiles);
    load_q();
  }
  cp_async_wait();
  __syncthreads();
  if (p.rope_q) {
    // vLLM's fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert on Q
    // (apply_q_norm off): GPT-J RoPE on dims 448-511 in fp32, then bf16.
    const float* cache = p.cs + p.pos[t] * p.cs_st;
    for (int i = tid; i < kHeads * kHalfRope; i += kThreads) {
      const int h = i / kHalfRope, j = i % kHalfRope;
      auto* x2 =
          reinterpret_cast<__nv_bfloat162*>(sQ + h * kQStride + kNope + 2 * j);
      const float xe = __low2float(*x2), xo = __high2float(*x2);
      const float cs = cache[j], sn = cache[kHalfRope + j];
      *x2 = __floats2bfloat162_rn(xe * cs - xo * sn, xe * sn + xo * cs);
    }
    __syncthreads();
  }

  mark(p, 10);
  // S = Q K^T: warp w owns keys 8w..8w+7.
  float s[4] = {0.f, 0.f, 0.f, 0.f};
  {
    const uint32_t qa =
        smem_u32(sQ) + ((lane % 16) * kQStride + (lane / 16) * 8) * 2;
    const uint32_t kb =
        smem_u32(sK) +
        ((warp * 8 + lane % 8) * kQStride + ((lane / 8) % 2) * 8) * 2;
#pragma unroll 8
    for (int ks = 0; ks < kDim / 16; ++ks) {
      uint32_t a[4], b[2];
      ldsm_x4(a, qa + ks * 32);
      ldsm_x2(b, kb + ks * 32);
      mma_bf16(s, a, b[0], b[1]);
    }
  }
  mark(p, 11);
  const int g = lane / 4, cq = lane % 4, k0 = warp * 8 + 2 * cq;
  const bool v0 = sBlk[k0] >= 0, v1 = sBlk[k0 + 1] >= 0;
  float x[4] = {v0 ? s[0] : -INFINITY, v1 ? s[1] : -INFINITY,
                v0 ? s[2] : -INFINITY, v1 ? s[3] : -INFINITY};
  float m0 = fmaxf(x[0], x[1]), m1 = fmaxf(x[2], x[3]);
#pragma unroll
  for (int o = 1; o <= 2; o <<= 1) {
    m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, o));
    m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, o));
  }
  if (cq == 0) {
    sMax[warp * kHeads + g] = m0;
    sMax[warp * kHeads + g + 8] = m1;
  }
  __syncthreads();
  float M0 = -INFINITY, M1 = -INFINITY;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) {
    M0 = fmaxf(M0, sMax[w * kHeads + g]);
    M1 = fmaxf(M1, sMax[w * kHeads + g + 8]);
  }
  M0 *= p.scale_log2;
  M1 *= p.scale_log2;
  float pr[4];
  pr[0] = M0 == -INFINITY ? 0.f : exp2f(x[0] * p.scale_log2 - M0);
  pr[1] = M0 == -INFINITY ? 0.f : exp2f(x[1] * p.scale_log2 - M0);
  pr[2] = M1 == -INFINITY ? 0.f : exp2f(x[2] * p.scale_log2 - M1);
  pr[3] = M1 == -INFINITY ? 0.f : exp2f(x[3] * p.scale_log2 - M1);
  float l0 = pr[0] + pr[1], l1 = pr[2] + pr[3];
#pragma unroll
  for (int o = 1; o <= 2; o <<= 1) {
    l0 += __shfl_xor_sync(0xffffffffu, l0, o);
    l1 += __shfl_xor_sync(0xffffffffu, l1, o);
  }
  if (cq == 0) {
    sSum[warp * kHeads + g] = l0;
    sSum[warp * kHeads + g + 8] = l1;
  }
  *reinterpret_cast<uint32_t*>(sP + g * kPStride + k0) =
      pack_bf16x2(pr[0], pr[1]);
  *reinterpret_cast<uint32_t*>(sP + (g + 8) * kPStride + k0) =
      pack_bf16x2(pr[2], pr[3]);
  __syncthreads();

  // O = P V: warp w owns dims 64w..64w+63; V is the dequantized K.
  float o[8][4];
#pragma unroll
  for (int j = 0; j < 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;
  {
    const uint32_t pa =
        smem_u32(sP) + ((lane % 16) * kPStride + (lane / 16) * 8) * 2;
#pragma unroll
    for (int ks = 0; ks < kKeys / 16; ++ks) {
      uint32_t a[4];
      ldsm_x4(a, pa + ks * 32);
      const int key = ks * 16 + lane % 8 + ((lane / 8) % 2) * 8;
#pragma unroll
      for (int j = 0; j < 8; j += 2) {
        uint32_t b[4];
        ldsm_x4_t(b,
                  smem_u32(sK) +
                      (key * kQStride + warp * 64 + (j + lane / 16) * 8) * 2);
        mma_bf16(o[j], a, b[0], b[1]);
        mma_bf16(o[j + 1], a, b[2], b[3]);
      }
    }
  }
  mark(p, 12);
  float* wo = p.ws_o + (int64_t(t * kMaxChunks + c) * kHeads) * kDim;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    int d = warp * 64 + j * 8 + 2 * cq;
    *reinterpret_cast<float2*>(wo + g * kDim + d) =
        make_float2(o[j][0], o[j][1]);
    *reinterpret_cast<float2*>(wo + (g + 8) * kDim + d) =
        make_float2(o[j][2], o[j][3]);
  }
  if (tid < kHeads) {
    float M = -INFINITY, Ls = 0.f;
    for (int w = 0; w < kWarps; ++w) {
      M = fmaxf(M, sMax[w * kHeads + tid]);
      Ls += sSum[w * kHeads + tid];
    }
    float* ml = p.ws_ml + (int64_t(t * kMaxChunks + c) * kHeads + tid) * 2;
    ml[0] = M * p.scale_log2;
    ml[1] = Ls;
  }
  mark(p, 13);
  signal(p.cnt + kCntA + t);
}

// --------------------------------------------------------------- stage A2
__device__ void combine_task(const Params& p, int t, int h) {
  const int tid = threadIdx.x, nc = p.nsw + p.ncmp;
  wait_count(p.cnt + kCntA + t, nc);
  mark(p, 14);
  const float* ml = p.ws_ml + int64_t(t * kMaxChunks) * kHeads * 2;
  const int d = 2 * tid;
  float mc[kMaxChunks], lc[kMaxChunks];
  float2 oc[kMaxChunks];
#pragma unroll
  for (int c = 0; c < kMaxChunks; ++c) {
    lc[c] = 0.f;
    if (c < nc) {
      const float2 v = ld_cg_f2(ml + (c * kHeads + h) * 2);
      mc[c] = v.x;
      lc[c] = v.y;
      oc[c] = ld_cg_f2(p.ws_o +
                       (int64_t(t * kMaxChunks + c) * kHeads + h) * kDim + d);
    }
  }
  float M = -INFINITY;
#pragma unroll
  for (int c = 0; c < kMaxChunks; ++c)
    if (lc[c] != 0.f) M = fmaxf(M, mc[c]);
  float Ls = 0.f, a0 = 0.f, a1 = 0.f;
#pragma unroll
  for (int c = 0; c < kMaxChunks; ++c) {
    if (lc[c] == 0.f) continue;
    const float w = exp2f(mc[c] - M);
    Ls += lc[c] * w;
    a0 += w * oc[c].x;
    a1 += w * oc[c].y;
  }
  float r0 = 0.f, r1 = 0.f;
  if (Ls != 0.f) {
    float inv = 1.f / (Ls + exp2f(p.sink[h] * kLog2e - M));
    r0 = a0 * inv;
    r1 = a1 * inv;
  }
  __nv_bfloat162 out = __floats2bfloat162_rn(r0, r1);
  if (d >= kNope) {
    const float xe = __low2float(out), xo = __high2float(out);
    const int j = (d - kNope) / 2;
    const float* cache = p.cs + p.pos[t] * p.cs_st;
    const float cs = cache[j], sn = cache[kHalfRope + j];
    out = __floats2bfloat162_rn(xe * cs + xo * sn, xo * cs - xe * sn);
  }
  *reinterpret_cast<__nv_bfloat162*>(p.ws_orot + int64_t(t) * kHeads * kDim +
                                     h * kDim + d) = out;
  signal(p.cnt + kCntA2 + h / 8);
}

// ------------------------------------------------------------ stages B, C
// One 16-row tile of an MXFP8 weight times the bf16 activation act [8][stride]
// in shared memory, as Humming runs MXFP8 linears below SM120 (W8A16, no
// activation quant): e4m3 -> bf16 in registers, two bf16 mma a 32-group,
// the group's e8m0 scale applied in fp32. Warps split K, then sum in order.
template <int kK>
__device__ __forceinline__ void gemv_tile(const uint8_t* tile, const bf16* act,
                                          int stride, float* red, bf16* out,
                                          int out_stride, int T) {
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int g = lane / 4, cq = lane % 4;
  const uint8_t* wsc = tile + 16 * kK;
  const bf16* arow = act + g * stride + 2 * cq;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  constexpr int kPerWarp = kK / 32 / kWarps;
#pragma unroll 4
  for (int qq = warp * kPerWarp; qq < (warp + 1) * kPerWarp; ++qq) {
    const uint4 w =
        *reinterpret_cast<const uint4*>(tile + qq * 512 + lane * 16);
    const float sg = e8m0_to_float(wsc[qq * 16 + g]);
    const float sg8 = e8m0_to_float(wsc[qq * 16 + g + 8]);
    const bf16* ak = arow + qq * 32;
    float tmp[4] = {0.f, 0.f, 0.f, 0.f};
    const uint32_t a[4] = {e4m3x2_to_bf16x2(w.x), e4m3x2_to_bf16x2(w.x >> 16),
                           e4m3x2_to_bf16x2(w.y), e4m3x2_to_bf16x2(w.y >> 16)};
    mma_bf16(tmp, a, *reinterpret_cast<const uint32_t*>(ak),
             *reinterpret_cast<const uint32_t*>(ak + 8));
    const uint32_t a2[4] = {e4m3x2_to_bf16x2(w.z), e4m3x2_to_bf16x2(w.z >> 16),
                            e4m3x2_to_bf16x2(w.w), e4m3x2_to_bf16x2(w.w >> 16)};
    mma_bf16(tmp, a2, *reinterpret_cast<const uint32_t*>(ak + 16),
             *reinterpret_cast<const uint32_t*>(ak + 24));
    acc[0] += tmp[0] * sg;
    acc[1] += tmp[1] * sg;
    acc[2] += tmp[2] * sg8;
    acc[3] += tmp[3] * sg8;
  }
  *reinterpret_cast<float4*>(red + (warp * 32 + lane) * 4) =
      make_float4(acc[0], acc[1], acc[2], acc[3]);
  __syncthreads();
  if (tid < 128) {
    const int row = tid / 8, tok = tid % 8;
    const int ln = (row % 8) * 4 + tok / 2, r = (row / 8) * 2 + (tok & 1);
    float sum = 0.f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) sum += red[(w * 32 + ln) * 4 + r];
    if (tok < T) out[tok * out_stride + row] = __float2bfloat16_rn(sum);
  }
}

// Rows [0, T) of a bf16 [T][width] global tensor into shared [8][stride],
// rows [T, 8) zero.
__device__ __forceinline__ void load_act(bf16* dst, int stride, const bf16* src,
                                         int64_t src_stride, int width, int T) {
  for (int i = threadIdx.x; i < kMaxT * width / 8; i += kThreads) {
    const int tok = i / (width / 8), ch = i % (width / 8);
    bf16* d = dst + tok * stride + ch * 8;
    if (tok < T)
      cp_async16(d, src + tok * src_stride + ch * 8);
    else
      *reinterpret_cast<uint4*>(d) = make_uint4(0, 0, 0, 0);
  }
  cp_async_wait();
  __syncthreads();
}

// ------------------------------------------------------------- front half
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// vLLM's fused_q_kv_rmsnorm of qr, rows [0, T) of the bf16 qkv other CTAs
// wrote: fp32 RMS, x * rrms * w, bf16, into shared [8][kQrStride] with rows
// [T, 8) zero. Warp w normalizes row w from one batch of L2 loads.
__device__ void qr_rmsnorm(bf16* dst, const Params& p) {
  constexpr int kPer = kQLora / 64;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  uint32_t* d = reinterpret_cast<uint32_t*>(dst + warp * kQrStride);
  if (warp >= p.T) {
#pragma unroll
    for (int k = 0; k < kPer; ++k) d[lane + 32 * k] = 0;
  } else {
    const auto* r =
        reinterpret_cast<const __nv_bfloat162*>(p.ws_qkv + warp * kQkv);
    float2 v[kPer];
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < kPer; ++k) v[k] = ld_cg_bf16x2(r + lane + 32 * k);
#pragma unroll
    for (int k = 0; k < kPer; ++k) ss += v[k].x * v[k].x + v[k].y * v[k].y;
    const float rrms = rsqrtf(warp_sum(ss) / kQLora + p.eps);
    const auto* w = reinterpret_cast<const __nv_bfloat162*>(p.q_norm_w);
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
      const float2 g = __bfloat1622float2(w[lane + 32 * k]);
      d[lane + 32 * k] = pack_bf16x2(v[k].x * rrms * g.x, v[k].y * rrms * g.y);
    }
  }
  __syncthreads();
}

// This step's SWA record per token: the kv RMSNorm above, then the KV half of
// vLLM's fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert (kv_mxfp8 off):
// GPT-J RoPE, bf16, UE8M0 scale a 64-dim block, e4m3 NoPE + bf16 RoPE dims.
// Warp t writes token t; lane L owns dims [16 L, 16 L + 16).
__device__ void kv_insert_task(const Params& p) {
  wait_count(p.cnt + kCntF1, kF1Tiles);
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  if (warp < p.T) {
    const int t = warp, d0 = lane * 16;
    const bf16* r = p.ws_qkv + int64_t(t) * kQkv + kQLora;
    float e[16];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 16; i += 2) {
      const float2 v = ld_cg_bf16x2(r + d0 + i);
      e[i] = v.x;
      e[i + 1] = v.y;
      ss += v.x * v.x + v.y * v.y;
    }
    const float rrms = rsqrtf(warp_sum(ss) / kDim + p.eps);
#pragma unroll
    for (int i = 0; i < 16; ++i)
      e[i] = __bfloat162float(__float2bfloat16_rn(
          e[i] * rrms * __bfloat162float(p.kv_norm_w[d0 + i])));
    if (d0 >= kNope) {
      const float* cache = p.cs + p.pos[t] * p.cs_st;
#pragma unroll
      for (int i = 0; i < 16; i += 2) {
        const int j = (d0 - kNope + i) / 2;
        const float cs = cache[j], sn = cache[kHalfRope + j];
        const float xe = e[i], xo = e[i + 1];
        e[i] = __bfloat162float(__float2bfloat16_rn(xe * cs - xo * sn));
        e[i + 1] = __bfloat162float(__float2bfloat16_rn(xe * sn + xo * cs));
      }
    }
    float am = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) am = fmaxf(am, fabsf(e[i]));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    const float ex = ceilf(log2f(fmaxf(am, 1e-4f) / 448.f));
    const float inv = exp2f(-ex);
    const int64_t slot = p.slot[t];
    if (slot >= 0) {
      uint8_t* base = p.swa_w + (slot / p.swa_page) * p.swa_bs;
      const int off = int(slot % p.swa_page);
      uint8_t* rec = base + off * kRecData;
      uint8_t* sc = base + p.swa_page * kRecData + off * kRecScales;
      if (d0 < kNope) {
        uint8_t b8[16];
#pragma unroll
        for (int i = 0; i < 16; ++i)
          b8[i] = __nv_cvt_float_to_fp8(fminf(fmaxf(e[i] * inv, -448.f), 448.f),
                                        __NV_SATFINITE, __NV_E4M3);
        *reinterpret_cast<uint4*>(rec + d0) =
            *reinterpret_cast<const uint4*>(b8);
        if ((lane & 3) == 0)
          sc[lane >> 2] = uint8_t(fmaxf(fminf(ex + 127.f, 255.f), 0.f));
        if (lane == 0) sc[kNope / 64] = 0;
      } else {
        uint32_t w[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) w[i] = pack_bf16x2(e[2 * i], e[2 * i + 1]);
        uint4* dst = reinterpret_cast<uint4*>(rec + kNope + (d0 - kNope) * 2);
        dst[0] = make_uint4(w[0], w[1], w[2], w[3]);
        dst[1] = make_uint4(w[4], w[5], w[6], w[7]);
      }
    }
  }
  signal(p.cnt + kCntKV);
}

// vLLM's mhc_pre_delayed_overlap side work (DeepGEMM's TF32 prenorm GEMM,
// then the TileLang stats epilogue) in FP32, as kSSplits tasks: split s
// takes kSSplitCols of the residual's columns into partial mix[t][24] and
// sum(x^2); the last split to finish sums them in split order, RMS-scales
// the mixes and writes the sigmoid pre / post mixes and the softmax +
// Sinkhorn residual mix. Its columns are copied in at once (cp.async).
template <bool kStage>
__device__ void mhc_stats_task(const Params& p, int s, uint8_t* smem) {
  using L = Layout<kStage>;
  __shared__ int last;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int c0 = s * kSSplitCols;
  constexpr int kRow16 = kSSplitCols * 4 / 16, kX16 = kSSplitCols * 2 / 16;
  float* sfn = reinterpret_cast<float*>(smem + L::kSFn);
  bf16* sx = reinterpret_cast<bf16*>(smem + L::kSX);
  if constexpr (kStage)
    for (int i = tid; i < kMix * kRow16; i += kThreads)
      cp_async16(sfn + (i / kRow16) * kSSplitCols + (i % kRow16) * 4,
                 p.s_fn + int64_t(i / kRow16) * kSCols + c0 + (i % kRow16) * 4);
  for (int i = tid; i < p.T * kX16; i += kThreads)
    cp_async16(sx + (i / kX16) * kSSplitCols + (i % kX16) * 8,
               p.s_x + int64_t(i / kX16) * kSCols + c0 + (i % kX16) * 8);
  cp_async_wait();
  __syncthreads();
  // Warp w: mix rows w, w + 8, w + 16; a lane 4 columns of every 128.
  float acc[3][kMaxT] = {};
  for (int c = lane * 4; c < kSSplitCols; c += 128) {
    float4 f[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int r = warp + 8 * k;
      f[k] = kStage
                 ? *reinterpret_cast<const float4*>(sfn + r * kSSplitCols + c)
                 : __ldg(reinterpret_cast<const float4*>(
                       p.s_fn + int64_t(r) * kSCols + c0 + c));
    }
#pragma unroll
    for (int t = 0; t < kMaxT; ++t) {
      if (t >= p.T) break;
      const uint2 xb =
          *reinterpret_cast<const uint2*>(sx + t * kSSplitCols + c);
      const float2 x01 =
          __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xb.x));
      const float2 x23 =
          __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xb.y));
#pragma unroll
      for (int k = 0; k < 3; ++k)
        acc[k][t] +=
            f[k].x * x01.x + f[k].y * x01.y + f[k].z * x23.x + f[k].w * x23.y;
    }
  }
  float* part = p.ws_s + s * kMaxT * (kMix + 1);
#pragma unroll
  for (int t = 0; t < kMaxT; ++t) {
    if (t >= p.T) break;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const float v = warp_sum(acc[k][t]);
      if (lane == 0) part[t * (kMix + 1) + warp + 8 * k] = v;
    }
  }
  if (warp < p.T) {
    float ss = 0.f;
    for (int c = lane; c < kSSplitCols; c += 32) {
      const float x = __bfloat162float(sx[warp * kSSplitCols + c]);
      ss += x * x;
    }
    ss = warp_sum(ss);
    if (lane == 0) part[warp * (kMix + 1) + kMix] = ss;
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    last = atomicAdd(p.cnt + kCntS, 1) == kSSplits - 1;
  }
  __syncthreads();
  if (!last || warp >= p.T) return;
  __threadfence();
  // Warp t: token t. Lane l sums entry l (24 mixes, then sum(x^2)).
  const int t = warp;
  float v = 0.f;
  if (lane <= kMix)
    for (int j = 0; j < kSSplits; ++j)
      v += ld_cg_f32(p.ws_s + (j * kMaxT + t) * (kMix + 1) + lane);
  const float rms =
      rsqrtf(__shfl_sync(0xffffffffu, v, kMix) / kSCols + kRmsEps);
  // Lanes 0-15 take residual-mix entry [lane / 4][lane % 4] (mix 8 + lane),
  // lanes 16-23 the pre (mix 0-3) and post (mix 4-7) mixes.
  const int m = lane < 16 ? 2 * kHc + lane : (lane - 16) % (2 * kHc);
  const float y = __shfl_sync(0xffffffffu, v, m) * rms *
                      p.s_scale[m / kHc < 2 ? m / kHc : 2] +
                  p.s_base[m];
  if (lane >= 16 && lane < 24) {
    const float sg = 1.f / (1.f + expf(-y));
    if (m < kHc)
      p.s_pre[t * kHc + m] = sg + kHcEps;
    else
      p.s_post[t * kHc + m - kHc] = sg * kPostMult;
  }
  // xor 1, 2: a row's lanes; xor 4, 8: a column's (each half-warp apart).
  auto row_sum = [](float x) {
    x += __shfl_xor_sync(0xffffffffu, x, 1);
    return x + __shfl_xor_sync(0xffffffffu, x, 2);
  };
  auto col_sum = [](float x) {
    x += __shfl_xor_sync(0xffffffffu, x, 4);
    return x + __shfl_xor_sync(0xffffffffu, x, 8);
  };
  float mx = fmaxf(y, __shfl_xor_sync(0xffffffffu, y, 1));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
  float cm = expf(y - mx);
  cm = cm / row_sum(cm) + kHcEps;
  cm = cm / (col_sum(cm) + kHcEps);
  for (int i = 1; i < kSinkhorn; ++i) {
    cm = cm / (row_sum(cm) + kHcEps);
    cm = cm / (col_sum(cm) + kHcEps);
  }
  if (lane < 16) p.s_comb[t * kHc * kHc + lane] = cm;
}

// ----------------------------------------------------------------- kernel
#ifdef BH_FRONT_VARIANTS
template <bool kVar>
#endif
__global__ void __launch_bounds__(kThreads, 1)
    back_half_kernel(const Params p) {
  constexpr bool kStage = BH_STAGE;
#ifdef BH_FRONT_VARIANTS
  using L = Layout<kStage, kVar>;
#else
  using L = Layout<kStage>;
#endif
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* sWa = smem + L::kWa;
  uint8_t* sU = smem + L::kU;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + L::kBar);
  const int G = gridDim.x, b = blockIdx.x, tid = threadIdx.x;
  const int nc = p.nsw + p.ncmp, nA = p.T * nc, nA2 = p.T * kHeads;
  mark(p, 0);

  if constexpr (kStage) {
    if (tid == 0) {
#ifdef BH_FRONT_VARIANTS
      for (int i = 0; i < (kVar ? 5 : 4); ++i) mbar_init(&bars[i]);
#else
      for (int i = 0; i < 4; ++i) mbar_init(&bars[i]);
#endif
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
  }
  auto issue_weights = [&] {
    if (kStage && p.x) {
      // The front half used this shared memory through the generic proxy.
      __syncthreads();
      fence_proxy_async();
    }
    if (kStage && tid == 0) {
      if (b < kWaTiles) {
        mbar_expect(&bars[0], kWaTileBytes);
        bulk_g2s(sWa, p.wa + int64_t(b) * kWaTileBytes, kWaTileBytes, &bars[0]);
      }
      for (int j = b; j < kWbTiles; j += G)
        prefetch_l2(p.wb + int64_t(j) * kWbTileBytes, kWbTileBytes);
    }
  };
  if (p.early_weights) issue_weights();

  // The MLA's key indices depend on neither half: with the front half, the
  // first task's resolve at launch, beside fused_wqa_wkv's weight stream.
#ifdef BH_FRONT_VARIANTS
  const bool early_f1 = kVar && (p.front_variant & 4) && b < nA;
  if (kStage && early_f1 && p.x && tid == 0 && b < kF1Tiles) {
    mbar_expect(&bars[2], kF1TileBytes);
    bulk_g2s(smem + L::kF1W, p.wqkv + int64_t(b) * kF1TileBytes, kF1TileBytes,
             &bars[2]);
  }
  uint8_t* staged = nullptr;
#endif
  int key_blk = -1, key_off = 0;
#ifdef BH_FRONT_VARIANTS
  if (p.x && b < nA) {
    mla_keys(p, b / nc, b % nc, key_blk, key_off);
    if constexpr (kVar) {
      if (p.front_variant & 1) {
        staged = kStage ? smem + L::kGRec
                        : p.gather_scratch + int64_t(b) * (L::kGEnd - L::kGRec);
        gather_early<kStage, kVar>(p, staged, &bars[4], b % nc, key_blk,
                                   key_off);
      }
    }
  }
  int Gq = G, insert = G - 1;
  if constexpr (kVar) {
    const int free_ctas = G - (p.s_x ? kSSplits : 0) - 1;
    if ((p.front_variant & 2) && free_ctas >= kF1Tiles) {
      Gq = free_ctas;
      insert = free_ctas;
    }
  }
#else
  if (p.x && b < nA) mla_keys(p, b / nc, b % nc, key_blk, key_off);
#endif
  if (p.x) {
    // fused_wqa_wkv is first on the critical path: this CTA's tile into
    // shared memory now, its wq_b tiles into L2 once that tile is in.
    auto prefetch_wqb = [&] {
      if (kStage && tid == 0)
        for (int j = b; j < kQbTiles; j += G)
          prefetch_l2(p.wqb + int64_t(j) * kQbTileBytes, kQbTileBytes);
    };
    if (b >= kF1Tiles) prefetch_wqb();
    // The top CTAs hold no fused_wqa_wkv tile on SM90: the mHC coefficients
    // fit before their wq_b tiles wait on it.
    if (p.s_x && b >= G - kSSplits) {
      mhc_stats_task<kStage>(p, G - 1 - b, smem);
      __syncthreads();
      fence_proxy_async();
    }
#ifdef BH_FRONT_VARIANTS
    if (kStage && !early_f1 && tid == 0 && b < kF1Tiles) {
#else
    if (kStage && tid == 0 && b < kF1Tiles) {
#endif
      mbar_expect(&bars[2], kF1TileBytes);
      bulk_g2s(smem + L::kF1W, p.wqkv + int64_t(b) * kF1TileBytes, kF1TileBytes,
               &bars[2]);
    }
    bf16* sX = reinterpret_cast<bf16*>(smem + L::kX);
    int f1_phase = 0;
    for (int j = b; j < kF1Tiles; j += G) {
      const uint8_t* tile = p.wqkv + int64_t(j) * kF1TileBytes;
      if (j == b) load_act(sX, kXStride, p.x, p.x_st, kHidden, p.T);
      if constexpr (kStage) {
        if (j != b) {
          __syncthreads();
          fence_proxy_async();
          if (tid == 0) {
            mbar_expect(&bars[2], kF1TileBytes);
            bulk_g2s(smem + L::kF1W, tile, kF1TileBytes, &bars[2]);
          }
        }
        mbar_wait(&bars[2], f1_phase);
        f1_phase ^= 1;
        tile = smem + L::kF1W;
        if (j == b) prefetch_wqb();
      }
      gemv_tile<kHidden>(tile, sX, kXStride,
                         reinterpret_cast<float*>(smem + L::kRedF),
                         p.ws_qkv + j * 16, kQkv, p.T);
      signal(p.cnt + kCntF1);
    }
    mark(p, 15);
#ifdef BH_FRONT_VARIANTS
    if (b == insert) kv_insert_task(p);
#else
    if (b == G - 1) kv_insert_task(p);
#endif

    bf16* sQr = reinterpret_cast<bf16*>(smem + L::kQr);
    int qb_phase = 0;
    bool normed = false;
#ifdef BH_FRONT_VARIANTS
    for (int j0 = b; b < Gq && j0 < kQbTiles; j0 += Gq * kQbBatch) {
#else
    for (int j0 = b; j0 < kQbTiles; j0 += G * kQbBatch) {
#endif
      int n = 0;
#ifdef BH_FRONT_VARIANTS
      for (int j = j0; j < kQbTiles && n < kQbBatch; j += Gq) ++n;
#else
      for (int j = j0; j < kQbTiles && n < kQbBatch; j += G) ++n;
#endif
      if constexpr (kStage) {
        __syncthreads();
        fence_proxy_async();
        if (tid == 0) {
          mbar_expect(&bars[3], n * kQbTileBytes);
          for (int k = 0; k < n; ++k)
            bulk_g2s(smem + L::kQbW + k * kQbTileBytes,
#ifdef BH_FRONT_VARIANTS
                     p.wqb + int64_t(j0 + k * Gq) * kQbTileBytes, kQbTileBytes,
#else
                     p.wqb + int64_t(j0 + k * G) * kQbTileBytes, kQbTileBytes,
#endif
                     &bars[3]);
        }
      }
      if (!normed) {
        wait_count(p.cnt + kCntF1, kF1Tiles);
        qr_rmsnorm(sQr, p);
        normed = true;
      }
      if constexpr (kStage) {
        mbar_wait(&bars[3], qb_phase);
        qb_phase ^= 1;
      }
      for (int k = 0; k < n; ++k) {
#ifdef BH_FRONT_VARIANTS
        const int j = j0 + k * Gq;
#else
        const int j = j0 + k * G;
#endif
        const uint8_t* tile = kStage ? smem + L::kQbW + k * kQbTileBytes
                                     : p.wqb + int64_t(j) * kQbTileBytes;
        if (k) __syncthreads();
        gemv_tile<kQLora>(tile, sQr, kQrStride,
                          reinterpret_cast<float*>(smem + L::kRedQ),
                          p.ws_q + j * 16, kHeads * kDim, p.T);
      }
      signal(p.cnt + kCntQ, n);
    }
    mark(p, 16);
  }

  for (int a = b; a < nA; a += G) {
    if (a != b || !p.x) mla_keys(p, a / nc, a % nc, key_blk, key_off);
#ifdef BH_FRONT_VARIANTS
    mla_task<kStage, kVar>(p, sU, a / nc, a % nc, key_blk, key_off,
                           a == b ? staged : nullptr, &bars[4]);
#else
    mla_task<kStage>(p, sU, a / nc, a % nc, key_blk, key_off);
#endif
  }
  if (!p.early_weights) issue_weights();
  mark(p, 1);
  for (int i = ((b - nA) % G + G) % G; i < nA2; i += G)
    combine_task(p, i / kHeads, i % kHeads);
  mark(p, 2);

  int wa_phase = 0;
  for (int j = b; j < kWaTiles; j += G) {
    const uint8_t* tile = p.wa + int64_t(j) * kWaTileBytes;
    if constexpr (kStage) {
      if (j != b) {
        __syncthreads();
        fence_proxy_async();
        if (tid == 0) {
          mbar_expect(&bars[0], kWaTileBytes);
          bulk_g2s(sWa, tile, kWaTileBytes, &bars[0]);
        }
      }
      mbar_wait(&bars[0], wa_phase);
      wa_phase ^= 1;
      tile = sWa;
    }
    mark(p, 3);
    const int grp = j / (kWaTiles / 2);
    wait_count(p.cnt + kCntA2 + grp, p.T * 8);
    mark(p, 4);
    bf16* sO = reinterpret_cast<bf16*>(sU + L::kO);
    load_act(sO, kOStride, p.ws_orot + grp * kGroupWidth, kHeads * kDim,
             kGroupWidth, p.T);
    gemv_tile<kGroupWidth>(tile, sO, kOStride,
                           reinterpret_cast<float*>(sU + L::kRedB),
                           p.ws_z + j * 16, kZ, p.T);
    signal(p.cnt + kCntB);
    mark(p, 5);
  }

  int wb_phase = 0;
  bool loaded = false;
  for (int j0 = b; j0 < kWbTiles; j0 += G * kWbBatch) {
    int n = 0;
    for (int j = j0; j < kWbTiles && n < kWbBatch; j += G) ++n;
    if constexpr (kStage) {
      __syncthreads();
      fence_proxy_async();
      if (tid == 0) {
        mbar_expect(&bars[1], n * kWbTileBytes);
        for (int k = 0; k < n; ++k)
          bulk_g2s(sU + L::kWb + k * kWbTileBytes,
                   p.wb + int64_t(j0 + k * G) * kWbTileBytes, kWbTileBytes,
                   &bars[1]);
      }
    }
    bf16* sZ = reinterpret_cast<bf16*>(sU + L::kZAct);
    if (!loaded) {
      wait_count(p.cnt + kCntB, kWaTiles);
      mark(p, 6);
      load_act(sZ, kZStride, p.ws_z, kZ, kZ, p.T);
      loaded = true;
    }
    if constexpr (kStage) {
      mbar_wait(&bars[1], wb_phase);
      wb_phase ^= 1;
    }
    mark(p, 7);
    for (int k = 0; k < n; ++k) {
      const int j = j0 + k * G;
      const uint8_t* tile = kStage ? sU + L::kWb + k * kWbTileBytes
                                   : p.wb + int64_t(j) * kWbTileBytes;
      gemv_tile<kZ>(tile, sZ, kZStride, reinterpret_cast<float*>(sU + L::kRedC),
                    p.out + j * 16, kHidden, p.T);
      __syncthreads();
    }
  }

  __syncthreads();
  mark(p, 8);
  if (tid == 0) {
    __threadfence();
    if (atomicAdd(p.cnt + kCntDone, 1) == G - 1) {
      for (int i = 0; i < kNumCounters; ++i) p.cnt[i] = 0;
      __threadfence();
    }
#if defined(BH_FRONT_VARIANTS) || defined(BH_TAIL_ONLY)
  #ifdef BH_FRONT_VARIANTS
    if constexpr (kVar)
  #endif
    {
      if (p.prof_tail) {
        uint64_t ns;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
        p.prof_tail[b * 2] = ns;
        p.prof_tail[b * 2 + 1] = clock64();
      }
    }
#endif
  }
}

// ------------------------------------------------------------------- host
void run(c10::optional<torch::Tensor> q, torch::Tensor swa_cache,
         torch::Tensor swa_idx, torch::Tensor swa_len,
         c10::optional<torch::Tensor> cmp_cache,
         c10::optional<torch::Tensor> topk,
         c10::optional<torch::Tensor> tok2req,
         c10::optional<torch::Tensor> block_table,
         c10::optional<torch::Tensor> valid, torch::Tensor sink, double scale,
         torch::Tensor positions, torch::Tensor cos_sin, torch::Tensor wa,
         torch::Tensor wb, torch::Tensor ws_f32, torch::Tensor ws_bf16,
         torch::Tensor counters, torch::Tensor out, int64_t T,
         c10::optional<torch::Tensor> prof, int64_t early_weights,
         c10::optional<torch::Tensor> x, c10::optional<torch::Tensor> wqkv,
         c10::optional<torch::Tensor> wqb,
         c10::optional<torch::Tensor> q_norm_w,
         c10::optional<torch::Tensor> kv_norm_w,
         c10::optional<torch::Tensor> slot_mapping, double eps,
         c10::optional<torch::Tensor> mhc_residual,
         c10::optional<torch::Tensor> mhc_fn,
         c10::optional<torch::Tensor> mhc_scale,
         c10::optional<torch::Tensor> mhc_base,
         c10::optional<torch::Tensor> mhc_post,
         c10::optional<torch::Tensor> mhc_comb,
#if defined(BH_FRONT_VARIANTS) || defined(BH_TAIL_ONLY)
         c10::optional<torch::Tensor> mhc_pre, int64_t front_variant,
         c10::optional<torch::Tensor> prof_tail,
         c10::optional<torch::Tensor> gather_scratch) {
#else
         c10::optional<torch::Tensor> mhc_pre) {
#endif
  TORCH_CHECK(T >= 1 && T <= kMaxT, "back_half: 1..8 tokens");
  TORCH_CHECK(q.has_value() != x.has_value(), "back_half: q or x");
  TORCH_CHECK(swa_cache.scalar_type() == at::kByte &&
              swa_cache.size(-1) == kRecData + kRecScales);
  TORCH_CHECK(swa_cache.stride(0) % 16 == 0 && swa_idx.stride(-1) == 1);
  TORCH_CHECK(wa.numel() == int64_t(kWaTiles) * kWaTileBytes &&
              wb.numel() == int64_t(kWbTiles) * kWbTileBytes);
  TORCH_CHECK(positions.scalar_type() == at::kLong &&
              sink.scalar_type() == at::kFloat);
  TORCH_CHECK(cos_sin.stride(1) == 1 && cos_sin.scalar_type() == at::kFloat);
  Params p{};
  if (q.has_value()) {
    TORCH_CHECK(q->scalar_type() == at::kBFloat16 && q->stride(2) == 1 &&
                q->size(1) >= kHeads && q->size(2) == kDim);
    p.q = reinterpret_cast<const bf16*>(q->data_ptr());
    p.q_st = q->stride(0);
    p.q_sh = q->stride(1);
  }
  p.swa = swa_cache.data_ptr<uint8_t>();
  p.swa_bs = swa_cache.stride(0);
  p.swa_page = swa_cache.size(1);
  p.swa_idx = swa_idx.data_ptr<int>();
  p.swa_idx_st = swa_idx.stride(0);
  p.swa_len = swa_len.data_ptr<int>();
  p.swa_width = swa_idx.size(-1);
  p.nsw = (p.swa_width + kKeys - 1) / kKeys;
  p.ncmp = 0;
  if (cmp_cache.has_value()) {
    TORCH_CHECK(cmp_cache->scalar_type() == at::kByte &&
                cmp_cache->stride(0) % 16 == 0);
    p.cmp = cmp_cache->data_ptr<uint8_t>();
    p.cmp_bs = cmp_cache->stride(0);
    p.cmp_page = cmp_cache->size(1);
    p.topk = topk->data_ptr<int>();
    p.topk_st = topk->stride(0);
    p.topk_k = topk->size(-1);
    p.tok2req = tok2req->data_ptr<int>();
    p.bt = block_table->data_ptr<int>();
    p.bt_st = block_table->stride(0);
    p.valid = valid->data_ptr<bool>();
    p.ncmp = (p.topk_k + kKeys - 1) / kKeys;
  }
  TORCH_CHECK(p.nsw + p.ncmp <= kMaxChunks);
  p.sink = sink.data_ptr<float>();
  p.scale_log2 = float(scale) * kLog2e;
  p.pos = positions.data_ptr<int64_t>();
  p.cs = cos_sin.data_ptr<float>();
  p.cs_st = cos_sin.stride(0);
  p.wa = wa.data_ptr<uint8_t>();
  p.wb = wb.data_ptr<uint8_t>();
  float* f = ws_f32.data_ptr<float>();
  p.ws_o = f;
  p.ws_ml = f + int64_t(kMaxT) * kMaxChunks * kHeads * kDim;
  p.ws_s = p.ws_ml + int64_t(kMaxT) * kMaxChunks * kHeads * 2;
  TORCH_CHECK(ws_f32.numel() >=
              int64_t(kMaxT) * kMaxChunks * kHeads * (kDim + 2) +
                  kSSplits * kMaxT * (kMix + 1));
  bf16* h = reinterpret_cast<bf16*>(ws_bf16.data_ptr());
  p.ws_orot = h;
  p.ws_z = h + kMaxT * kHeads * kDim;
  p.ws_qkv = p.ws_z + kMaxT * kZ;
  p.ws_q = p.ws_qkv + kMaxT * kQkv;
  TORCH_CHECK(ws_bf16.numel() >= kMaxT * (2 * kHeads * kDim + kZ + kQkv));
  if (x.has_value()) {
    TORCH_CHECK(x->scalar_type() == at::kBFloat16 && x->stride(1) == 1 &&
                x->stride(0) % 8 == 0 && x->size(1) == kHidden);
    TORCH_CHECK(wqkv->numel() == int64_t(kF1Tiles) * kF1TileBytes &&
                wqb->numel() == int64_t(kQbTiles) * kQbTileBytes);
    TORCH_CHECK(q_norm_w->numel() == kQLora && kv_norm_w->numel() == kDim &&
                q_norm_w->scalar_type() == at::kBFloat16 &&
                kv_norm_w->scalar_type() == at::kBFloat16);
    TORCH_CHECK(slot_mapping->scalar_type() == at::kLong);
    TORCH_CHECK(!early_weights, "back_half: early_weights needs no front half");
    p.x = reinterpret_cast<const bf16*>(x->data_ptr());
    p.x_st = x->stride(0);
    p.wqkv = wqkv->data_ptr<uint8_t>();
    p.wqb = wqb->data_ptr<uint8_t>();
    p.q_norm_w = reinterpret_cast<const bf16*>(q_norm_w->data_ptr());
    p.kv_norm_w = reinterpret_cast<const bf16*>(kv_norm_w->data_ptr());
    p.eps = float(eps);
    p.swa_w = swa_cache.data_ptr<uint8_t>();
    p.slot = slot_mapping->data_ptr<int64_t>();
    p.q = p.ws_q;
    p.q_st = kHeads * kDim;
    p.q_sh = kDim;
    p.rope_q = 1;
  }
  if (mhc_residual.has_value()) {
    TORCH_CHECK(x.has_value(),
                "back_half: mHC coefficients need the front half");
    TORCH_CHECK(mhc_residual->scalar_type() == at::kBFloat16 &&
                mhc_residual->is_contiguous() &&
                mhc_residual->numel() == T * kSCols);
    TORCH_CHECK(mhc_fn->scalar_type() == at::kFloat &&
                mhc_fn->is_contiguous() && mhc_fn->numel() == kMix * kSCols);
    TORCH_CHECK(
        mhc_scale->scalar_type() == at::kFloat && mhc_scale->numel() == 3 &&
        mhc_base->scalar_type() == at::kFloat && mhc_base->numel() == kMix);
    for (const auto* o : {&mhc_post, &mhc_comb, &mhc_pre})
      TORCH_CHECK((*o)->scalar_type() == at::kFloat && (*o)->is_contiguous());
    TORCH_CHECK(mhc_post->numel() == T * kHc && mhc_pre->numel() == T * kHc &&
                mhc_comb->numel() == T * kHc * kHc);
    p.s_x = reinterpret_cast<const bf16*>(mhc_residual->data_ptr());
    p.s_fn = mhc_fn->data_ptr<float>();
    p.s_scale = mhc_scale->data_ptr<float>();
    p.s_base = mhc_base->data_ptr<float>();
    p.s_post = mhc_post->data_ptr<float>();
    p.s_comb = mhc_comb->data_ptr<float>();
    p.s_pre = mhc_pre->data_ptr<float>();
  }
  p.cnt = counters.data_ptr<int>();
  TORCH_CHECK(counters.numel() >= kNumCounters);
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.is_contiguous() &&
              out.size(-1) == kHidden);
  p.out = reinterpret_cast<bf16*>(out.data_ptr());
  p.T = int(T);
  p.early_weights = int(early_weights);
#if defined(BH_FRONT_VARIANTS) || defined(BH_TAIL_ONLY)
  TORCH_CHECK(front_variant >= 0 && front_variant <= 15);
  p.front_variant = int(front_variant);
  TORCH_CHECK(!front_variant || x.has_value());
  if (prof_tail.has_value()) {
    TORCH_CHECK(prof_tail->scalar_type() == at::kLong &&
                prof_tail->is_contiguous() &&
                prof_tail->device() == swa_cache.device());
    p.prof_tail = reinterpret_cast<uint64_t*>(prof_tail->data_ptr());
  }
  if (gather_scratch.has_value()) {
    TORCH_CHECK(gather_scratch->scalar_type() == at::kByte &&
                gather_scratch->is_contiguous() &&
                gather_scratch->device() == swa_cache.device());
    p.gather_scratch = gather_scratch->data_ptr<uint8_t>();
  }
#endif
  p.prof = nullptr;
  if (prof.has_value()) {
    TORCH_CHECK(prof->scalar_type() == at::kLong && prof->is_contiguous());
    p.prof = reinterpret_cast<uint64_t*>(prof->data_ptr());
  }

  const c10::cuda::CUDAGuard guard(swa_cache.device());
  const int dev = swa_cache.get_device();
#ifdef BH_FRONT_VARIANTS
  static int sms[64] = {}, smem[64] = {}, smem_var[64] = {}, majors[64] = {};
#else
  static int sms[64] = {}, smem[64] = {};
#endif
  if (!sms[dev]) {
    int major = 0;
    C10_CUDA_CHECK(
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
#ifdef BH_FRONT_VARIANTS
    majors[dev] = major;
    smem_var[dev] =
        major >= 9 ? Layout<true, true>::kTotal : Layout<false, true>::kTotal;
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        back_half_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
        smem_var[dev]));
#endif
    smem[dev] = major >= 9 ? Layout<true>::kTotal : Layout<false>::kTotal;
    C10_CUDA_CHECK(cudaFuncSetAttribute(
#ifdef BH_FRONT_VARIANTS
        back_half_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
#else
        back_half_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
#endif
        smem[dev]));
    C10_CUDA_CHECK(
        cudaDeviceGetAttribute(&sms[dev], cudaDevAttrMultiProcessorCount, dev));
  }
  TORCH_CHECK(
      !prof.has_value() || prof->numel() >= int64_t(sms[dev]) * kProfPoints * 2,
      "back_half: prof needs [num_sms, 17, 2]");
#ifdef BH_TAIL_ONLY
  TORCH_CHECK(!prof_tail.has_value() || prof_tail->numel() >= sms[dev] * 2);
#endif
#ifdef BH_FRONT_VARIANTS
  TORCH_CHECK(!prof_tail.has_value() || prof_tail->numel() >= sms[dev] * 2);
  if (majors[dev] < 9 && (front_variant & 1))
    TORCH_CHECK(gather_scratch.has_value() &&
                gather_scratch->numel() >=
                    int64_t(sms[dev]) * (Layout<false, true>::kGEnd -
                                         Layout<false, true>::kGRec));
  if (front_variant || p.prof_tail)
    back_half_kernel<true><<<sms[dev], kThreads, smem_var[dev],
                             c10::cuda::getCurrentCUDAStream()>>>(p);
  else
    back_half_kernel<false>
        <<<sms[dev], kThreads, smem[dev], c10::cuda::getCurrentCUDAStream()>>>(
            p);
#else
  back_half_kernel<<<sms[dev], kThreads, smem[dev],
                     c10::cuda::getCurrentCUDAStream()>>>(p);
#endif
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

pybind11::dict build_info(int dev) {
  const c10::cuda::CUDAGuard guard(c10::Device(c10::kCUDA, dev));
  int major = 0;
  C10_CUDA_CHECK(
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
#ifdef BH_FRONT_VARIANTS
  auto kernel = back_half_kernel<true>;
  const int bytes =
      major >= 9 ? Layout<true, true>::kTotal : Layout<false, true>::kTotal;
#else
  auto kernel = back_half_kernel;
  const int bytes = major >= 9 ? Layout<true>::kTotal : Layout<false>::kTotal;
#endif
  C10_CUDA_CHECK(cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
  cudaFuncAttributes attrs{};
  C10_CUDA_CHECK(cudaFuncGetAttributes(&attrs, kernel));
  int blocks = 0;
  C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &blocks, kernel, kThreads, bytes));
  pybind11::dict info;
  info["dynamic_smem_bytes"] = bytes;
  info["static_smem_bytes"] = attrs.sharedSizeBytes;
  info["blocks_per_sm"] = blocks;
  info["registers"] = attrs.numRegs;
  info["local_bytes"] = attrs.localSizeBytes;
  info["binary_version"] = attrs.binaryVersion;
  return info;
}

}  // namespace attn_back_half

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("run", &attn_back_half::run);
  m.def("build_info", &attn_back_half::build_info);
}
