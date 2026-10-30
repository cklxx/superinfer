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

#include "topk_select.cuh"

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
// Candidate-consuming indexer in the launch (24, 28, 32, 36): replicated
// wq_b 4096 rows and weights_proj 32 rows, 32 x 128 index heads, top 512 of
// 2048 candidate blocks of 8 positions.
constexpr int kIHeads = 32, kIDim = 128, kIQ = kIHeads * kIDim;
constexpr int kIQbTiles = kIQ / 16;
constexpr int kICand = 2048, kICandBlock = 8, kISlots = kICand * kICandBlock;
constexpr int kITopK = 512;
constexpr int kIWarpBlocks = 16, kIChunkBlocks = kWarps * kIWarpBlocks;
constexpr int kIChunks = kICand / kIChunkBlocks;
constexpr int kIPer = kISlots / kThreads;
constexpr int kISmem = kISlots * 4;
constexpr float kLog2e = 1.4426950408889634f;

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
  // indexer: wq_b tiles, weights_proj rows, index-Q tasks, per-row top-k
  // ready, per-row scoring tickets
  kCntIQ = kMaxT + 7,
  kCntIW = kMaxT + 8,
  kCntIQ8 = kMaxT + 9,
  kCntTk = kMaxT + 10,
  kCntTicket = kCntTk + kMaxT,
  // compressor: kv rows done, this step's compressed records written
  kCntCmp = kCntTicket + kMaxT,
  kCntLat = kCntCmp + 1,
  kNumCounters = kCntLat + 1
};

template <bool kStage>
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
  static constexpr int kBar = kU + ((kUSize + 15) / 16) * 16;
  static constexpr int kTotal = kBar + 32 > kISmem ? kBar + 32 : kISmem;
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
  // The indexer's top-k keys, from offset 0, after wq_b and before wo_a.
  static_assert(!kStage || kISmem <= kBar);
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
  // 0: the whole launch; 1: up to the SWA MLA tasks; 2: the compressed MLA
  // tasks through wo_b (after the indexer's top-k, from a side stream).
  int phase;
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
  // Indexer (widx != nullptr, with the front half): writes topk itself.
  const uint8_t* widx;
  const bf16* wproj;
  const float* ics;
  int64_t ics_st;
  float iwscale;
  const uint8_t* ikc;
  int64_t ik_page;
  int ik_bs;
  const int* ibt;
  int64_t ibt_st;
  int irows;
  const int* ilens;
  const int* cand;
  int64_t cand_st;
  int* topk_w;
  bf16* ws_iq;
  bf16* ws_iw;
  uint8_t* ws_iq8;
  float* ws_iw32;
  float* ws_ilog;
  // Compressor, ratio 1 (cw != nullptr, with the front half): kv = x cw^T in
  // fp32, RMSNorm, the bf16 latent's record into cmp_w at cslot; index K =
  // k_norm(wk latent), RoPE (ics), e4m3 and an fp32 scale into ikw at islot.
  const bf16* cw;
  const bf16* cnorm_w;
  float ceps;
  uint8_t* cmp_w;
  const int64_t* cslot;
  const bf16* wk;
  const bf16* knorm_w;
  float keps;
  uint8_t* ikw;
  int64_t ikw_page;
  int ikw_bs;
  const int64_t* islot;
  float* ws_ckv;
  bf16* ws_lat;
  bf16* ws_kpre;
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

__device__ __forceinline__ int ld_cg_s32(const int* p) {
  int v;
  asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ float ld_cg_f32(const float* p) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
  return v;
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
      count += __syncthreads_count(i < p.topk_k &&
                                   ld_cg_s32(p.topk + t * p.topk_st + i) >= 0);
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
        int local = ld_cg_s32(p.topk + t * p.topk_st + i);
        if (local >= 0) {
          blk = p.bt[p.tok2req[t] * p.bt_st + local / p.cmp_page];
          off = local % p.cmp_page;
        }
      }
    }
  }
}

// With the front half, the K gather waits for this step's SWA record and
// runs before the wait for Q.
template <bool kStage>
__device__ void mla_task(const Params& p, uint8_t* sU, int t, int c,
                         int key_blk, int key_off) {
  using L = Layout<kStage>;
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
  if (p.x) {
    wait_count(p.cnt + kCntKV, 1);
    if (p.cw && cmp) wait_count(p.cnt + kCntLat, 1);
  } else {
    load_q();
  }
  __syncthreads();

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
      v[r] = ld_cg_v4(block + sOff[j] * kRecData + col);
      if (ch < kNope / 16)
        e[r] =
            ld_cg_u8(block + page * kRecData + sOff[j] * kRecScales + ch / 4);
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

// A 584 B record from lane L's normalized bf16 dims [16 L, 16 L + 16) of a
// token, as the KV half of vLLM's fused_deepseek_v4_qnorm_rope_kv_rope_quant_
// insert (kv_mxfp8 off) and rope_quant_insert write it: GPT-J RoPE at pos,
// bf16, UE8M0 scale a 64-dim block, e4m3 NoPE + bf16 RoPE dims.
__device__ void put_record(const Params& p, float (&e)[16], int64_t pos,
                           int64_t slot, uint8_t* cache, int64_t bs, int page) {
  const int lane = threadIdx.x % 32, d0 = lane * 16;
  if (d0 >= kNope) {
    const float* cs = p.cs + pos * p.cs_st;
#pragma unroll
    for (int i = 0; i < 16; i += 2) {
      const int j = (d0 - kNope + i) / 2;
      const float c = cs[j], sn = cs[kHalfRope + j];
      const float xe = e[i], xo = e[i + 1];
      e[i] = __bfloat162float(__float2bfloat16_rn(xe * c - xo * sn));
      e[i + 1] = __bfloat162float(__float2bfloat16_rn(xe * sn + xo * c));
    }
  }
  float am = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) am = fmaxf(am, fabsf(e[i]));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
  const float ex = ceilf(log2f(fmaxf(am, 1e-4f) / 448.f));
  const float inv = exp2f(-ex);
  if (slot < 0) return;
  uint8_t* base = cache + (slot / page) * bs;
  const int off = int(slot % page);
  uint8_t* rec = base + off * kRecData;
  uint8_t* sc = base + page * kRecData + off * kRecScales;
  if (d0 < kNope) {
    uint8_t b8[16];
#pragma unroll
    for (int i = 0; i < 16; ++i)
      b8[i] = __nv_cvt_float_to_fp8(fminf(fmaxf(e[i] * inv, -448.f), 448.f),
                                    __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<uint4*>(rec + d0) = *reinterpret_cast<const uint4*>(b8);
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

// This step's SWA record per token: the kv RMSNorm above, then put_record.
// Warp t writes token t.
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
    put_record(p, e, p.pos[t], p.slot[t], p.swa_w, p.swa_bs, p.swa_page);
  }
  signal(p.cnt + kCntKV);
}

// fp32 sums of rows [0, T) of x (stride x_st) against the bf16 row w of
// length K, on one warp, lane-strided by 8.
template <int K>
__device__ __forceinline__ void bf16_row(const bf16* w, const bf16* x, int x_st,
                                         int T, float (&acc)[kMaxT]) {
  const int lane = threadIdx.x % 32;
  for (int k = lane * 8; k < K; k += 256) {
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w + k));
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
    for (int t = 0; t < kMaxT; ++t) {
      if (t >= T) break;
      const uint4 xv = *reinterpret_cast<const uint4*>(x + t * x_st + k);
      const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 a = __bfloat1622float2(w2[i]),
                     b = __bfloat1622float2(x2[i]);
        acc[t] = fmaf(a.x, b.x, acc[t]);
        acc[t] = fmaf(a.y, b.y, acc[t]);
      }
    }
  }
#pragma unroll
  for (int t = 0; t < kMaxT; ++t) acc[t] = warp_sum(acc[t]);
}

// The compressor's kv rows (bf16 [512, 5120], unquantized, replicated) as
// torch.mm(x, w.T, out_dtype=fp32) defines them: a warp a row over CTAs
// [0, G - 1), fp32 into ws_ckv.
__device__ void cmp_rows(const Params& p, const bf16* sX) {
  const int G = gridDim.x, b = blockIdx.x, warp = threadIdx.x / 32;
  int n = 0;
  for (int r0 = b * kWarps; r0 < kDim; r0 += (G - 1) * kWarps) {
    const int r = r0 + warp;
    if (r < kDim) {
      float acc[kMaxT] = {};
      bf16_row<kHidden>(p.cw + int64_t(r) * kHidden, sX, kXStride, p.T, acc);
      if (threadIdx.x % 32 == 0)
        for (int t = 0; t < p.T; ++t) p.ws_ckv[t * kDim + r] = acc[t];
    }
    n += min(kWarps, kDim - r0);
  }
  if (n) signal(p.cnt + kCntCmp, n);
}

// One CTA, once the kv rows are in: vLLM's fused_save_compress_norm (ratio
// 1: RMSNorm of the fp32 kv, bf16 latent) and rope_quant_insert per token,
// then the indexer's _produce_k: wk (bf16 [128, 512]) on the latent, bf16,
// and indexer_k_norm_rope_store (k_norm, bf16, GPT-J RoPE on dims 64-127,
// bf16, one e4m3 block of 128 with an fp32 power-of-two scale).
__device__ void latent_task(const Params& p) {
  wait_count(p.cnt + kCntCmp, kDim);
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  if (warp < p.T) {
    const int t = warp, d0 = lane * 16;
    float e[16];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 16; i += 2) {
      const float2 v = ld_cg_f2(p.ws_ckv + t * kDim + d0 + i);
      e[i] = v.x;
      e[i + 1] = v.y;
      ss += v.x * v.x + v.y * v.y;
    }
    const float rrms = rsqrtf(warp_sum(ss) / kDim + p.ceps);
    uint32_t w[8];
#pragma unroll
    for (int i = 0; i < 16; ++i)
      e[i] = __bfloat162float(__float2bfloat16_rn(
          e[i] * rrms * __bfloat162float(p.cnorm_w[d0 + i])));
#pragma unroll
    for (int i = 0; i < 8; ++i) w[i] = pack_bf16x2(e[2 * i], e[2 * i + 1]);
    uint4* lat = reinterpret_cast<uint4*>(p.ws_lat + t * kDim + d0);
    lat[0] = make_uint4(w[0], w[1], w[2], w[3]);
    lat[1] = make_uint4(w[4], w[5], w[6], w[7]);
    put_record(p, e, p.pos[t], p.cslot[t], p.cmp_w, p.cmp_bs, p.cmp_page);
  }
  signal(p.cnt + kCntLat);

  for (int r = warp; r < kIDim; r += kWarps) {
    float acc[kMaxT] = {};
    bf16_row<kDim>(p.wk + r * kDim, p.ws_lat, kDim, p.T, acc);
    if (lane == 0)
      for (int t = 0; t < p.T; ++t)
        p.ws_kpre[t * kIDim + r] = __float2bfloat16_rn(acc[t]);
  }
  __syncthreads();
  if (warp < p.T) {
    const int t = warp, d = lane * 4;
    float v[4];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[i] = __bfloat162float(p.ws_kpre[t * kIDim + d + i]);
      ss += v[i] * v[i];
    }
    const float rrms = rsqrtf(warp_sum(ss) / kIDim + p.keps);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      v[i] = __bfloat162float(__float2bfloat16_rn(
          v[i] * rrms * __bfloat162float(p.knorm_w[d + i])));
    if (d >= kIDim / 2) {
      const float* cs = p.ics + p.pos[t] * p.ics_st;
#pragma unroll
      for (int i = 0; i < 4; i += 2) {
        const int j = (d - kIDim / 2 + i) / 2;
        const float c = cs[j], sn = cs[kIDim / 4 + j];
        const float xe = v[i], xo = v[i + 1];
        v[i] = __bfloat162float(__float2bfloat16_rn(xe * c - xo * sn));
        v[i + 1] = __bfloat162float(__float2bfloat16_rn(xo * c + xe * sn));
      }
    }
    float am =
        fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float ex = ceilf(log2f(fmaxf(am, 1e-4f) / 448.f));
    const float inv = exp2f(-ex);
    const int64_t slot = p.islot[t];
    if (slot >= 0) {
      uint8_t* page = p.ikw + (slot / p.ikw_bs) * p.ikw_page;
      const int off = int(slot % p.ikw_bs);
      uint8_t b8[4];
#pragma unroll
      for (int i = 0; i < 4; ++i)
        b8[i] = __nv_cvt_float_to_fp8(fminf(fmaxf(v[i] * inv, -448.f), 448.f),
                                      __NV_SATFINITE, __NV_E4M3);
      *reinterpret_cast<uint32_t*>(page + off * kIDim + d) =
          *reinterpret_cast<const uint32_t*>(b8);
      if (lane == 0)
        *reinterpret_cast<float*>(page + p.ikw_bs * kIDim + off * 4) =
            exp2f(ex);
    }
  }
}

// ----------------------------------------------------------------- kernel
// ---------------------------------------------------------------- indexer
// weights_proj (bf16 [32, 5120], unquantized) for 8 rows: warp w of this CTA
// takes row `row`, fp32 sums of x (shared, [8][kXStride]) rounded to bf16 as
// cuBLAS writes them.
__device__ void idx_wproj_row(const Params& p, const bf16* sX, int row) {
  float acc[kMaxT] = {};
  bf16_row<kHidden>(p.wproj + int64_t(row) * kHidden, sX, kXStride, p.T, acc);
  if (threadIdx.x % 32 == 0)
    for (int t = 0; t < p.T; ++t)
      p.ws_iw[t * kIHeads + row] = __float2bfloat16_rn(acc[t]);
}

// vLLM's IndexerQFp8Kernel for (token t, head h) on one warp: GPT-J RoPE on
// dims 64-127 in fp32, bf16; scale 2^ceil(log2(max(amax, 1e-4) / 448)); e4m3
// q; weight = w * iwscale * scale.
__device__ void idx_q_task(const Params& p, int t, int h) {
  const int lane = threadIdx.x % 32, d = lane * 4;
  const bf16* q = p.ws_iq + int64_t(t) * kIQ + h * kIDim + d;
  const float2 a = ld_cg_bf16x2(q), b = ld_cg_bf16x2(q + 2);
  float v[4] = {a.x, a.y, b.x, b.y};
  if (d >= kIDim / 2) {
    const float* cs = p.ics + p.pos[t] * p.ics_st;
#pragma unroll
    for (int i = 0; i < 4; i += 2) {
      const int j = (d - kIDim / 2 + i) / 2;
      const float c = cs[j], s = cs[kIDim / 4 + j];
      const float x0 = v[i], x1 = v[i + 1];
      v[i] = __bfloat162float(__float2bfloat16_rn(x0 * c - x1 * s));
      v[i + 1] = __bfloat162float(__float2bfloat16_rn(x0 * s + x1 * c));
    }
  }
  float am =
      fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
  const uint32_t e =
      ((__float_as_uint(fmaxf(am, 1e-4f) * (1.0f / 448.0f)) + 0x7FFFFFu) >>
       23) &
      0xFFu;
  const float sc = __uint_as_float(e << 23),
              inv = __uint_as_float((254u - e) << 23);
  const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(
      make_float2(v[0] * inv, v[1] * inv), __NV_SATFINITE, __NV_E4M3);
  const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(
      make_float2(v[2] * inv, v[3] * inv), __NV_SATFINITE, __NV_E4M3);
  *reinterpret_cast<uint32_t*>(p.ws_iq8 + (int64_t(t) * kIHeads + h) * kIDim +
                               d) = uint32_t(lo) | (uint32_t(hi) << 16);
  if (lane == 0) {
    const float w = __bfloat162float(p.ws_iw[t * kIHeads + h]);
    p.ws_iw32[t * kIHeads + h] = w * p.iwscale * sc;
  }
}

__device__ __forceinline__ void mma_f16(float (&d)[4], const uint32_t (&a)[4],
                                        uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Four e4m3 (exact in f16) -> two f16x2: bytes 0-1, bytes 2-3.
__device__ __forceinline__ uint2 e4m3x4_f16(uint32_t v) {
  const __half2_raw lo =
      __nv_cvt_fp8x2_to_halfraw2(__nv_fp8x2_storage_t(v & 0xffffu), __NV_E4M3);
  const __half2_raw hi =
      __nv_cvt_fp8x2_to_halfraw2(__nv_fp8x2_storage_t(v >> 16), __NV_E4M3);
  return make_uint2(*reinterpret_cast<const uint32_t*>(&lo),
                    *reinterpret_cast<const uint32_t*>(&hi));
}

__device__ __forceinline__ const uint8_t* idx_page(const Params& p, int req,
                                                   int pos) {
  return p.ikc + int64_t(p.ibt[req * p.ibt_st + pos / p.ik_bs]) * p.ik_page;
}

// indexer.cu's scoring on one warp: kIWarpBlocks candidate blocks of row
// `row` from slot0, logit = k_scale * sum_h w_h * ReLU(q_h . k) (exact f16
// mma sums), -inf for padding and future positions.
__device__ void idx_score(const Params& p, int row, int slot0) {
  const int lane = threadIdx.x % 32, g = lane / 4, c4 = lane % 4;
  const int len = p.ilens[row], req = row / p.irows;
  uint32_t a[2][8][4];
  const uint8_t* qr = p.ws_iq8 + int64_t(row) * kIQ;
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const uint8_t* q0 = qr + (mt * 16 + g) * kIDim + ks * 16 + c4 * 4;
      const uint2 r0 = e4m3x4_f16(ld_cg_s32(reinterpret_cast<const int*>(q0)));
      const uint2 r8 =
          e4m3x4_f16(ld_cg_s32(reinterpret_cast<const int*>(q0 + 8 * kIDim)));
      a[mt][ks][0] = r0.x;
      a[mt][ks][1] = r8.x;
      a[mt][ks][2] = r0.y;
      a[mt][ks][3] = r8.y;
    }
  const float* wr = p.ws_iw32 + row * kIHeads;
  const float w0 = ld_cg_f32(wr + g), w1 = ld_cg_f32(wr + g + 8),
              w2 = ld_cg_f32(wr + g + 16), w3 = ld_cg_f32(wr + g + 24);
  float* lr = p.ws_ilog + int64_t(row) * kISlots;
  for (int i = 0; i < kIWarpBlocks; ++i) {
    const int slot = slot0 + i;
    const int cb = __ldg(p.cand + row * p.cand_st + slot);
    if (cb < 0 || cb * kICandBlock >= len) {
      if (lane < kICandBlock) lr[slot * kICandBlock + lane] = -INFINITY;
      continue;
    }
    const int pos = cb * kICandBlock + g;
    uint32_t bv[8] = {};
    if (pos < len) {
      const uint8_t* kv =
          idx_page(p, req, pos) + int64_t(pos % p.ik_bs) * kIDim + c4 * 4;
#pragma unroll
      for (int ks = 0; ks < 8; ++ks)
        bv[ks] = __ldg(reinterpret_cast<const uint32_t*>(kv + ks * 16));
    }
    float kscale[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int pj = cb * kICandBlock + 2 * c4 + j;
      kscale[j] = pj < len
                      ? __ldg(reinterpret_cast<const float*>(
                            idx_page(p, req, pj) + int64_t(p.ik_bs) * kIDim +
                            int64_t(pj % p.ik_bs) * 4))
                      : 0.f;
    }
    float acc[2][4] = {};
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const uint2 bf = e4m3x4_f16(bv[ks]);
        mma_f16(acc[mt], a[mt][ks], bf.x, bf.y);
      }
    float sum[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      sum[j] = w0 * fmaxf(acc[0][j], 0.f) + w1 * fmaxf(acc[0][j + 2], 0.f) +
               w2 * fmaxf(acc[1][j], 0.f) + w3 * fmaxf(acc[1][j + 2], 0.f);
#pragma unroll
      for (int o = 4; o < 32; o <<= 1)
        sum[j] += __shfl_xor_sync(0xffffffffu, sum[j], o);
    }
    if (g == 0) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int col = 2 * c4 + j;
        lr[slot * kICandBlock + col] =
            cb * kICandBlock + col < len ? sum[j] * kscale[j] : -INFINITY;
      }
    }
  }
}

// indexer.cu's selection: the row's top 512 of its 16384 logits by radix
// select in shared memory (keys), request-local positions in position order,
// -1 padded, into the layer's top-k row.
__device__ void idx_select(const Params& p, int row, uint32_t* keys) {
  __shared__ topk::Smem<1> s;
  const int t = threadIdx.x;
  const float* lr = p.ws_ilog + int64_t(row) * kISlots;
  static_assert(kIPer % 4 == 0);
#pragma unroll 4
  for (int i = 0; i < kIPer; i += 4) {
    const uint4 v4 = ld_cg_v4(lr + t * kIPer + i);
    const uint32_t u[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float v = __uint_as_float(u[j]);
      const bool ok = v != -INFINITY;
      keys[(i + j) * kThreads + t] = ok ? topk::order_key(v) : 0u;
    }
  }
  int* out = p.topk_w + row * p.topk_st;
  const int* cand = p.cand + row * p.cand_st;
  topk::select<1, kThreads, kWarps>(
      keys, kIPer, {kITopK}, {}, s, [&](int, int e, int at) {
        out[at] = __ldg(cand + e / kICandBlock) * kICandBlock + e % kICandBlock;
      });
  const int k = s.k[0];
  for (int i = k + t; i < p.topk_k; i += kThreads) out[i] = -1;
}

// The indexer between wq_b and the MLA: index-Q tasks (a warp each), then
// the scoring tasks (row, chunk); a row's last scoring CTA selects its top-k
// and publishes it for the row's compressed MLA tasks.
__device__ void idx_q_stage(const Params& p) {
  const int G = gridDim.x, b = blockIdx.x, warp = threadIdx.x / 32;
  const int nq = p.T * kIHeads;
  if (b * kWarps < nq) {
    wait_count(p.cnt + kCntIQ, kIQbTiles);
    wait_count(p.cnt + kCntIW, kIHeads);
    int n = 0;
    for (int i = b * kWarps; i < nq; i += G * kWarps) {
      if (i + warp < nq)
        idx_q_task(p, (i + warp) / kIHeads, (i + warp) % kIHeads);
      n += min(kWarps, nq - i);
    }
    signal(p.cnt + kCntIQ8, n);
  }
}

__device__ void idx_score_stage(const Params& p, uint8_t* smem) {
  const int G = gridDim.x, b = blockIdx.x, warp = threadIdx.x / 32;
  const int nq = p.T * kIHeads;
  for (int s = b; s < p.T * kIChunks; s += G) {
    const int row = s / kIChunks, chunk = s % kIChunks;
    wait_count(p.cnt + kCntIQ8, nq);
    idx_score(p, row, chunk * kIChunkBlocks + warp * kIWarpBlocks);
    signal(p.cnt + kCntTicket + row);
  }
  // Row r's select runs on CTA G-1-r, so selects run side by side instead of
  // queueing behind the scoring tasks of whichever CTA scored last.
  for (int row = G - 1 - b; row < p.T; row += G) {
    wait_count(p.cnt + kCntTicket + row, kIChunks);
    idx_select(p, row, reinterpret_cast<uint32_t*>(smem));
    signal(p.cnt + kCntTk + row);
  }
}

__device__ void idx_stage(const Params& p, uint8_t* smem) {
  idx_q_stage(p);
  idx_score_stage(p, smem);
}

// kIndex: an indexer layer's work in the launch (p.widx, p.cw). A separate
// instantiation, so the other layers run without its code.
template <bool kIndex>
__global__ void __launch_bounds__(kThreads, 1)
    back_half_kernel(const Params p) {
  constexpr bool kStage = BH_STAGE;
  using L = Layout<kStage>;
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* sWa = smem + L::kWa;
  uint8_t* sU = smem + L::kU;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + L::kBar);
  const int G = gridDim.x, b = blockIdx.x, tid = threadIdx.x;
  const int nc = p.nsw + p.ncmp, nA2 = p.T * kHeads;
  // This launch's MLA tasks: chunks [c0, c0 + ncp) of every row.
  const int c0 = p.phase == 2 ? p.nsw : 0;
  const int ncp = p.phase == 1 ? p.nsw : p.phase == 2 ? p.ncmp : nc;
  const int nA = p.T * ncp;
  mark(p, 0);

  if constexpr (kStage) {
    if (tid == 0) {
      for (int i = 0; i < 4; ++i) mbar_init(&bars[i]);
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
  if (p.early_weights || p.phase == 2) issue_weights();

  // The MLA's key indices depend on neither half: with the front half, the
  // first task's resolve at launch, beside fused_wqa_wkv's weight stream.
  int key_blk = -1, key_off = 0;
  // With the indexer, compressed tasks resolve their keys once the row's
  // top-k is out.
  const bool first_keys =
      p.x && p.phase != 2 && b < nA && !(kIndex && c0 + b % ncp >= p.nsw);
  if (first_keys) mla_keys(p, b / ncp, c0 + b % ncp, key_blk, key_off);
  if (p.x && p.phase != 2) {
    // fused_wqa_wkv is first on the critical path: this CTA's tile into
    // shared memory now, its wq_b tiles into L2 once that tile is in.
    // wq_b tiles: the indexer's 256 first (its chain to the top-k is the
    // longer one), then the main 512.
    const int nI = kIndex ? kIQbTiles : 0, nQ = nI + kQbTiles;
    auto qb_tile = [&](int j) {
      return j < nI ? p.widx + int64_t(j) * kQbTileBytes
                    : p.wqb + int64_t(j - nI) * kQbTileBytes;
    };
    auto prefetch_wqb = [&] {
      if (kStage && tid == 0)
        for (int j = b; j < nQ; j += G) prefetch_l2(qb_tile(j), kQbTileBytes);
    };
    if (kStage && tid == 0 && b < kF1Tiles) {
      mbar_expect(&bars[2], kF1TileBytes);
      bulk_g2s(smem + L::kF1W, p.wqkv + int64_t(b) * kF1TileBytes, kF1TileBytes,
               &bars[2]);
    }
    if (b >= kF1Tiles) prefetch_wqb();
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
    if (kIndex && p.cw && b < G - 1 && b * kWarps < kDim) {
      if (b >= kF1Tiles) load_act(sX, kXStride, p.x, p.x_st, kHidden, p.T);
      cmp_rows(p, sX);
    }
    if (kIndex && b >= G - 5 && b < G - 1) {
      // weights_proj: 32 rows on the warps of CTAs G-5 .. G-2.
      bf16* sX = reinterpret_cast<bf16*>(smem + L::kX);
      if (b >= kF1Tiles) load_act(sX, kXStride, p.x, p.x_st, kHidden, p.T);
      idx_wproj_row(p, sX, (b - (G - 5)) * kWarps + tid / 32);
      signal(p.cnt + kCntIW, kWarps);
    }
    if (b == G - 1) {
      kv_insert_task(p);
      if (kIndex && p.cw) latent_task(p);
    }

    bf16* sQr = reinterpret_cast<bf16*>(smem + L::kQr);
    int qb_phase = 0;
    bool normed = false;
    for (int j0 = b; j0 < nQ; j0 += G * kQbBatch) {
      int n = 0, ni = 0;
      for (int j = j0; j < nQ && n < kQbBatch; j += G) ni += j < nI, ++n;
      if constexpr (kStage) {
        __syncthreads();
        fence_proxy_async();
        if (tid == 0) {
          mbar_expect(&bars[3], n * kQbTileBytes);
          for (int k = 0; k < n; ++k)
            bulk_g2s(smem + L::kQbW + k * kQbTileBytes, qb_tile(j0 + k * G),
                     kQbTileBytes, &bars[3]);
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
        const int j = j0 + k * G;
        const uint8_t* tile =
            kStage ? smem + L::kQbW + k * kQbTileBytes : qb_tile(j);
        if (k) __syncthreads();
        gemv_tile<kQLora>(tile, sQr, kQrStride,
                          reinterpret_cast<float*>(smem + L::kRedQ),
                          j < nI ? p.ws_iq + j * 16 : p.ws_q + (j - nI) * 16,
                          j < nI ? kIQ : kHeads * kDim, p.T);
      }
      if (ni) signal(p.cnt + kCntIQ, ni);
      if (n > ni) signal(p.cnt + kCntQ, n - ni);
    }
    mark(p, 16);
    if constexpr (kIndex) idx_stage(p, smem);
  }

  for (int a = b; a < nA; a += G) {
    const int t = a / ncp, c = c0 + a % ncp;
    if (a != b || !first_keys) {
      if (kIndex && c >= p.nsw) wait_count(p.cnt + kCntTk + t, 1);
      mla_keys(p, t, c, key_blk, key_off);
    }
    mla_task<kStage>(p, sU, t, c, key_blk, key_off);
  }
  // Phase 1 leaves its counters for phase 2, which zeroes them at its end.
  if (p.phase == 1) return;
  if (!p.early_weights && p.phase != 2) issue_weights();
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
  }
}

// The C1i indexer as its own kernel, on a side stream beside phase 1 of the
// layer launch: wq_a (the q rows of fused_wqa_wkv), q norm, the index wq_b
// tiles and weights_proj, then idx_stage (index-Q tasks, candidate scoring,
// each row's top 512 into the layer's top-k). Own workspace and counters.
// Shared memory: x, then (over it) the normed q_lora, then the top-k keys.
constexpr int kSideRed = kMaxT * kXStride * 2;
constexpr int kSideSmem =
    kSideRed + kWarps * 32 * 16 > kISmem ? kSideRed + kWarps * 32 * 16 : kISmem;

// All threads: bytes [src, src + bytes) into L2 (bulk on SM90, else by line).
__device__ __forceinline__ void prefetch_l2_all(const void* src, int bytes) {
#if BH_STAGE
  if (threadIdx.x == 0) prefetch_l2(src, bytes);
#else
  for (int i = threadIdx.x * 128; i < bytes; i += kThreads * 128)
    asm volatile("prefetch.global.L2 [%0];" ::"l"(
        static_cast<const uint8_t*>(src) + i));
#endif
}

__global__ void __launch_bounds__(kThreads, 1) index_side_kernel(const Params p) {
  extern __shared__ __align__(128) uint8_t smem[];
  const int G = gridDim.x, b = blockIdx.x, tid = threadIdx.x;
  constexpr int kQTiles = kQLora / 16;
  bf16* sX = reinterpret_cast<bf16*>(smem);
  bf16* sQr = reinterpret_cast<bf16*>(smem);
  float* red = reinterpret_cast<float*>(smem + kSideRed);
  // Every weight this CTA streams, into L2 at once: the tiles below would
  // otherwise each wait their own HBM round trips on few CTAs.
  for (int j = b; j < kQTiles; j += G)
    prefetch_l2_all(p.wqkv + int64_t(j) * kF1TileBytes, kF1TileBytes);
  for (int j = b; j < kIQbTiles; j += G)
    prefetch_l2_all(p.widx + int64_t(j) * kQbTileBytes, kQbTileBytes);
  for (int r0 = (G - 1 - b) * kWarps; r0 < kIHeads; r0 += G * kWarps)
    prefetch_l2_all(p.wproj + int64_t(r0) * kHidden,
                    min(kWarps, kIHeads - r0) * kHidden * 2);
  mark(p, 0);
  load_act(sX, kXStride, p.x, p.x_st, kHidden, p.T);
  mark(p, 1);
  for (int j = b; j < kQTiles; j += G) {
    __syncthreads();
    gemv_tile<kHidden>(p.wqkv + int64_t(j) * kF1TileBytes, sX, kXStride, red,
                       p.ws_qkv + j * 16, kQkv, p.T);
    signal(p.cnt + kCntF1);
  }
  mark(p, 2);
  for (int r0 = (G - 1 - b) * kWarps; r0 < kIHeads; r0 += G * kWarps) {
    if (r0 + tid / 32 < kIHeads) idx_wproj_row(p, sX, r0 + tid / 32);
    signal(p.cnt + kCntIW, min(kWarps, kIHeads - r0));
  }
  mark(p, 3);
  if (b < kIQbTiles) {
    wait_count(p.cnt + kCntF1, kQTiles);
    __syncthreads();
    qr_rmsnorm(sQr, p);
    mark(p, 4);
    for (int j = b; j < kIQbTiles; j += G) {
      __syncthreads();
      gemv_tile<kQLora>(p.widx + int64_t(j) * kQbTileBytes, sQr, kQrStride, red,
                        p.ws_iq + j * 16, kIQ, p.T);
      signal(p.cnt + kCntIQ);
    }
  }
  mark(p, 5);
  __syncthreads();
  idx_q_stage(p);
  mark(p, 6);
  idx_score_stage(p, smem);
  mark(p, 7);
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    if (atomicAdd(p.cnt + kCntDone, 1) == G - 1) {
      for (int i = 0; i < kNumCounters; ++i) p.cnt[i] = 0;
      __threadfence();
    }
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
         c10::optional<torch::Tensor> widx, c10::optional<torch::Tensor> wproj,
         c10::optional<torch::Tensor> idx_cos_sin, double iwscale,
         c10::optional<torch::Tensor> idx_cache,
         c10::optional<torch::Tensor> idx_block_table, int64_t idx_rows,
         c10::optional<torch::Tensor> idx_lens,
         c10::optional<torch::Tensor> candidates,
         c10::optional<torch::Tensor> ws_idx_f32,
         c10::optional<torch::Tensor> ws_idx_u8,
         std::vector<torch::Tensor> source, double ceps, double keps,
         int64_t phase, int64_t grid) {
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
  TORCH_CHECK(ws_f32.numel() >=
              int64_t(kMaxT) * kMaxChunks * kHeads * (kDim + 2));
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
  if (widx.has_value()) {
    TORCH_CHECK(x.has_value() && cmp_cache.has_value(),
                "back_half: the indexer needs the front half and top-k");
    TORCH_CHECK(widx->numel() == int64_t(kIQbTiles) * kQbTileBytes);
    TORCH_CHECK(wproj->scalar_type() == at::kBFloat16 &&
                wproj->is_contiguous() && wproj->size(0) == kIHeads &&
                wproj->size(1) == kHidden);
    TORCH_CHECK(idx_cos_sin->scalar_type() == at::kFloat &&
                idx_cos_sin->stride(1) == 1 &&
                idx_cos_sin->size(1) == kIDim / 2);
    TORCH_CHECK(idx_cache->scalar_type() == at::kByte &&
                idx_cache->dim() == 3 && idx_cache->size(2) == kIDim + 4);
    TORCH_CHECK(idx_block_table->scalar_type() == at::kInt &&
                idx_block_table->stride(1) == 1);
    TORCH_CHECK(idx_lens->scalar_type() == at::kInt &&
                idx_lens->is_contiguous() && idx_lens->numel() >= T);
    TORCH_CHECK(candidates->scalar_type() == at::kInt &&
                candidates->size(1) == kICand && candidates->stride(1) == 1);
    TORCH_CHECK(p.topk_k >= kITopK && topk->stride(1) == 1);
    TORCH_CHECK(ws_idx_f32->numel() >= int64_t(kMaxT) * (kISlots + kIHeads) &&
                ws_idx_u8->numel() >= int64_t(kMaxT) * kIQ);
    TORCH_CHECK(ws_bf16.numel() >=
                kMaxT * (2 * kHeads * kDim + kZ + kQkv + kIQ + kIHeads));
    p.widx = widx->data_ptr<uint8_t>();
    p.wproj = reinterpret_cast<const bf16*>(wproj->data_ptr());
    p.ics = idx_cos_sin->data_ptr<float>();
    p.ics_st = idx_cos_sin->stride(0);
    p.iwscale = float(iwscale);
    p.ikc = idx_cache->data_ptr<uint8_t>();
    p.ik_page = idx_cache->stride(0);
    p.ik_bs = idx_cache->size(1);
    p.ibt = idx_block_table->data_ptr<int>();
    p.ibt_st = idx_block_table->stride(0);
    p.irows = int(idx_rows);
    p.ilens = idx_lens->data_ptr<int>();
    p.cand = candidates->data_ptr<int>();
    p.cand_st = candidates->stride(0);
    p.topk_w = topk->data_ptr<int>();
    p.ws_iq = p.ws_q + kMaxT * kHeads * kDim;
    p.ws_iw = p.ws_iq + kMaxT * kIQ;
    p.ws_ilog = ws_idx_f32->data_ptr<float>();
    p.ws_iw32 = p.ws_ilog + int64_t(kMaxT) * kISlots;
    p.ws_iq8 = ws_idx_u8->data_ptr<uint8_t>();
  }
  if (!source.empty()) {
    // compressor weight, its norm weight, compressed slots, wk, k_norm
    // weight, index K cache, its slots, indexer cos_sin, then workspace:
    // fp32 kv [8, 512], bf16 latent [8, 512] + k_pre [8, 128].
    TORCH_CHECK(source.size() == 10 && x.has_value() && cmp_cache.has_value(),
                "back_half: the compressor needs the front half and a cache");
    const auto &cw = source[0], &cnorm = source[1], &cslot = source[2],
               &wk = source[3], &knorm = source[4], &ikc = source[5],
               &islot = source[6], &ics = source[7], &wsf = source[8],
               &wsh = source[9];
    auto bf = [](const torch::Tensor& t, int64_t n) {
      return t.scalar_type() == at::kBFloat16 && t.is_contiguous() &&
             t.numel() == n;
    };
    TORCH_CHECK(bf(cw, int64_t(kDim) * kHidden) && bf(cnorm, kDim) &&
                bf(wk, kIDim * kDim) && bf(knorm, kIDim));
    TORCH_CHECK(cslot.scalar_type() == at::kLong &&
                islot.scalar_type() == at::kLong && cslot.numel() >= T &&
                islot.numel() >= T);
    TORCH_CHECK(ikc.scalar_type() == at::kByte && ikc.dim() == 3 &&
                ikc.size(2) == kIDim + 4);
    TORCH_CHECK(ics.scalar_type() == at::kFloat && ics.stride(1) == 1 &&
                ics.size(1) == kIDim / 2);
    TORCH_CHECK(!widx.has_value() || idx_cos_sin->data_ptr() == ics.data_ptr());
    TORCH_CHECK(wsf.scalar_type() == at::kFloat &&
                wsf.numel() >= kMaxT * kDim &&
                wsh.scalar_type() == at::kBFloat16 &&
                wsh.numel() >= kMaxT * (kDim + kIDim));
    p.cw = reinterpret_cast<const bf16*>(cw.data_ptr());
    p.cnorm_w = reinterpret_cast<const bf16*>(cnorm.data_ptr());
    p.ceps = float(ceps);
    p.cmp_w = cmp_cache->data_ptr<uint8_t>();
    p.cslot = cslot.data_ptr<int64_t>();
    p.wk = reinterpret_cast<const bf16*>(wk.data_ptr());
    p.knorm_w = reinterpret_cast<const bf16*>(knorm.data_ptr());
    p.keps = float(keps);
    p.ikw = ikc.data_ptr<uint8_t>();
    p.ikw_page = ikc.stride(0);
    p.ikw_bs = ikc.size(1);
    p.islot = islot.data_ptr<int64_t>();
    p.ics = ics.data_ptr<float>();
    p.ics_st = ics.stride(0);
    p.ws_ckv = wsf.data_ptr<float>();
    p.ws_lat = reinterpret_cast<bf16*>(wsh.data_ptr());
    p.ws_kpre = p.ws_lat + kMaxT * kDim;
  }
  p.cnt = counters.data_ptr<int>();
  TORCH_CHECK(counters.numel() >= kNumCounters);
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.is_contiguous() &&
              out.size(-1) == kHidden);
  p.out = reinterpret_cast<bf16*>(out.data_ptr());
  p.T = int(T);
  p.early_weights = int(early_weights);
  TORCH_CHECK(phase >= 0 && phase <= 3, "back_half: phase 0..3");
  TORCH_CHECK(phase == 0 || (cmp_cache.has_value() && !source.size()),
              "back_half: phases split a compressed layer's MLA");
  TORCH_CHECK((phase == 3) == widx.has_value() || phase == 0,
              "back_half: the indexer runs alone in phase 3");
  p.phase = phase == 3 ? 0 : int(phase);
  p.prof = nullptr;
  if (prof.has_value()) {
    TORCH_CHECK(prof->scalar_type() == at::kLong && prof->is_contiguous());
    p.prof = reinterpret_cast<uint64_t*>(prof->data_ptr());
  }

  const c10::cuda::CUDAGuard guard(swa_cache.device());
  const int dev = swa_cache.get_device();
  static int sms[64] = {}, smem[64] = {};
  if (!sms[dev]) {
    int major = 0;
    C10_CUDA_CHECK(
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    smem[dev] = major >= 9 ? Layout<true>::kTotal : Layout<false>::kTotal;
    for (auto k : {back_half_kernel<false>, back_half_kernel<true>})
      C10_CUDA_CHECK(cudaFuncSetAttribute(
          k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem[dev]));
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        index_side_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
        kSideSmem));
    C10_CUDA_CHECK(
        cudaDeviceGetAttribute(&sms[dev], cudaDevAttrMultiProcessorCount, dev));
  }
  TORCH_CHECK(
      !prof.has_value() || prof->numel() >= int64_t(sms[dev]) * kProfPoints * 2,
      "back_half: prof needs [num_sms, 17, 2]");
  const int g = grid > 0 && grid < sms[dev] ? int(grid) : sms[dev];
  if (phase == 3) {
    TORCH_CHECK(grid > 0, "back_half: the side kernel needs its grid");
    index_side_kernel<<<g, kThreads, kSideSmem,
                        c10::cuda::getCurrentCUDAStream()>>>(p);
  } else {
    const auto kernel =
        p.widx || p.cw ? back_half_kernel<true> : back_half_kernel<false>;
    kernel<<<g, kThreads, smem[dev], c10::cuda::getCurrentCUDAStream()>>>(p);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace attn_back_half

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("run", &attn_back_half::run); }
