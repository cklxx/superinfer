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
constexpr float kLog2e = 1.4426950408889634f;

constexpr int kQStride = kDim + 8;
constexpr int kPStride = kKeys + 8;
constexpr int kOStride = kGroupWidth + 8;
constexpr int kZStride = kZ + 8;

constexpr int kProfPoints = 15;

enum {
  kCntA = 0,
  kCntA2 = kMaxT,
  kCntB = kMaxT + 2,
  kCntDone = kMaxT + 3,
  kNumCounters = 16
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
  static constexpr int kTotal = kBar + 16;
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

__device__ __forceinline__ void signal(int* p) {
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    red_release(p, 1);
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

// 8 B through L2 of data other CTAs of this launch wrote. Volatile with a
// memory clobber: __ldcg is an asm the compiler may hoist above the
// wait_count that orders it after the writes.
__device__ __forceinline__ float2 ld_cg_f2(const void* p) {
  float2 v;
  asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];"
               : "=f"(v.x), "=f"(v.y)
               : "l"(p)
               : "memory");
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
template <bool kStage>
__device__ void mla_task(const Params& p, uint8_t* sU, int t, int c) {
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

  // FlashMLA's rule: a key is live iff its index is not -1 and its position
  // is below the row's length; the compressed length counts the live local
  // indices (compute_global_topk_indices_and_lens), 0 on padding tokens.
  int count = 0;
  if (cmp) {
    for (int i0 = 0; i0 < p.topk_k; i0 += kThreads) {
      int i = i0 + tid;
      count +=
          __syncthreads_count(i < p.topk_k && p.topk[t * p.topk_st + i] >= 0);
    }
    if (!p.valid[t]) count = 0;
  }
  if (tid < kKeys) {
    int blk = -1, off = 0;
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
    sBlk[tid] = blk;
    sOff[tid] = off;
  }
  mark(p, 9);
  const bf16* q = p.q + t * p.q_st;
  for (int i = tid; i < kHeads * kDim / 8; i += kThreads) {
    int h = i / (kDim / 8), ch = i % (kDim / 8);
    cp_async16(sQ + h * kQStride + ch * 8, q + h * p.q_sh + ch * 8);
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
      v[r] = __ldg(
          reinterpret_cast<const uint4*>(block + sOff[j] * kRecData + col));
      if (ch < kNope / 16)
        e[r] = block[page * kRecData + sOff[j] * kRecScales + ch / 4];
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
  cp_async_wait();
  __syncthreads();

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

// ----------------------------------------------------------------- kernel
__global__ void __launch_bounds__(kThreads, 1)
    back_half_kernel(const Params p) {
  constexpr bool kStage = BH_STAGE;
  using L = Layout<kStage>;
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* sWa = smem + L::kWa;
  uint8_t* sU = smem + L::kU;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + L::kBar);
  const int G = gridDim.x, b = blockIdx.x, tid = threadIdx.x;
  const int nc = p.nsw + p.ncmp, nA = p.T * nc, nA2 = p.T * kHeads;
  mark(p, 0);

  if constexpr (kStage) {
    if (tid == 0) {
      mbar_init(&bars[0]);
      mbar_init(&bars[1]);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
  }
  auto issue_weights = [&] {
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

  for (int a = b; a < nA; a += G) mla_task<kStage>(p, sU, a / nc, a % nc);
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
  }
}

// ------------------------------------------------------------------- host
void run(torch::Tensor q, torch::Tensor swa_cache, torch::Tensor swa_idx,
         torch::Tensor swa_len, c10::optional<torch::Tensor> cmp_cache,
         c10::optional<torch::Tensor> topk,
         c10::optional<torch::Tensor> tok2req,
         c10::optional<torch::Tensor> block_table,
         c10::optional<torch::Tensor> valid, torch::Tensor sink, double scale,
         torch::Tensor positions, torch::Tensor cos_sin, torch::Tensor wa,
         torch::Tensor wb, torch::Tensor ws_f32, torch::Tensor ws_bf16,
         torch::Tensor counters, torch::Tensor out, int64_t T,
         c10::optional<torch::Tensor> prof, int64_t early_weights) {
  TORCH_CHECK(T >= 1 && T <= kMaxT, "back_half: 1..8 tokens");
  TORCH_CHECK(q.scalar_type() == at::kBFloat16 && q.stride(2) == 1 &&
              q.size(1) >= kHeads && q.size(2) == kDim);
  TORCH_CHECK(swa_cache.scalar_type() == at::kByte &&
              swa_cache.size(-1) == kRecData + kRecScales);
  TORCH_CHECK(swa_cache.stride(0) % 16 == 0 && swa_idx.stride(-1) == 1);
  TORCH_CHECK(wa.numel() == int64_t(kWaTiles) * kWaTileBytes &&
              wb.numel() == int64_t(kWbTiles) * kWbTileBytes);
  TORCH_CHECK(positions.scalar_type() == at::kLong &&
              sink.scalar_type() == at::kFloat);
  TORCH_CHECK(cos_sin.stride(1) == 1 && cos_sin.scalar_type() == at::kFloat);
  Params p{};
  p.q = reinterpret_cast<const bf16*>(q.data_ptr());
  p.q_st = q.stride(0);
  p.q_sh = q.stride(1);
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
  TORCH_CHECK(ws_bf16.numel() >= kMaxT * (kHeads * kDim + kZ));
  p.cnt = counters.data_ptr<int>();
  TORCH_CHECK(counters.numel() >= kNumCounters);
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.is_contiguous() &&
              out.size(-1) == kHidden);
  p.out = reinterpret_cast<bf16*>(out.data_ptr());
  p.T = int(T);
  p.early_weights = int(early_weights);
  p.prof = nullptr;
  if (prof.has_value()) {
    TORCH_CHECK(prof->scalar_type() == at::kLong && prof->is_contiguous());
    p.prof = reinterpret_cast<uint64_t*>(prof->data_ptr());
  }

  const c10::cuda::CUDAGuard guard(q.device());
  const int dev = q.get_device();
  static int sms[64] = {}, smem[64] = {};
  if (!sms[dev]) {
    int major = 0;
    C10_CUDA_CHECK(
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    smem[dev] = major >= 9 ? Layout<true>::kTotal : Layout<false>::kTotal;
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        back_half_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
        smem[dev]));
    C10_CUDA_CHECK(
        cudaDeviceGetAttribute(&sms[dev], cudaDevAttrMultiProcessorCount, dev));
  }
  TORCH_CHECK(
      !prof.has_value() || prof->numel() >= int64_t(sms[dev]) * kProfPoints * 2,
      "back_half: prof needs [num_sms, 15, 2]");
  back_half_kernel<<<sms[dev], kThreads, smem[dev],
                     c10::cuda::getCurrentCUDAStream()>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace attn_back_half

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("run", &attn_back_half::run); }
