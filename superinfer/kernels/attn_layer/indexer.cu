// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Decode indexer of a DeepSeek V4.1 candidate-consuming layer (24, 28, 32,
// 36; DESIGN.md §4.3) in one launch: logits only on the 2048 candidate
// blocks of 8 positions that layer 20 published, then each row's top 512.
// vLLM computes the logits over max_model_len columns, masks everything but
// the candidates to -inf and runs a top-k over the full width; the selected
// set is the same up to ties at the boundary.
//
// Grid (32 chunks, T rows), 8 warps. A warp scores 8 candidate blocks: the
// block's 8 positions are the n = 8 of an f16 mma.m16n8k16 (e4m3 is exact
// in f16; fp8 mma sums lose bits) against the row's 32 index-Q heads, then
// logit = k_scale · Σ_h w_h · ReLU(q_h · k) (k_scale is a power of two, so this
// equals DeepGEMM's Σ_h w_h · ReLU(q_h · k · k_scale)). The row's last CTA (a
// ticket counter, reset by that CTA, so the launch is CUDA-graph safe)
// radix-selects the top 512 of the row's 16384 logits in shared memory and
// writes request-local positions, -1 padded, in position order.

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <torch/extension.h>

#include "topk_select.cuh"

namespace attn_indexer {

constexpr int kHeads = 32, kDim = 128;
constexpr int kCandBlocks = 2048, kCandBlock = 8;
constexpr int kRowSlots = kCandBlocks * kCandBlock;
constexpr int kTopK = 512;
constexpr int kMaxT = 8;
constexpr int kThreads = 256, kWarps = kThreads / 32;
constexpr int kWarpBlocks = 8, kChunkBlocks = kWarps * kWarpBlocks;
constexpr int kChunks = kCandBlocks / kChunkBlocks;
constexpr int kPer = kRowSlots / kThreads;
static_assert(kPer % 4 == 0);
constexpr int kSmem = kRowSlots * 4;

struct Params {
  const uint8_t* q;  // e4m3 [T, 32, 128]
  int64_t q_st;
  const float* w;  // [T, 32]
  int64_t w_st;
  const uint8_t* kc;  // paged: values bs x 128, then scales bs x 4 fp32
  int64_t page_bytes;
  int bs;
  const int* bt;
  int64_t bt_st;
  int rows_per_req;  // block-table row of row r: r / rows_per_req
  const int* lens;   // [T] per-row causal length
  const int* cand;   // [T, 2048] request-local block ids, -1 padded
  int64_t cand_st;
  int* out;  // [T, 512]
  int64_t out_st;
  float* logits;  // [kMaxT, kRowSlots]; dense: optional [T, logits_st]
  int* ticket;    // [kMaxT]
  int T;
  // Dense: every position of one request over the grid, `per` x kThreads a
  // CTA, then the grid select (topk::Grid state, zero between launches).
  int per;
  int max_len;
  int no_select;  // MEASUREMENT ONLY: SUPERINFER_INDEXER_NO_SELECT=1
  int64_t logits_st;
  int* grid_ws;
};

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

__device__ __forceinline__ float4 ld_cg_f32x4(const float* p) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(p)
               : "memory");
  return v;
}

__device__ __forceinline__ const uint8_t* page_of(const Params& p, int req,
                                                  int pos) {
  const int blk = p.bt[req * p.bt_st + pos / p.bs];
  return p.kc + int64_t(blk) * p.page_bytes;
}

// f16 m16n8k16 A fragments of row `row`'s index Q: heads g, g + 8 (tile 0)
// and g + 16, g + 24 (tile 1). The lane's 4 dims 4 c4.. of each 16-dim step
// stand for the fragment's k = 2 c4, 2 c4 + 1 (low pair) and 2 c4 + 8,
// 2 c4 + 9 (high pair); B uses the same order, so the dot product is
// unchanged.
__device__ __forceinline__ void q_frags(const Params& p, int row,
                                        uint32_t (&a)[2][8][4]) {
  const int lane = threadIdx.x % 32, g = lane / 4, c4 = lane % 4;
  const uint8_t* qr = p.q + row * p.q_st;
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const uint8_t* q0 = qr + (mt * 16 + g) * kDim + ks * 16 + c4 * 4;
      const uint2 r0 = e4m3x4_f16(*reinterpret_cast<const uint32_t*>(q0));
      const uint2 r8 =
          e4m3x4_f16(*reinterpret_cast<const uint32_t*>(q0 + 8 * kDim));
      a[mt][ks][0] = r0.x;
      a[mt][ks][1] = r8.x;
      a[mt][ks][2] = r0.y;
      a[mt][ks][3] = r8.y;
    }
}

// Logits of positions pos0 + 2 c4 + j (j = 0, 1; pos0 = 8 x block) of a row
// with causal length len, valid on lanes g == 0; 0 past len.
__device__ __forceinline__ void block_logits(const Params& p,
                                             const uint32_t (&a)[2][8][4],
                                             const float (&w)[4], int req,
                                             int len, int pos0,
                                             float (&out)[2]) {
  const int lane = threadIdx.x % 32, g = lane / 4, c4 = lane % 4;
  // B fragment: position pos0 + g, dims ks * 16 + c4 * 4.
  const int pos = pos0 + g;
  uint32_t b[8] = {};
  if (pos < len) {
    const uint8_t* kv =
        page_of(p, req, pos) + int64_t(pos % p.bs) * kDim + c4 * 4;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks)
      b[ks] = __ldg(reinterpret_cast<const uint32_t*>(kv + ks * 16));
  }
  // This lane's output columns: positions pos0 + 2 c4 (+1).
  float ks_[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int pj = pos0 + 2 * c4 + j;
    ks_[j] = pj < len ? __ldg(reinterpret_cast<const float*>(
                            page_of(p, req, pj) + int64_t(p.bs) * kDim +
                            int64_t(pj % p.bs) * 4))
                      : 0.f;
  }
  float d[2][4] = {};
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const uint2 bf = e4m3x4_f16(b[ks]);
      mma_f16(d[mt], a[mt][ks], bf.x, bf.y);
    }
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    float s = w[0] * fmaxf(d[0][j], 0.f) + w[1] * fmaxf(d[0][j + 2], 0.f) +
              w[2] * fmaxf(d[1][j], 0.f) + w[3] * fmaxf(d[1][j + 2], 0.f);
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    out[j] = s * ks_[j];
  }
}

__device__ void score_blocks(const Params& p, int row, int slot0) {
  const int lane = threadIdx.x % 32;
  const int g = lane / 4, c4 = lane % 4;
  const int len = p.lens[row];
  const int req = row / p.rows_per_req;
  uint32_t a[2][8][4];
  q_frags(p, row, a);
  const float* wr = p.w + row * p.w_st;
  const float w[4] = {wr[g], wr[g + 8], wr[g + 16], wr[g + 24]};
  float* lr = p.logits + int64_t(row) * kRowSlots;

#pragma unroll 2
  for (int i = 0; i < kWarpBlocks; ++i) {
    const int slot = slot0 + i;
    const int cb = p.cand[row * p.cand_st + slot];
    if (cb < 0 || cb * kCandBlock >= len) {
      if (lane < kCandBlock) lr[slot * kCandBlock + lane] = -INFINITY;
      continue;
    }
    float s[2];
    block_logits(p, a, w, req, len, cb * kCandBlock, s);
    if (g == 0) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int col = 2 * c4 + j;
        lr[slot * kCandBlock + col] =
            cb * kCandBlock + col < len ? s[j] : -INFINITY;
      }
    }
  }
}

__device__ void select_top(const Params& p, int row, uint32_t* keys) {
  __shared__ topk::Smem<1> s;
  const int t = threadIdx.x;
  const float* lr = p.logits + int64_t(row) * kRowSlots;
#pragma unroll 4
  for (int i = 0; i < kPer; i += 4) {
    const float4 v4 = ld_cg_f32x4(lr + t * kPer + i);
    const float v[4] = {v4.x, v4.y, v4.z, v4.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const bool ok = v[k] != -INFINITY;
      keys[(i + k) * kThreads + t] = ok ? topk::order_key(v[k]) : 0u;
    }
  }
  int* out = p.out + row * p.out_st;
  const int* cand = p.cand + row * p.cand_st;
  topk::select<1, kThreads, kWarps>(
      keys, kPer, {kTopK}, {}, s, [&](int, int e, int at) {
        out[at] = cand[e / kCandBlock] * kCandBlock + e % kCandBlock;
      });
  const int k = s.k[0];
  for (int i = k + t; i < kTopK; i += kThreads) out[i] = -1;
}

__global__ void __launch_bounds__(kThreads) indexer_kernel(const Params p) {
  extern __shared__ __align__(16) uint32_t keys[];
  __shared__ bool last;
  const int row = blockIdx.y, chunk = blockIdx.x;
  score_blocks(p, row, chunk * kChunkBlocks + (threadIdx.x / 32) * kWarpBlocks);
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) last = atomicAdd(p.ticket + row, 1) == kChunks - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  select_top(p, row, keys);
  if (threadIdx.x == 0) p.ticket[row] = 0;
}

// Dense: CTA c holds positions [c, c + 1) x span of every row in shared
// memory as top-k keys (0 past a row's length). The CTA streams its span's K
// records once, kStageBlocks blocks of 8 positions a stage, through a
// kStages-deep cp.async ring; warp r < T scores row r against each stage, two
// blocks at a time. Lane (g, c4) takes dims 32 c4 + 4 ks.. of position g as
// one 32 B run, so its B operand is two 16 B shared loads; the two 16 B
// halves of a run swap places on odd positions, which keeps a quarter-warp's
// loads on distinct banks.
constexpr int kStageBlocks = 8, kStages = 4;
constexpr int kStageValues = kStageBlocks * 8 * kDim;
constexpr int kStageBytes = kStageValues + kStageBlocks * 8 * 4;

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(
                   static_cast<uint32_t>(__cvta_generic_to_shared(dst))),
               "l"(src));
}

// A fragments as q_frags, over dims 32 c4 + 4 ks .. + 3 instead.
__device__ __forceinline__ void q_frags_dense(const Params& p, int row,
                                              uint32_t (&a)[2][8][4]) {
  const int lane = threadIdx.x % 32, g = lane / 4, c4 = lane % 4;
  const uint8_t* qr = p.q + row * p.q_st;
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const uint8_t* q0 = qr + (mt * 16 + g) * kDim + c4 * 32 + ks * 4;
      const uint2 r0 = e4m3x4_f16(*reinterpret_cast<const uint32_t*>(q0));
      const uint2 r8 =
          e4m3x4_f16(*reinterpret_cast<const uint32_t*>(q0 + 8 * kDim));
      a[mt][ks][0] = r0.x;
      a[mt][ks][1] = r8.x;
      a[mt][ks][2] = r0.y;
      a[mt][ks][3] = r8.y;
    }
}

// Stage `st` (blocks st * kStageBlocks ..) of the CTA's span into ring
// buffer `buf`: 64 16 B chunks of values and 2 of scales a block.
__device__ __forceinline__ void load_stage(const Params& p, uint8_t* ring,
                                           int base, int st, int buf) {
  uint8_t* vals = ring + buf * kStageBytes;
  uint8_t* scales = vals + kStageValues;
  constexpr int kChunks = kStageBlocks * 66;
  for (int c = threadIdx.x; c < kChunks; c += kThreads) {
    const bool val = c < kStageBlocks * 64;
    const int bi = val ? c / 64 : (c - kStageBlocks * 64) / 2;
    const int pos0 = base + (st * kStageBlocks + bi) * 8;
    if (pos0 >= p.max_len) continue;
    const uint8_t* page = page_of(p, 0, pos0);
    const int off = pos0 % p.bs;
    if (val) {
      const int g = c % 64 / 8, h = c % 8;
      cp_async16(vals + bi * 8 * kDim + g * kDim + (h ^ (g & 1)) * 16,
                 page + int64_t(off + g) * kDim + h * 16);
    } else {
      const int h = c % 2;
      cp_async16(scales + bi * 32 + h * 16,
                 page + int64_t(p.bs) * kDim + int64_t(off) * 4 + h * 16);
    }
  }
}

__global__ void __launch_bounds__(kThreads, 1) dense_kernel(const Params p) {
  extern __shared__ __align__(16) uint32_t keys[];
  __shared__ topk::Smem<kMaxT> s;
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int g = lane / 4, c4 = lane % 4;
  const int span = p.per * kThreads, base = blockIdx.x * span;
  const int n_st = span / 8 / kStageBlocks;
  uint8_t* ring = reinterpret_cast<uint8_t*>(keys + p.T * span);
  auto key_at = [&](int r, int j) -> uint32_t& {
    return keys[(r * p.per + j % p.per) * kThreads + j / p.per];
  };
#pragma unroll
  for (int st = 0; st < kStages - 1; ++st) {
    if (st < n_st) load_stage(p, ring, base, st, st);
    asm volatile("cp.async.commit_group;");
  }
  const bool scorer = warp < p.T;
  const int len = scorer ? p.lens[warp] : 0;
  uint32_t a[2][8][4];
  float w[4] = {};
  if (scorer) {
    q_frags_dense(p, warp, a);
    const float* wr = p.w + warp * p.w_st;
    w[0] = wr[g], w[1] = wr[g + 8], w[2] = wr[g + 16], w[3] = wr[g + 24];
  }
  for (int st = 0; st < n_st; ++st) {
    asm volatile("cp.async.wait_group %0;" ::"n"(kStages - 2));
    __syncthreads();
    const int nx = st + kStages - 1;
    if (nx < n_st) load_stage(p, ring, base, nx, nx % kStages);
    asm volatile("cp.async.commit_group;");
    if (!scorer) continue;
    const uint8_t* vals = ring + (st % kStages) * kStageBytes;
    const float* scales = reinterpret_cast<const float*>(vals + kStageValues);
#pragma unroll 1
    for (int bi = 0; bi < kStageBlocks; bi += 2) {
      const int pos0 = base + (st * kStageBlocks + bi) * 8;
      float l[2][2] = {};
      if (pos0 < len) {
        float d[2][2][4] = {};
#pragma unroll
        for (int u = 0; u < 2; ++u) {
          const uint8_t* v = vals + (bi + u) * 8 * kDim + g * kDim;
          const uint4 x0 =
              *reinterpret_cast<const uint4*>(v + ((2 * c4) ^ (g & 1)) * 16);
          const uint4 x1 = *reinterpret_cast<const uint4*>(
              v + ((2 * c4 + 1) ^ (g & 1)) * 16);
          const uint32_t b[8] = {x0.x, x0.y, x0.z, x0.w,
                                 x1.x, x1.y, x1.z, x1.w};
#pragma unroll
          for (int ks = 0; ks < 8; ++ks) {
            const uint2 bf = e4m3x4_f16(b[ks]);
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
              mma_f16(d[u][mt], a[mt][ks], bf.x, bf.y);
          }
        }
#pragma unroll
        for (int u = 0; u < 2; ++u)
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            float x = w[0] * fmaxf(d[u][0][j], 0.f) +
                      w[1] * fmaxf(d[u][0][j + 2], 0.f) +
                      w[2] * fmaxf(d[u][1][j], 0.f) +
                      w[3] * fmaxf(d[u][1][j + 2], 0.f);
#pragma unroll
            for (int o = 4; o < 32; o <<= 1)
              x += __shfl_xor_sync(0xffffffffu, x, o);
            l[u][j] = x * scales[(bi + u) * 8 + 2 * c4 + j];
          }
      }
      if (g == 0)
#pragma unroll
        for (int u = 0; u < 2; ++u)
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const int pos = pos0 + u * 8 + 2 * c4 + j;
            key_at(warp, pos - base) =
                pos < len ? topk::order_key(l[u][j]) : 0u;
            if (p.logits && pos < len)
              p.logits[warp * p.logits_st + pos] = l[u][j];
          }
    }
  }
  asm volatile("cp.async.wait_group 0;");
  __syncthreads();
  if (p.no_select) return;  // MEASUREMENT ONLY
  topk::Grid grid;
  grid.n = gridDim.x;
  grid.rank = blockIdx.x;
  grid.hist = p.grid_ws;
  grid.bar = grid.hist + topk::kPasses * kMaxT * 256;
  grid.counts = grid.bar + 2;
  const int km[kMaxT] = {kTopK, kTopK, kTopK, kTopK,
                         kTopK, kTopK, kTopK, kTopK};
  topk::select<kMaxT, kThreads, kWarps>(
      keys, p.per, km, grid, s,
      [&](int r, int e, int at) { p.out[r * p.out_st + at] = base + e; }, p.T);
  if (blockIdx.x == 0)
    for (int r = 0; r < p.T; ++r)
      for (int i = s.k[r] + threadIdx.x; i < kTopK; i += kThreads)
        p.out[r * p.out_st + i] = -1;
}

void run(torch::Tensor q, torch::Tensor w, torch::Tensor kv_cache,
         torch::Tensor block_table, int64_t rows_per_req, torch::Tensor lens,
         torch::Tensor cand, torch::Tensor out, torch::Tensor logits,
         torch::Tensor ticket) {
  const int T = q.size(0);
  TORCH_CHECK(1 <= T && T <= kMaxT, "indexer: 1..8 rows");
  TORCH_CHECK(q.scalar_type() == at::kFloat8_e4m3fn && q.size(1) == kHeads &&
              q.size(2) == kDim && q.stride(2) == 1 && q.stride(1) == kDim);
  TORCH_CHECK(w.scalar_type() == at::kFloat && w.size(0) >= T &&
              w.size(1) == kHeads && w.stride(1) == 1);
  TORCH_CHECK(kv_cache.scalar_type() == at::kByte && kv_cache.dim() == 3 &&
              kv_cache.size(2) == kDim + 4);
  TORCH_CHECK(block_table.scalar_type() == at::kInt &&
              block_table.stride(1) == 1);
  TORCH_CHECK(lens.scalar_type() == at::kInt && lens.numel() >= T &&
              lens.is_contiguous());
  TORCH_CHECK(cand.scalar_type() == at::kInt && cand.size(0) >= T &&
              cand.size(1) == kCandBlocks && cand.stride(1) == 1);
  TORCH_CHECK(out.scalar_type() == at::kInt && out.size(0) >= T &&
              out.size(1) >= kTopK && out.stride(1) == 1);
  TORCH_CHECK(logits.numel() >= int64_t(kMaxT) * kRowSlots &&
              ticket.numel() >= kMaxT);

  Params p;
  p.q = reinterpret_cast<const uint8_t*>(q.data_ptr());
  p.q_st = q.stride(0);
  p.w = w.data_ptr<float>();
  p.w_st = w.stride(0);
  p.kc = kv_cache.data_ptr<uint8_t>();
  p.page_bytes = kv_cache.stride(0);
  p.bs = kv_cache.size(1);
  p.bt = block_table.data_ptr<int>();
  p.bt_st = block_table.stride(0);
  p.rows_per_req = rows_per_req;
  p.lens = lens.data_ptr<int>();
  p.cand = cand.data_ptr<int>();
  p.cand_st = cand.stride(0);
  p.out = out.data_ptr<int>();
  p.out_st = out.stride(0);
  p.logits = logits.data_ptr<float>();
  p.ticket = ticket.data_ptr<int>();
  p.T = T;

  const c10::cuda::CUDAGuard guard(q.device());
  static bool attr[64] = {};
  const int dev = q.get_device();
  if (!attr[dev]) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        indexer_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem));
    attr[dev] = true;
  }
  indexer_kernel<<<dim3(kChunks, T), kThreads, kSmem,
                   c10::cuda::getCurrentCUDAStream()>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void run_dense(torch::Tensor q, torch::Tensor w, torch::Tensor kv_cache,
               torch::Tensor block_table, torch::Tensor lens, int64_t max_len,
               torch::Tensor out, torch::Tensor grid_ws,
               c10::optional<torch::Tensor> logits) {
  const int T = q.size(0);
  TORCH_CHECK(1 <= T && T <= kMaxT, "indexer: 1..8 rows");
  TORCH_CHECK(q.scalar_type() == at::kFloat8_e4m3fn && q.size(1) == kHeads &&
              q.size(2) == kDim && q.stride(2) == 1 && q.stride(1) == kDim);
  TORCH_CHECK(w.scalar_type() == at::kFloat && w.size(0) >= T &&
              w.size(1) == kHeads && w.stride(1) == 1);
  TORCH_CHECK(kv_cache.scalar_type() == at::kByte && kv_cache.dim() == 3 &&
              kv_cache.size(2) == kDim + 4);
  TORCH_CHECK(block_table.scalar_type() == at::kInt &&
              block_table.stride(1) == 1);
  TORCH_CHECK(lens.scalar_type() == at::kInt && lens.numel() >= T &&
              lens.is_contiguous());
  TORCH_CHECK(out.scalar_type() == at::kInt && out.size(0) >= T &&
              out.size(1) >= kTopK && out.stride(1) == 1);
  TORCH_CHECK(grid_ws.scalar_type() == at::kInt && grid_ws.is_contiguous());

  const c10::cuda::CUDAGuard guard(q.device());
  const int dev = q.get_device();
  static int sms[64] = {}, smem_max[64] = {};
  if (!sms[dev]) {
    C10_CUDA_CHECK(
        cudaDeviceGetAttribute(&sms[dev], cudaDevAttrMultiProcessorCount, dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(
        &smem_max[dev], cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    cudaFuncAttributes fa;
    C10_CUDA_CHECK(cudaFuncGetAttributes(&fa, dense_kernel));
    smem_max[dev] -= int(fa.sharedSizeBytes);
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        dense_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
        smem_max[dev]));
  }
  const int n = sms[dev];
  Params p{};
  p.q = reinterpret_cast<const uint8_t*>(q.data_ptr());
  p.q_st = q.stride(0);
  p.w = w.data_ptr<float>();
  p.w_st = w.stride(0);
  p.kc = kv_cache.data_ptr<uint8_t>();
  p.page_bytes = kv_cache.stride(0);
  p.bs = kv_cache.size(1);
  p.bt = block_table.data_ptr<int>();
  p.bt_st = block_table.stride(0);
  p.rows_per_req = T;
  p.lens = lens.data_ptr<int>();
  p.out = out.data_ptr<int>();
  p.out_st = out.stride(0);
  p.T = T;
  p.per = int(std::max<int64_t>(
      1, (max_len + int64_t(n) * kThreads - 1) / (int64_t(n) * kThreads)));
  TORCH_CHECK(p.bs % 8 == 0, "indexer: pages of whole 8-position blocks");
  p.max_len = int(max_len);
  p.no_select =
      getenv("SUPERINFER_INDEXER_NO_SELECT") != nullptr;  // MEASUREMENT ONLY
  const int smem = T * p.per * kThreads * 4 + kStages * kStageBytes;
  TORCH_CHECK(smem <= smem_max[dev], "indexer: rows too long for the grid");
  TORCH_CHECK(grid_ws.numel() >= int64_t(topk::grid_ints(n, kMaxT)));
  p.grid_ws = grid_ws.data_ptr<int>();
  if (logits.has_value()) {
    TORCH_CHECK(logits->scalar_type() == at::kFloat && logits->size(0) >= T &&
                logits->size(1) >= max_len && logits->stride(1) == 1);
    p.logits = logits->data_ptr<float>();
    p.logits_st = logits->stride(0);
  }
  dense_kernel<<<n, kThreads, smem, c10::cuda::getCurrentCUDAStream()>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace attn_indexer

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("run", &attn_indexer::run);
  m.def("run_dense", &attn_indexer::run_dense);
}
