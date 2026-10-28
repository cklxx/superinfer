// SuperInfer task for the copied Mirage runtime (Apache-2.0); see NOTICE.
#pragma once
#include "../common/utils.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>

// ============ DeepSeek-V4.1 packed operand path: FP8 / FP4 weights ============
//
// The release stores its matrices narrow (docs/checkpoint-v41.md,
// superinfer/mpk/builders/packed.py):
//   FP8  E4M3 codes,  1 byte per value, dense projections (32x32 UE8M0 blocks)
//   FP4  E2M1 pairs, low nibble first, routed experts (1x32 UE8M0 groups)
// A value is code * 2^(scale_byte - 127) (deepinfer dequantize_checkpoint_weight).
// Both tasks take the scales per row, uint8 [rows, K / 32]: the FP8 grid is
// expanded along rows at bind time (each 32x32 block's byte copied to its 32
// rows, packed_weight.PackedWeight.row_scales), which is lossless and lets a
// task or a gate/up shuffle cut the rows anywhere.
//
// Activations stay BF16 and accumulate in FP32: the result is the BF16 GEMM of
// the dequantised weight up to summation order. Weight-bandwidth bound at
// decode batch sizes, so the operand is SIMT: a warp per output row, a lane per
// 32-value group (one scale), 16-byte loads.
//
// linear, one task per ROWS output columns (grid.x splits the weight rows):
//   x         T     [BATCH, K]        row stride X_STRIDE
//   w         uint8 [ROWS, K or K/2]  this task's rows
//   s         uint8 [ROWS, K / 32]
//   residual  T     [BATCH, ROWS]     row stride RES_STRIDE, or nullptr
//   out       T     [BATCH, ROWS]     row stride OUT_STRIDE:
//             bf16(acc), or bf16(bf16(acc) + residual) as linear_swapAB_hopper
//
// ACT = 1, the SwiGLU epilogue (W13 only): out = silu(g) * u per gate/up row
// pair, g and u rounded to T as the unfused gate_up store holds them, then
// clamped as the release's Expert.forward does when limit > 0 (u to
// [-limit, limit], g to <= limit), one rounding of the product. The linear's
// ROWS weight rows are a task's [gate ROWS/2 | up ROWS/2] (wire interleaves the
// rows per task) and it writes ROWS/2 columns; the MoE task's weight is whole,
// its ROWS gate rows start at column_task * ROWS, the up rows N_FULL / 2 later,
// and it writes ROWS of the N_FULL / 2 columns.
//
// Rows: both tasks take num_rows <= BATCH, the rows live this step (a plan of
// R rows runs a decode step of one token; the registrar passes qo_indptr's
// count). Rows num_rows.. are neither read nor written.
//
// MoE, grid (EXPERT_STRIDE, column tasks): task (bx, by) walks active experts
// bx, bx + EXPERT_STRIDE, ... and computes rows [by * ROWS, by * ROWS + ROWS) of
// each, as moe_linear_sm90_task_impl does. Each weight row is read once per
// expert and step: it is dotted with every live token routed to the expert
// (acc[BATCH]), so R tokens cost the bytes of one; an expert only dead rows
// route to is skipped.
//   x        T     W13: [BATCH, K]; W2: [BATCH, TOPK, K]
//   w        uint8 [LOCAL_EXPERTS, N_FULL, K or K/2]   offset to this task's rows
//   s        uint8 [LOCAL_EXPERTS, N_FULL, K / 32]     same
//   routing  int32 [EXPERTS, BATCH]   top-k slot + 1, 0 = not routed
//   mask     int32 [EXPERTS + 1]      active expert ids, then their count
//   out      T     [BATCH, TOPK, N_FULL]  offset to this task's columns
// Expert parallelism (docs/reports/8card-design.md, tp_shard): routing and
// mask cover all EXPERTS (replicated routing); a rank holds the weights of
// experts [EXPERT_LO, EXPERT_LO + LOCAL_EXPERTS). A selected expert held
// elsewhere gets zeros in its slots, so the combine's weighted sum over the
// top-k counts it once, on the rank that holds it; a rank none of whose
// experts is selected writes only zeros and returns. World 1 is EXPERT_LO 0,
// LOCAL_EXPERTS = EXPERTS.
// Any blockDim.x that is a multiple of 32. No shared memory.

namespace kernel {

constexpr int V41_PACKED_FP8 = 0;
constexpr int V41_PACKED_FP4 = 1;

// 2^(s - 127); s = 0 is the FP32 subnormal 2^-127. 255 (NaN) is refused at load.
__device__ __forceinline__ float v41_packed_ue8m0(uint32_t s) {
  return s ? __int_as_float(static_cast<int>(s << 23)) : __int_as_float(0x00400000);
}

// Two E4M3 codes (low byte first) -> two floats, exact through FP16.
__device__ __forceinline__ float2 v41_packed_e4m3x2(uint32_t pair) {
  __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(
      static_cast<__nv_fp8x2_storage_t>(pair & 0xFFFF), __NV_E4M3);
  return __half22float2(*reinterpret_cast<__half2 *>(&h));
}

// Four E2M1 codes (bytes b0 b1 of a word, low nibble first) -> two half2
// holding them times 2^-14, branch-free: the 3-bit magnitude e1 e0 m placed
// at FP16 bits 11..9 reads as 2^(e - 15) (1 + m / 2) for e > 0 and as the
// subnormal m * 2^-15 for e = 0, i.e. the E2M1 value times 2^-14 exactly; the
// sign bit goes to bit 15. Caller multiplies the group scale by 2^14.
__device__ __forceinline__ void v41_packed_e2m1x4(uint32_t w, float2 &a,
                                                  float2 &b) {
  // codes 0, 1 of the byte pair -> half lanes 0, 1; codes 2, 3 -> the other
  uint32_t const lo = ((w & 0x7u) << 9) | ((w & 0x8u) << 12) |
                      ((w & 0x70u) << 21) | ((w & 0x80u) << 24);
  uint32_t const hi = ((w & 0x700u) << 1) | ((w & 0x800u) << 4) |
                      ((w & 0x7000u) << 13) | ((w & 0x8000u) << 16);
  a = __half22float2(*reinterpret_cast<__half2 const *>(&lo));
  b = __half22float2(*reinterpret_cast<__half2 const *>(&hi));
}

// 2^14: the factor v41_packed_group's FP4 values carry less than the codes
constexpr float V41_PACKED_FP4_UNIT = 16384.0f;

// The codes of group g of one row: FP8 32 bytes (q[0], q[1]), FP4 16 bytes (q[0]).
template <int FMT>
__device__ __forceinline__ void v41_packed_group_codes(uint8_t const *row, int g, uint4 (&q)[2]) {
  if constexpr (FMT == V41_PACKED_FP8) {
    uint4 const *p = reinterpret_cast<uint4 const *>(row + g * 32);
    q[0] = __ldg(p);
    q[1] = __ldg(p + 1);
  } else {
    q[0] = __ldg(reinterpret_cast<uint4 const *>(row + g * 16));
  }
}

// Those codes' 32 weight values, unscaled (FP4: times 2^-14).
template <int FMT>
__device__ __forceinline__ void v41_packed_group_values(uint4 const (&q)[2], float (&v)[32]) {
  if constexpr (FMT == V41_PACKED_FP8) {
    uint32_t const *words = reinterpret_cast<uint32_t const *>(q);
#pragma unroll
    for (int i = 0; i < 8; i++) {
      float2 const lo = v41_packed_e4m3x2(words[i]);
      float2 const hi = v41_packed_e4m3x2(words[i] >> 16);
      v[4 * i] = lo.x;
      v[4 * i + 1] = lo.y;
      v[4 * i + 2] = hi.x;
      v[4 * i + 3] = hi.y;
    }
  } else {
    uint32_t const words[4] = {q[0].x, q[0].y, q[0].z, q[0].w};
#pragma unroll
    for (int i = 0; i < 4; i++) {
#pragma unroll
      for (int j = 0; j < 2; j++) { // the word's two byte pairs
        float2 a, b;
        v41_packed_e2m1x4(words[i] >> (16 * j), a, b);
        v[8 * i + 4 * j] = a.x;
        v[8 * i + 4 * j + 1] = a.y;
        v[8 * i + 4 * j + 2] = b.x;
        v[8 * i + 4 * j + 3] = b.y;
      }
    }
  }
}

// The 32 weight values of group g of one row, unscaled (FP4: times 2^-14).
template <int FMT>
__device__ __forceinline__ void v41_packed_group(uint8_t const *row, int g,
                                                 float (&v)[32]) {
  uint4 q[2];
  v41_packed_group_codes<FMT>(row, g, q);
  v41_packed_group_values<FMT>(q, v);
}

// w_g . x over the 32 values of one group, x 16-byte aligned.
template <typename T>
__device__ __forceinline__ float v41_packed_dot32(float const (&v)[32],
                                                  T const *x) {
  uint4 const *xp = reinterpret_cast<uint4 const *>(x);
  float p = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    uint4 const q = xp[i];
    T const *xs = reinterpret_cast<T const *>(&q);
#pragma unroll
    for (int j = 0; j < 8; j++) {
      p = fmaf(v[8 * i + j], static_cast<float>(xs[j]), p);
    }
  }
  return p;
}

// acc[b] += sum over this lane's groups of scale_g * (w_g . x_b,g).
template <typename T, int FMT, int K, int BATCH>
__device__ __forceinline__ void v41_packed_row_dot(uint8_t const *w,
                                                   uint8_t const *s,
                                                   T const *x,
                                                   int x_stride,
                                                   int lane,
                                                   float (&acc)[BATCH]) {
  static_assert(K % 32 == 0, "K must be whole 32-value scale groups");
  constexpr int GROUPS = K / 32;
#pragma unroll 2
  for (int g = lane; g < GROUPS; g += 32) {
    float v[32];
    v41_packed_group<FMT>(w, g, v);
    float const scale =
        v41_packed_ue8m0(s[g]) * (FMT == V41_PACKED_FP4 ? V41_PACKED_FP4_UNIT : 1.0f);
#pragma unroll
    for (int b = 0; b < BATCH; b++) {
      acc[b] = fmaf(v41_packed_dot32(v, x + b * x_stride + g * 32), scale,
                    acc[b]);
    }
  }
}

// v41_packed_row_dot (BATCH 1) of RU rows at once, rows row0 .. row0 + RU - 1 (those past `rows` repeat the last
// row and are not stored by the caller): every row's codes and scale of a group are loaded before any is used, so a
// warp has RU rows' loads in flight, not one (a row costs K / 1024 dependent load rounds, about 1 us each from HBM).
// Each row's sum is v41_packed_row_dot's, term for term in the same order.
template <typename T, int FMT, int K, int RU>
__device__ __forceinline__ void v41_packed_rows_dot(uint8_t const *w, uint8_t const *s, int row0, int rows, T const *x,
                                                    int lane, float (&acc)[RU]) {
  static_assert(K % 32 == 0, "K must be whole 32-value scale groups");
  constexpr int GROUPS = K / 32, ROW_BYTES = FMT == V41_PACKED_FP8 ? K : K / 2;
  for (int g = lane; g < GROUPS; g += 32) {
    uint4 q[RU][2];
    uint32_t sb[RU];
#pragma unroll
    for (int u = 0; u < RU; u++) {
      int const r = row0 + u < rows ? row0 + u : rows - 1;
      v41_packed_group_codes<FMT>(w + static_cast<size_t>(r) * ROW_BYTES, g, q[u]);
      sb[u] = s[r * GROUPS + g];
    }
#pragma unroll
    for (int u = 0; u < RU; u++) {
      float v[32];
      v41_packed_group_values<FMT>(q[u], v);
      float const scale =
          v41_packed_ue8m0(sb[u]) * (FMT == V41_PACKED_FP4 ? V41_PACKED_FP4_UNIT : 1.0f);
      acc[u] = fmaf(v41_packed_dot32(v, x + g * 32), scale, acc[u]);
    }
  }
}

// The routed experts' row dot: token b's top-k slot (1-based, 0 = not routed
// to this expert) is the 4-bit field b of `slots`. x is token b's row for W13,
// its slot's row of [BATCH, TOPK, K] otherwise.
template <typename T, int FMT, int K, int BATCH, int TOPK, bool W13>
__device__ __forceinline__ void v41_packed_routed_dot(uint8_t const *w,
                                                      uint8_t const *s,
                                                      T const *x,
                                                      uint32_t slots,
                                                      int lane,
                                                      float (&acc)[BATCH]) {
  static_assert(K % 32 == 0, "K must be whole 32-value scale groups");
  constexpr int GROUPS = K / 32;
#pragma unroll 2
  for (int g = lane; g < GROUPS; g += 32) {
    float v[32];
    v41_packed_group<FMT>(w, g, v);
    float const scale =
        v41_packed_ue8m0(s[g]) * (FMT == V41_PACKED_FP4 ? V41_PACKED_FP4_UNIT : 1.0f);
#pragma unroll
    for (int b = 0; b < BATCH; b++) {
      int const slot = (slots >> (4 * b)) & 15;
      if (slot) {
        T const *xb = W13 ? x + b * K : x + (b * TOPK + slot - 1) * K;
        acc[b] = fmaf(v41_packed_dot32(v, xb + g * 32), scale, acc[b]);
      }
    }
  }
}

// [p, p + bytes) into L2 by the whole block, a 128-byte line a thread at a time, fire and forget (no shared memory,
// no registers held, nothing waits on it): a task's weights while its worker waits for the task's inputs (patch 0041's
// _prefetch_task, before execute_worker's dependent-event spin).
__device__ __forceinline__ void v41_prefetch_l2(void const *p, int bytes) {
  for (int o = threadIdx.x * 128; o < bytes; o += blockDim.x * 128) {
    asm volatile("prefetch.global.L2 [%0];" ::"l"(static_cast<char const *>(p) + o));
  }
}

__device__ __forceinline__ float v41_packed_warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    v += __shfl_xor_sync(0xffffffff, v, o);
  }
  return v;
}

// silu(g) * u of one gate/up pair's sums, clamped by limit > 0.
template <typename T>
__device__ __forceinline__ T v41_packed_swiglu(float gate, float up,
                                               float limit) {
  float g = static_cast<float>(T(gate)), u = static_cast<float>(T(up));
  if (limit > 0.0f) {
    g = fminf(g, limit);
    u = fminf(fmaxf(u, -limit), limit);
  }
  return T(g / (1.0f + expf(-g)) * u);
}

template <typename T, int BATCH, int ROWS, int K, int X_STRIDE>
__device__ __forceinline__ void v41_linear_fp8_mma(T const *x, uint8_t const *w, uint8_t const *s, int num_rows,
                                                   float *sums);

// BATCH > 1 FP8 tasks of more than one live row take the mma path (v41_linear_fp8_mma): its sums go to shared
// memory from SMEM_OFFSET on (bytes, past what the caller keeps there), v41_linear_fp8_mma_smem of it.
template <typename T,
          int BATCH,
          int ROWS,
          int K,
          int FMT,
          int X_STRIDE,
          int OUT_STRIDE,
          int RES_STRIDE,
          int ACT = 0,
          size_t SMEM_OFFSET = 0>
__device__ __forceinline__ void
    v41_linear_packed_hopper_impl(void const *x_ptr,
                                  void const *w_ptr,
                                  void const *s_ptr,
                                  void const *residual_ptr,
                                  void *output_ptr,
                                  int num_rows = BATCH,
                                  float limit = 0.0f) {
  constexpr int ROW_BYTES = FMT == V41_PACKED_FP8 ? K : K / 2;
  constexpr int OUTS = ACT ? ROWS / 2 : ROWS; // output columns of this task
  static_assert(!ACT || ROWS % 2 == 0, "a SwiGLU task holds gate/up pairs");
  T const *x = static_cast<T const *>(x_ptr);
  uint8_t const *w = static_cast<uint8_t const *>(w_ptr);
  uint8_t const *s = static_cast<uint8_t const *>(s_ptr);
  T const *residual = static_cast<T const *>(residual_ptr);
  T *out = static_cast<T *>(output_ptr);
  int const warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  int const num_warps = blockDim.x / 32;
  // out[b, r] from the sums of weight row r (and of its up row r + OUTS)
  auto value = [&](int b, int r, float sum, float up) {
    T y;
    if constexpr (ACT) {
      y = v41_packed_swiglu<T>(sum, up, limit);
    } else {
      y = T(sum);
      if (residual != nullptr) {
        y = y + residual[b * RES_STRIDE + r];
      }
    }
    return y;
  };
  auto store = [&](int b, int r, float sum, float up) {
    if (lane == 0) {
      out[b * OUT_STRIDE + r] = value(b, r, sum, up);
    }
  };
  if constexpr (FMT == V41_PACKED_FP8 && BATCH > 1 && K % 128 == 0 && X_STRIDE % 8 == 0) {
    if (num_rows > 1) { // one live row stays SIMT: R 1's cost, the mma's is no less (wv_group's more)
      extern __shared__ char smem[];
      float *sums = reinterpret_cast<float *>(smem + SMEM_OFFSET); // [BATCH][ROWS]
      v41_linear_fp8_mma<T, BATCH, ROWS, K, X_STRIDE>(x, w, s, num_rows, sums);
      for (int i = threadIdx.x; i < num_rows * OUTS; i += blockDim.x) {
        int const b = i / OUTS, r = i % OUTS;
        out[b * OUT_STRIDE + r] = value(b, r, sums[b * ROWS + r], ACT ? sums[b * ROWS + r + OUTS] : 0.0f);
      }
      return;
    }
  }
  if (BATCH > 1 && num_rows < BATCH) {
    // some rows live (a decode step through an R-row plan, a chunk's tail):
    // row by row, so a step of one token reads the weight once and computes
    // one row; the full-batch body below stays unpredicated
    for (int r = warp; r < OUTS; r += num_warps) {
      for (int b = 0; b < num_rows; b++) {
        float acc[1] = {0.0f}, up[1] = {0.0f};
        v41_packed_row_dot<T, FMT, K, 1>(
            w + static_cast<size_t>(r) * ROW_BYTES, s + r * (K / 32),
            x + b * X_STRIDE, X_STRIDE, lane, acc);
        if constexpr (ACT) {
          v41_packed_row_dot<T, FMT, K, 1>(
              w + static_cast<size_t>(r + OUTS) * ROW_BYTES,
              s + (r + OUTS) * (K / 32), x + b * X_STRIDE, X_STRIDE, lane, up);
        }
        store(b, r, v41_packed_warp_sum(acc[0]),
              ACT ? v41_packed_warp_sum(up[0]) : 0.0f);
      }
    }
    return;
  }
  // one token row, no epilogue pair: RU of a warp's output rows at once (v41_packed_rows_dot), the rows a 256-thread
  // block gives a warp when that is at most 5, else 4 (H200, cold: q_b 64 x 1280 25.4 us -> 15.5 at RU 4, 16.6 at
  // RU 8; o_proj 40 x 2048 16.1 -> 13.4 at RU 5, 15.2 at RU 4); the same sums as the row-at-a-time loop below
  constexpr int RU_WARP = (OUTS + 7) / 8;
  constexpr int RU = BATCH == 1 && !ACT ? (RU_WARP <= 5 ? RU_WARP : 4) : 1;
  if constexpr (RU > 1) {
    for (int r0 = warp * RU; r0 < OUTS; r0 += num_warps * RU) {
      float acc[RU];
#pragma unroll
      for (int u = 0; u < RU; u++) {
        acc[u] = 0.0f;
      }
      v41_packed_rows_dot<T, FMT, K, RU>(w, s, r0, OUTS, x, lane, acc);
#pragma unroll
      for (int u = 0; u < RU; u++) {
        if (r0 + u < OUTS) {
          store(0, r0 + u, v41_packed_warp_sum(acc[u]), 0.0f);
        }
      }
    }
    return;
  }
  for (int r = warp; r < OUTS; r += num_warps) {
    float acc[BATCH], up[BATCH];
#pragma unroll
    for (int b = 0; b < BATCH; b++) {
      acc[b] = 0.0f;
      up[b] = 0.0f;
    }
    v41_packed_row_dot<T, FMT, K, BATCH>(
        w + static_cast<size_t>(r) * ROW_BYTES, s + r * (K / 32), x, X_STRIDE,
        lane, acc);
    if constexpr (ACT) {
      v41_packed_row_dot<T, FMT, K, BATCH>(
          w + static_cast<size_t>(r + OUTS) * ROW_BYTES,
          s + (r + OUTS) * (K / 32), x, X_STRIDE, lane, up);
    }
#pragma unroll
    for (int b = 0; b < BATCH; b++) {
      store(b, r, v41_packed_warp_sum(acc[b]),
            ACT ? v41_packed_warp_sum(up[b]) : 0.0f);
    }
  }
}

// mma.sync path of the routed experts' W13 + SwiGLU (FP4): tensor cores for the dots, sm80+. The SIMT dot spent
// about 5 instructions a weight value (decode, bf16 -> f32, FMA) and was issue-bound past one row.
//   A  16 weight rows x 16 k, bf16: an E2M1 nibble's magnitude bits at bf16 bits 6..8 and its sign at 15 read as
//      the value times 2^-126 (0.5 the subnormal), times its group's UE8M0 scale and 2^62 (one bf16 multiply, exact:
//      a power of two), so a value is w * scale * 2^-64.
//   B  16 k x 8 tokens: the token rows x times 2^64 (exact), so products are w * scale * x in fp32's normal range.
// k order: a 4-group chunk (128 k) gives lane c of a quad group 4 ch + c whole (16 bytes a row, coalesced); word j
// of it (k 8 j .. 8 j + 7) pairs nibbles (i, i + 4) into bf16x2, two k16 steps a word; B pairs the same k.
__device__ __forceinline__ void v41_mma_bf16(float (&c)[4], uint32_t const (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
               "{%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t v41_bf16x2_mul(uint32_t a, uint32_t b) {
  __nv_bfloat162 const r =
      __hmul2(*reinterpret_cast<__nv_bfloat162 const *>(&a), *reinterpret_cast<__nv_bfloat162 const *>(&b));
  return *reinterpret_cast<uint32_t const *>(&r);
}

// 8 nibbles -> 4 bf16x2 (nibbles i, i + 4), values times 2^-126
__device__ __forceinline__ void v41_e2m1x8_bf16(uint32_t w, uint32_t (&o)[4]) {
  uint32_t const m = w & 0x77777777u, s = w & 0x88888888u;
  o[0] = ((m << 6) & 0x01C001C0u) | ((s << 12) & 0x80008000u);
  o[1] = ((m << 2) & 0x01C001C0u) | ((s << 8) & 0x80008000u);
  o[2] = ((m >> 2) & 0x01C001C0u) | ((s << 4) & 0x80008000u);
  o[3] = ((m >> 6) & 0x01C001C0u) | (s & 0x80008000u);
}

// The release's act_quant (kernel.py act_quant(x, 32, "ue8m0"), before every FP8 / FP4 GEMM of its linear()) of one
// 32-value group of bf16 x (a lane's 4 uint4 of the mma B), in place, as the dequantized bf16 values times 2^64 (the
// B operand's factor, v41_mma_bf16; exact: a power of two, in range where x 2^64 is): amax clamped at
// 1e-4, s = 2^ceil(log2(amax * fp32(1 / 448))), x -> e4m3(clamp(x / s, +-448)) * s, E4M3 rounded to nearest even
// (satfinite is the clamp: x / s passes 448 only when amax / 448 rounded down onto a power of two). All but the E4M3
// rounding is exact, so the values are the CPU runtime's _act_quant (SI_CPU_ACT_QUANT=1) bit for bit. Patch 0045's
// MPK_ACT_QUANT=1 (the AQ template flag of the routed W13 + SwiGLU and W2 mma paths).
__device__ __forceinline__ void v41_act_quant32_x2p64(uint4 (&x)[4]) {
  uint32_t *v = reinterpret_cast<uint32_t *>(x);
  __nv_bfloat162 m = __floats2bfloat162_rn(0.0f, 0.0f);
#pragma unroll
  for (int i = 0; i < 16; i++) {
    uint32_t const a = v[i] & 0x7FFF7FFFu; // |x| of the pair
    m = __hmax2(m, *reinterpret_cast<__nv_bfloat162 const *>(&a));
  }
  float const amax = fmaxf(fmaxf(__low2float(m), __high2float(m)), 1e-4f);
  uint32_t const e = (__float_as_uint(__fmul_rn(amax, 1.0f / 448.0f)) + 0x7FFFFFu) & 0x7F800000u; // s's bits
  float const inv = __uint_as_float(0x7F000000u - e), sf = __uint_as_float(e + (64u << 23));       // 1 / s, s 2^64
#pragma unroll
  for (int i = 0; i < 16; i++) {
    float const lo = __uint_as_float(v[i] << 16) * inv, hi = __uint_as_float(v[i] & 0xFFFF0000u) * inv;
    uint16_t q;
    uint32_t h;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q) : "f"(hi), "f"(lo));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(q));
    float2 const f = __half22float2(*reinterpret_cast<__half2 const *>(&h));
    __nv_bfloat162 const r = __floats2bfloat162_rn(f.x * sf, f.y * sf);
    v[i] = *reinterpret_cast<uint32_t const *>(&r);
  }
}

// A B word from a pair of x values: times 2^64, unless act_quant already scaled them (AQ)
template <int AQ>
__device__ __forceinline__ uint32_t v41_b_pair(uint32_t pair, uint32_t two64) {
  return AQ ? pair : v41_bf16x2_mul(pair, two64);
}

// ---- FP8 B (patch 0047, MPK_MOE_MMA=fp8): act_quant's E4M3 codes and UE8M0 scales, written once by the producer.
// A row of K values is v41_fp8_row_bytes(K) bytes: the codes, then the K / 32 scale bytes, padded to 16. Inside a
// 32-group the codes are in m16n8k32 B order: bytes 8 c .. 8 c + 3 hold values 8 c + 0, 2, 4, 6 and bytes
// 8 c + 4 .. 8 c + 7 values 8 c + 1, 3, 5, 7, so lane c of a quad loads its b0, b1 as one 8-byte word.
__host__ __device__ constexpr int v41_fp8_row_bytes(int k) {
  return k + (k / 32 + 15) / 16 * 16;
}

// m16n8k32 e4m3 x e4m3 from a zero C: one 32-group's dot, scaled after (each group has its own A and B scales)
__device__ __forceinline__ void v41_mma_e4m3(float (&c)[4], uint32_t const (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
               "{%10,%10,%10,%10};"
               : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(0.0f));
}

// 8 nibbles (values 8 c .. 8 c + 7 of a group's row, low nibble first) -> E4M3 bytes times 2^-6 (exact: an E2M1
// magnitude's 3 bits land on E4M3's exponent's low 2 and mantissa's top bit): lo the evens, hi the odds
__device__ __forceinline__ void v41_e2m1x8_e4m3(uint32_t w, uint32_t &lo, uint32_t &hi) {
  lo = ((w << 2) & 0x1C1C1C1Cu) | ((w << 4) & 0x80808080u);
  hi = ((w >> 2) & 0x1C1C1C1Cu) | (w & 0x80808080u);
}

// A UE8M0 byte as the float 2^(e - 127 + extra); byte 0 (a zero scale written for a dead token) is 0
__device__ __forceinline__ float v41_ue8m0_f(uint32_t e, int extra = 0) {
  return e ? __int_as_float(static_cast<int>(e + extra) << 23) : 0.0f;
}

// act_quant of a 32-group held 8 values a lane by the 4 lanes 4 k .. 4 k + 3 of a warp (lane q: values 8 q .. 8 q + 7,
// already rounded to the stored type), every lane of the warp taking part: the lane's 8 codes in FP8 order (values
// 8 q + 0, 2, 4, 6, then 1, 3, 5, 7) and the group's UE8M0 scale byte. The same arithmetic as v41_act_quant32 and
// the CPU runtime's _act_quant.
__device__ __forceinline__ uint2 v41_fp8_quant8(float const (&v)[8], uint32_t &scale_byte) {
  float amax = 0.0f;
#pragma unroll
  for (int e = 0; e < 8; e++) {
    amax = fmaxf(amax, fabsf(v[e]));
  }
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
  amax = fmaxf(amax, 1e-4f);
  uint32_t const e = (__float_as_uint(__fmul_rn(amax, 1.0f / 448.0f)) + 0x7FFFFFu) & 0x7F800000u; // s's bits
  float const inv = __uint_as_float(0x7F000000u - e);                                              // 1 / s
  scale_byte = e >> 23;
  uint16_t q[4];
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q[0]) : "f"(v[2] * inv), "f"(v[0] * inv));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q[1]) : "f"(v[6] * inv), "f"(v[4] * inv));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q[2]) : "f"(v[3] * inv), "f"(v[1] * inv));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(q[3]) : "f"(v[7] * inv), "f"(v[5] * inv));
  return make_uint2(q[0] | static_cast<uint32_t>(q[1]) << 16, q[2] | static_cast<uint32_t>(q[3]) << 16);
}

// 4 E4M3 bytes -> bf16x2 (bytes 0, 2) and (1, 3), values times 2^-120: the magnitude bits at bf16 bits 4..10, the
// sign at 15 (an E4M3 subnormal lands on a bf16 subnormal, exact)
__device__ __forceinline__ void v41_e4m3x4_bf16(uint32_t w, uint32_t &o02, uint32_t &o13) {
  o02 = ((w << 4) & 0x07F007F0u) | ((w << 8) & 0x80008000u);
  o13 = ((w >> 4) & 0x07F007F0u) | (w & 0x80008000u);
}

constexpr int V41_LIN_MMA_SET = 8; // at most this many 16-row tiles' sums a warp holds at once

// shared memory v41_linear_fp8_mma takes: the sums [BATCH][ROWS], then the warps' tile sums
template <int BATCH, int ROWS>
constexpr size_t v41_linear_fp8_mma_smem(int num_warps) {
  constexpr int TILES = (ROWS + 15) / 16, SETS = (TILES + V41_LIN_MMA_SET - 1) / V41_LIN_MMA_SET;
  return (BATCH * ROWS * 4 + 15) / 16 * 16 + static_cast<size_t>(num_warps) * ((TILES + SETS - 1) / SETS) * 512;
}

// The FP8 linear's row dots on tensor cores (mma.sync m16n8k16 bf16, sm80+), the live tokens (num_rows) all at once:
// sums[b * ROWS + r] in shared memory, for every thread after it. As v41_moe_w13_act_mma: the warps split K and
// meet in shared memory in warp order; A is an E4M3 byte's bits (v41_e4m3x4_bf16) times its UE8M0 scale and
// 2^56 (one bf16 multiply, a power of two), w * scale * 2^-64; B is x times 2^64. Word j of a lane's 32-value group
// (k 4 j .. 4 j + 3) is one k16 step, A pairing bytes (0, 2) and (1, 3), B the same k. ROWS pads to 16-row tiles.
template <typename T, int BATCH, int ROWS, int K, int X_STRIDE>
__device__ __forceinline__ void v41_linear_fp8_mma(T const *x, uint8_t const *w, uint8_t const *s, int num_rows,
                                                   float *sums) {
  static_assert(K % 128 == 0 && BATCH <= 8 && X_STRIDE % 8 == 0, "the mma tiles, 16-byte token loads");
  constexpr int TILES = (ROWS + 15) / 16, G = K / 32, CHUNKS = G / 4;
  constexpr int SETS = (TILES + V41_LIN_MMA_SET - 1) / V41_LIN_MMA_SET, SET = (TILES + SETS - 1) / SETS;
  float *part = sums + (BATCH * ROWS + 3) / 4 * 4; // [warps][SET][32 lanes][4]
  int const warp = threadIdx.x / 32, lane = threadIdx.x % 32, num_warps = blockDim.x / 32;
  int const quad = lane / 4, c = lane % 4;
  int const ch0 = warp * CHUNKS / num_warps, ch1 = (warp + 1) * CHUNKS / num_warps;
  for (int t0 = 0; t0 < TILES; t0 += SET) {
    float acc[SET][4];
#pragma unroll
    for (int i = 0; i < SET; i++) {
#pragma unroll
      for (int j = 0; j < 4; j++) {
        acc[i][j] = 0.0f;
      }
    }
#pragma unroll 2
    for (int ch = ch0; ch < ch1; ch++) {
      int const g = 4 * ch + c; // this lane's group
      uint32_t b[16];           // step j: (x 4 j, 4 j + 2), (x 4 j + 1, 4 j + 3)
      if (quad < num_rows) {
        uint4 const *xp = reinterpret_cast<uint4 const *>(x + quad * X_STRIDE + g * 32);
        uint32_t const two64 = (127u + 64u) << 7 | (127u + 64u) << 23;
#pragma unroll
        for (int q = 0; q < 4; q++) {
          uint4 const v = xp[q]; // x 8 q .. 8 q + 7
          b[4 * q + 0] = v41_bf16x2_mul(__byte_perm(v.x, v.y, 0x5410), two64);
          b[4 * q + 1] = v41_bf16x2_mul(__byte_perm(v.x, v.y, 0x7632), two64);
          b[4 * q + 2] = v41_bf16x2_mul(__byte_perm(v.z, v.w, 0x5410), two64);
          b[4 * q + 3] = v41_bf16x2_mul(__byte_perm(v.z, v.w, 0x7632), two64);
        }
      } else {
#pragma unroll
        for (int j = 0; j < 16; j++) {
          b[j] = 0;
        }
      }
#pragma unroll
      for (int i = 0; i < SET; i++) {
        int const t = t0 + i;
        if (t >= TILES) {
          break;
        }
        uint4 wq[2][2];
        uint32_t sc[2];
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
          int const r = 16 * t + quad + 8 * hh;
          if (ROWS % 16 == 0 || r < ROWS) {
            uint4 const *p = reinterpret_cast<uint4 const *>(w + static_cast<size_t>(r) * K + g * 32);
            wq[hh][0] = __ldg(p);
            wq[hh][1] = __ldg(p + 1);
            uint32_t const e = static_cast<uint32_t>(s[r * G + g]) + 56u; // 2^(S - 127) 2^120 2^-64
            sc[hh] = e << 7 | e << 23;
          } else {
            wq[hh][0] = wq[hh][1] = make_uint4(0, 0, 0, 0);
            sc[hh] = 0;
          }
        }
        uint32_t const wl[8] = {wq[0][0].x, wq[0][0].y, wq[0][0].z, wq[0][0].w,
                                wq[0][1].x, wq[0][1].y, wq[0][1].z, wq[0][1].w};
        uint32_t const wh[8] = {wq[1][0].x, wq[1][0].y, wq[1][0].z, wq[1][0].w,
                                wq[1][1].x, wq[1][1].y, wq[1][1].z, wq[1][1].w};
#pragma unroll
        for (int j = 0; j < 8; j++) {
          uint32_t l02, l13, h02, h13;
          v41_e4m3x4_bf16(wl[j], l02, l13);
          v41_e4m3x4_bf16(wh[j], h02, h13);
          uint32_t const a[4] = {v41_bf16x2_mul(l02, sc[0]), v41_bf16x2_mul(h02, sc[1]), v41_bf16x2_mul(l13, sc[0]),
                                 v41_bf16x2_mul(h13, sc[1])};
          v41_mma_bf16(acc[i], a, b[2 * j], b[2 * j + 1]);
        }
      }
    }
#pragma unroll
    for (int i = 0; i < SET; i++) {
#pragma unroll
      for (int j = 0; j < 4; j++) {
        part[((warp * SET + i) * 32 + lane) * 4 + j] = acc[i][j];
      }
    }
    __syncthreads();
    // (tile i, lane l, j): the c fragment's row l / 4 (+ 8 for j >= 2), token 2 (l % 4) + (j & 1)
    for (int u = threadIdx.x; u < SET * 128; u += blockDim.x) {
      int const i = u / 128, l = (u / 4) % 32, j = u % 4;
      int const row = 16 * (t0 + i) + l / 4 + (j >= 2 ? 8 : 0), tok = 2 * (l % 4) + (j & 1);
      if (t0 + i >= TILES || row >= ROWS || tok >= num_rows) {
        continue;
      }
      float sum = 0.0f;
      for (int v = 0; v < num_warps; v++) {
        sum += part[((v * SET + i) * 32 + l) * 4 + j];
      }
      sums[tok * ROWS + row] = sum;
    }
    __syncthreads();
  }
}

// 16 or 4 bytes global -> shared, asynchronous (sm80+); valid false writes zeros (src-size 0, nothing read)
__device__ __forceinline__ void v41_cp_async16(void *dst, void const *src, bool valid) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(dst))),
               "l"(src), "r"(valid ? 16 : 0)
               : "memory");
}
__device__ __forceinline__ void v41_cp_async4(void *dst, void const *src, bool valid) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(dst))),
               "l"(src), "r"(valid ? 4 : 0)
               : "memory");
}
__device__ __forceinline__ void v41_cp_async_commit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}
template <int N>
__device__ __forceinline__ void v41_cp_async_wait() {
  asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}

constexpr int V41_W13_RING = 3; // the W13 mma's cp.async stages a warp: a (chunk, pair) unit each

// v41_moe_w13_act_mma's shared memory: each warp's ring (a unit's 4 rows x 16 B a lane, and their scales), the warps'
// sums after it in the same bytes
__host__ __device__ constexpr size_t v41_moe_w13_act_mma_smem(int num_warps) {
  return static_cast<size_t>(num_warps) * (V41_W13_RING * (2048 + 128) > 6144 ? V41_W13_RING * (2048 + 128) : 6144);
}

constexpr int V41_MMA_SET = 6; // at most this many (gate, up) 16-row pairs' sums a warp holds at once

// One routed expert's W13 + SwiGLU over this task's ROWS gate rows (w_gate, its up rows UP rows later), all its
// live tokens (slots) at once: the warps split K, their sums meet in shared memory in warp order (deterministic),
// then each (row, token) gets v41_packed_swiglu as the SIMT path gives it. A pass over K costs about the same for one
// pair as for six (its loads' latency), so the pairs go in as few, even sets as fit: 9 as 5 + 4, not 4 + 4 + 1.
// A warp's (chunk, pair) units come through a ring of V41_W13_RING stages of its own (cp.async, 2 units ahead of the
// math). smem: v41_moe_w13_act_mma_smem.
// FP8 (patch 0047): x is FP8 rows (v41_fp8_row_bytes(K)). FP8 2: out is the whole actq, FP8 rows of OUT_N values:
// the task's activations are staged in shared memory past the sums (BATCH x ROWS T), then quantized a 32-group at a
// time (ROWS % 32 == 0) into its columns col0 .. + ROWS of each routed (token, slot) row. FP8 1: out stays T, as
// without FP8 (the harness's reference for 2's actq: the same sums).
// SPLIT (patch 0049): the task's rows <= ROWS (a multiple of 32) come at run time; ROWS sizes the sums. A pair's sum
// does not depend on which pairs share its set, so the act is the same bits however the rows are cut.
template <typename T, int BATCH, int ROWS, int K, int TOPK, int UP, int OUT_N, int AQ = 0, int FP8 = 0, int SPLIT = 0>
__device__ __forceinline__ void v41_moe_w13_act_mma(T const *x, uint8_t const *w, uint8_t const *s, uint32_t slots,
                                                    T *out, float limit, int col0 = 0, int rows = ROWS) {
  static_assert(!(AQ && FP8), "FP8 B is quantized by its producer");
  static_assert(FP8 != 2 || (ROWS % 32 == 0 && OUT_N % 32 == 0), "actq: whole 32-groups a task");
  static_assert(ROWS % 16 == 0 && K % 128 == 0 && BATCH <= 8, "the mma tiles");
  static_assert(!SPLIT || ROWS % 32 == 0, "SPLIT: whole 32-row groups");
  constexpr int PM = ROWS / 16, G = K / 32, CHUNKS = G / 4, ROW_BYTES = K / 2;
  constexpr int SETS = (PM + V41_MMA_SET - 1) / V41_MMA_SET;
  // SPLIT: up to V41_MMA_SET pairs a set, sized at run time as the constexpr SET is
  constexpr int SET = SPLIT ? (PM < V41_MMA_SET ? PM : V41_MMA_SET) : (PM + SETS - 1) / SETS;
  int const P = SPLIT ? rows / 16 : PM;
  int const set = SPLIT ? (P + (P + V41_MMA_SET - 1) / V41_MMA_SET - 1) / ((P + V41_MMA_SET - 1) / V41_MMA_SET) : SET;
  extern __shared__ char smem[];
  float *part = reinterpret_cast<float *>(smem); // [warps][SET][2][32 lanes][4]
  int const warp = threadIdx.x / 32, lane = threadIdx.x % 32, num_warps = blockDim.x / 32;
  T *stage = reinterpret_cast<T *>(smem + v41_moe_w13_act_mma_smem(num_warps)); // FP8 2: [BATCH][ROWS]
  int const quad = lane / 4, c = lane % 4;
  int const ch0 = warp * CHUNKS / num_warps, ch1 = (warp + 1) * CHUNKS / num_warps;
  bool const routed = quad < BATCH && ((slots >> (4 * quad)) & 15) != 0; // this lane's B token
  constexpr int RING = V41_W13_RING;
  uint4 *ring_w = reinterpret_cast<uint4 *>(smem) + warp * RING * 128;                        // [warps][RING][4 rows][32]
  uint32_t *ring_s = reinterpret_cast<uint32_t *>(reinterpret_cast<uint4 *>(smem) + num_warps * RING * 128) +
                     warp * RING * 32;                                                         // [warps][RING][32 rows]
  for (int p0 = 0; p0 < P; p0 += set) {
    int const pairs = P - p0 < set ? P - p0 : set;
    // the issue side: unit (in_ch, p0 + in_i) at in_w / in_s (row 16 (p0 + in_i) + quad, lane c's bytes of chunk in_ch)
    int in_ch = ch0, in_i = 0, in_st = 0;
    uint8_t const *in_w = w + static_cast<size_t>(16 * p0 + quad) * ROW_BYTES + (4 * ch0 + c) * 16;
    uint8_t const *in_s = s + (16 * p0 + quad) * G + 4 * ch0;
    int const s_row = ((c >> 1) * UP + 8 * (c & 1)) * G;
    auto issue = [&]() { // rows h UP + 8 hh past in_w's
      if (in_ch < ch1) {
#pragma unroll
        for (int h = 0; h < 2; h++) {
#pragma unroll
          for (int hh = 0; hh < 2; hh++) {
            // FP8: row quad's group c at slot c ^ (quad / 2 % 4), so the warp's reads of word c of one group (8 rows)
            // hit 32 banks
            v41_cp_async16(ring_w + (in_st * 4 + 2 * h + hh) * 32 + (FP8 ? quad * 4 + (c ^ ((quad >> 1) & 3)) : lane),
                           in_w + static_cast<size_t>(h * UP + 8 * hh) * ROW_BYTES, true);
          }
        }
        v41_cp_async4(ring_s + in_st * 32 + c * 8 + quad, in_s + s_row, true); // lane c: row (c / 2, c % 2)'s scales
        in_st = in_st + 1 == RING ? 0 : in_st + 1;
        in_w += 16 * ROW_BYTES;
        in_s += 16 * G;
        if (++in_i == pairs) {
          in_i = 0;
          in_ch++;
          in_w += 64 - static_cast<ptrdiff_t>(pairs) * 16 * ROW_BYTES;
          in_s += 4 - pairs * 16 * G;
        }
      }
      v41_cp_async_commit();
    };
#pragma unroll
    for (int u = 0; u < RING - 1; u++) {
      issue();
    }
    int st = 0;
    float acc[SET][2][4];
#pragma unroll
    for (int i = 0; i < SET; i++) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
          acc[i][h][j] = 0.0f;
        }
      }
    }
    if constexpr (FP8) {
      uint8_t const *xq = reinterpret_cast<uint8_t const *>(x);
      constexpr int XS = v41_fp8_row_bytes(K);
      int const sw = (quad >> 1) & 3;
      // the c fragment's tokens 2 c, 2 c + 1: their scales (0 for a token not routed here; its B is zero too)
      int const t0 = 2 * c, t1 = 2 * c + 1;
      bool const r0 = t0 < BATCH && ((slots >> (4 * t0)) & 15) != 0, r1 = t1 < BATCH && ((slots >> (4 * t1)) & 15) != 0;
#pragma unroll 2
      for (int ch = ch0; ch < ch1; ch++) {
        uint32_t b[4][2]; // group 4 ch + gq: lane c's 8 codes of token quad
#pragma unroll
        for (int gq = 0; gq < 4; gq++) {
          uint2 const v = routed ? *reinterpret_cast<uint2 const *>(xq + quad * XS + (4 * ch + gq) * 32 + 8 * c)
                                 : make_uint2(0, 0);
          b[gq][0] = v.x;
          b[gq][1] = v.y;
        }
        uint32_t const xs0 = r0 ? *reinterpret_cast<uint32_t const *>(xq + t0 * XS + K + 4 * ch) : 0u;
        uint32_t const xs1 = r1 ? *reinterpret_cast<uint32_t const *>(xq + t1 * XS + K + 4 * ch) : 0u;
#pragma unroll
        for (int i = 0; i < SET; i++) {
          if (i >= pairs) {
            break;
          }
          v41_cp_async_wait<RING - 2>();
          __syncwarp();
          uint32_t wd[2][2][4], se[2][2]; // (gate | up, row quad | quad + 8): word c of each group, the 4 scales
#pragma unroll
          for (int h = 0; h < 2; h++) {
#pragma unroll
            for (int hh = 0; hh < 2; hh++) {
              uint32_t const *row = reinterpret_cast<uint32_t const *>(ring_w + (st * 4 + 2 * h + hh) * 32 + quad * 4);
#pragma unroll
              for (int gq = 0; gq < 4; gq++) {
                wd[h][hh][gq] = row[(gq ^ sw) * 4 + c];
              }
              se[h][hh] = ring_s[st * 32 + (2 * h + hh) * 8 + quad];
            }
          }
          __syncwarp();
          issue(); // into the stage the unit before this one read
          st = st + 1 == RING ? 0 : st + 1;
#pragma unroll
          for (int gq = 0; gq < 4; gq++) {
            float const x0 = v41_ue8m0_f(xs0 >> (8 * gq) & 255u), x1 = v41_ue8m0_f(xs1 >> (8 * gq) & 255u);
#pragma unroll
            for (int h = 0; h < 2; h++) {
              uint32_t a[4];
              v41_e2m1x8_e4m3(wd[h][0][gq], a[0], a[2]);
              v41_e2m1x8_e4m3(wd[h][1][gq], a[1], a[3]);
              float cf[4];
              v41_mma_e4m3(cf, a, b[gq][0], b[gq][1]);
              float const w0 = v41_ue8m0_f(se[h][0] >> (8 * gq) & 255u, 6); // the A codes' 2^-6
              float const w1 = v41_ue8m0_f(se[h][1] >> (8 * gq) & 255u, 6);
              acc[i][h][0] = fmaf(cf[0], w0 * x0, acc[i][h][0]);
              acc[i][h][1] = fmaf(cf[1], w0 * x1, acc[i][h][1]);
              acc[i][h][2] = fmaf(cf[2], w1 * x0, acc[i][h][2]);
              acc[i][h][3] = fmaf(cf[3], w1 * x1, acc[i][h][3]);
            }
          }
        }
      }
    } else {
  #pragma unroll 2
      for (int ch = ch0; ch < ch1; ch++) {
        int const g = 4 * ch + c; // this lane's group
        uint32_t b[16];
        if (routed) {
          uint4 const *xp = reinterpret_cast<uint4 const *>(x + quad * K + g * 32);
          uint32_t const two64 = (127u + 64u) << 7 | (127u + 64u) << 23;
          uint4 x4[4];
  #pragma unroll
          for (int j = 0; j < 4; j++) {
            x4[j] = xp[j];
          }
          if constexpr (AQ) {
            v41_act_quant32_x2p64(x4);
          }
  #pragma unroll
          for (int j = 0; j < 4; j++) {
            uint4 const q = x4[j]; // x 8 j .. 8 j + 7: (x0 x1) (x2 x3) (x4 x5) (x6 x7)
            b[4 * j + 0] = v41_b_pair<AQ>(__byte_perm(q.x, q.z, 0x5410), two64); // x0, x4
            b[4 * j + 1] = v41_b_pair<AQ>(__byte_perm(q.x, q.z, 0x7632), two64); // x1, x5
            b[4 * j + 2] = v41_b_pair<AQ>(__byte_perm(q.y, q.w, 0x5410), two64); // x2, x6
            b[4 * j + 3] = v41_b_pair<AQ>(__byte_perm(q.y, q.w, 0x7632), two64); // x3, x7
          }
        } else {
  #pragma unroll
          for (int j = 0; j < 16; j++) {
            b[j] = 0;
          }
        }
  #pragma unroll
        for (int i = 0; i < SET; i++) {
          if (i >= pairs) {
            break;
          }
          v41_cp_async_wait<RING - 2>();
          __syncwarp();
          uint4 wq[2][2];
          uint32_t sc[2][2];
  #pragma unroll
          for (int h = 0; h < 2; h++) {
  #pragma unroll
            for (int hh = 0; hh < 2; hh++) {
              wq[h][hh] = ring_w[(st * 4 + 2 * h + hh) * 32 + lane];
              uint32_t const e = ((ring_s[st * 32 + (2 * h + hh) * 8 + quad] >> (8 * c)) & 255u) + 62u; // 2^(S - 127) 2^126 2^-64
              sc[h][hh] = e << 7 | e << 23;
            }
          }
          __syncwarp();
          issue(); // into the stage the unit before this one read
          st = st + 1 == RING ? 0 : st + 1;
  #pragma unroll
          for (int h = 0; h < 2; h++) {
            uint32_t const wl[4] = {wq[h][0].x, wq[h][0].y, wq[h][0].z, wq[h][0].w};
            uint32_t const wh[4] = {wq[h][1].x, wq[h][1].y, wq[h][1].z, wq[h][1].w};
  #pragma unroll
            for (int j = 0; j < 4; j++) {
              uint32_t al[4], ah[4];
              v41_e2m1x8_bf16(wl[j], al);
              v41_e2m1x8_bf16(wh[j], ah);
  #pragma unroll
              for (int t = 0; t < 4; t++) {
                al[t] = v41_bf16x2_mul(al[t], sc[h][0]);
                ah[t] = v41_bf16x2_mul(ah[t], sc[h][1]);
              }
              uint32_t const a1[4] = {al[0], ah[0], al[1], ah[1]};
              uint32_t const a2[4] = {al[2], ah[2], al[3], ah[3]};
              v41_mma_bf16(acc[i][h], a1, b[4 * j + 0], b[4 * j + 1]);
              v41_mma_bf16(acc[i][h], a2, b[4 * j + 2], b[4 * j + 3]);
            }
          }
        }
      }
    }
    v41_cp_async_wait<0>();
    __syncthreads(); // the rings are done before the sums take their bytes
#pragma unroll
    for (int i = 0; i < SET; i++) {
#pragma unroll
      for (int h = 0; h < 2; h++) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
          part[(((warp * SET + i) * 2 + h) * 32 + lane) * 4 + j] = acc[i][h][j];
        }
      }
    }
    __syncthreads();
    // (pair i, lane l, j): the c fragment's row l / 4 (+ 8 for j >= 2), token 2 (l % 4) + (j & 1)
    for (int t = threadIdx.x; t < SET * 128; t += blockDim.x) {
      int const i = t / 128, l = (t / 4) % 32, j = t % 4;
      int const tok = 2 * (l % 4) + (j & 1);
      int const slot = tok < BATCH ? (slots >> (4 * tok)) & 15 : 0;
      if (i >= pairs || slot == 0) {
        continue;
      }
      float gate = 0.0f, up = 0.0f;
      for (int v = 0; v < num_warps; v++) {
        gate += part[(((v * SET + i) * 2 + 0) * 32 + l) * 4 + j];
        up += part[(((v * SET + i) * 2 + 1) * 32 + l) * 4 + j];
      }
      int const row = 16 * (p0 + i) + l / 4 + (j >= 2 ? 8 : 0);
      if constexpr (FP8 == 2) {
        stage[tok * ROWS + row] = v41_packed_swiglu<T>(gate, up, limit);
      } else {
        out[(tok * TOPK + slot - 1) * OUT_N + row] = v41_packed_swiglu<T>(gate, up, limit);
      }
    }
    __syncthreads();
  }
  if constexpr (FP8 == 2) { // the staged activations -> actq: unit (token, group), 4 lanes of 8 values; whole warps
    constexpr int XS = v41_fp8_row_bytes(OUT_N);
    int const GROUPS = rows / 32;
    uint8_t *aq = reinterpret_cast<uint8_t *>(out);
    for (int base = warp * 32; base < BATCH * GROUPS * 4; base += blockDim.x) {
      int const t = base + lane, unit = t / 4, q = t % 4;
      int const tok = unit / GROUPS, gi = unit % GROUPS;
      int const slot = tok < BATCH ? (slots >> (4 * tok)) & 15 : 0;
      float v[8];
#pragma unroll
      for (int e = 0; e < 8; e++) {
        v[e] = slot ? static_cast<float>(stage[tok * ROWS + gi * 32 + 8 * q + e]) : 0.0f;
      }
      uint32_t scale;
      uint2 const codes = v41_fp8_quant8(v, scale);
      if (slot) {
        uint8_t *row = aq + static_cast<size_t>(tok * TOPK + slot - 1) * XS;
        int const col = col0 + gi * 32;
        *reinterpret_cast<uint2 *>(row + col + 8 * q) = codes;
        if (q == 0) {
          row[OUT_N + col / 32] = static_cast<uint8_t>(scale);
        }
      }
    }
    __syncthreads(); // stage is the next expert's
  }
}

// SPLIT's task -> (expert, columns) (patch 0049): `tasks` tasks over n useful experts of `groups` 32-column groups
// each. Every expert gets c = min(groups, tasks / n) chunks, chunk j its groups [j groups / c, (j + 1) groups / c):
// task i takes expert k = i % n, chunk i / n, and is idle (false) from i = n c on. So each (expert, group) has one
// task, and a chunk is at most ceil(groups / c) groups: no more than a static split's groups / Y whenever n <=
// tasks / Y. moe_device_check proves both for every n up to 48 on this code.
__host__ __device__ __forceinline__ bool v41_moe_split_chunk(int i, int n, int tasks, int groups, int &k, int &g0,
                                                             int &g1) {
  if (n <= 0) {
    return false;
  }
  int const c = tasks / n < groups ? tasks / n : groups, j = i / n;
  if (j >= c) {
    return false;
  }
  k = i % n;
  g0 = j * groups / c;
  g1 = (j + 1) * groups / c;
  return true;
}

template <typename T,
          int BATCH,
          int ROWS,
          int K,
          int FMT,
          int N_FULL,
          int EXPERTS,
          int TOPK,
          int EXPERT_STRIDE,
          bool W13,
          int EXPERT_LO = 0,
          int LOCAL_EXPERTS = EXPERTS,
          int ACT = 0,
          int AQ = 0,
          int FP8 = 0,
          int SPLIT = 0>
__device__ __forceinline__ void
    v41_moe_packed_hopper_impl(void const *x_ptr,
                               void const *w_ptr,
                               void const *s_ptr,
                               void const *routing_ptr,
                               void const *mask_ptr,
                               void *output_ptr,
                               int expert_offset,
                               int num_rows = BATCH,
                               int column_task = 0,
                               float limit = 0.0f) {
  constexpr int ROW_BYTES = FMT == V41_PACKED_FP8 ? K : K / 2;
  constexpr int OUT_N = ACT ? N_FULL / 2 : N_FULL; // an output row's width
  constexpr int UP = N_FULL / 2;                   // gate row -> its up row
  static_assert(BATCH <= 8 && TOPK <= 15, "a token's slot is a 4-bit field");
  static_assert(!ACT || W13, "the SwiGLU epilogue follows W13");
  static_assert(!AQ || (ACT && FMT == V41_PACKED_FP4 && ROWS % 16 == 0 && K % 128 == 0),
                "act_quant (AQ) is on the W13 + SwiGLU mma path only");
  static_assert(!FP8 || (ACT && FMT == V41_PACKED_FP4 && ROWS % 16 == 0 && K % 128 == 0),
                "FP8 B (x_ptr: v41_fp8_row_bytes(K)-byte rows) is on the W13 + SwiGLU mma path only");
  T const *x = static_cast<T const *>(x_ptr);
  uint8_t const *w = static_cast<uint8_t const *>(w_ptr);
  uint8_t const *s = static_cast<uint8_t const *>(s_ptr);
  int const *routing = static_cast<int const *>(routing_ptr);
  int const *mask = static_cast<int const *>(mask_ptr);
  T *out = static_cast<T *>(output_ptr);
  int const warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  int const num_warps = blockDim.x / 32;
  static_assert(EXPERT_LO >= 0 && EXPERT_LO + LOCAL_EXPERTS <= EXPERTS,
                "the local experts must lie inside the routed range");
  int const active = mask[EXPERTS];
  if constexpr (SPLIT) {
    // patch 0049 (MPK_MOE_SPLIT=active): the EXPERT_STRIDE x OUT_N / ROWS tasks cut the step's useful experts (held
    // here, a live token routed) by v41_moe_split_chunk, not one mask entry and a fixed ROWS each. out is the
    // whole act. Another rank's expert gets no task: nothing reads its slots' act (the combine and the W2 take this
    // rank's experts only).
    static_assert(ACT && FMT == V41_PACKED_FP4 && ROWS % 32 == 0 && OUT_N % ROWS == 0 && K % 128 == 0,
                  "SPLIT is on the W13 + SwiGLU mma path, whole 32-row groups");
    extern __shared__ char smem[];
    // the useful experts in mask order, as every task of the layer sees them: thread a tests mask entry a (the mask
    // holds at most EXPERT_STRIDE = R x top-k), one round of loads; then a warp prefix. The list sits past the mma's
    // rings, sums and the FP8 2 stage, so it outlives the call. smem: [0, 1] the two warps' counts, then the experts,
    // then their slots.
    static_assert(EXPERT_STRIDE <= 64, "the scan: two warps of mask entries");
    // wire's block is 128, so two warps cover the mask; a shorter block cannot see every entry of a longer one
    if (blockDim.x < active && blockDim.x < EXPERT_STRIDE) {
      if (threadIdx.x == 0) {
        asm("trap;");
      }
      return;
    }
    int *useful = reinterpret_cast<int *>(smem + v41_moe_w13_act_mma_smem(num_warps) +
                                          (FP8 == 2 ? sizeof(T) * BATCH * ROWS : 0));
    uint32_t *useful_slots = reinterpret_cast<uint32_t *>(useful + 2 + EXPERT_STRIDE);
    int const a = threadIdx.x;
    uint32_t mine = 0;
    int e_a = 0;
    if (a < active && a < EXPERT_STRIDE) {
      e_a = mask[a];
      if (e_a >= EXPERT_LO && e_a < EXPERT_LO + LOCAL_EXPERTS) {
#pragma unroll
        for (int b = 0; b < BATCH; b++) {
          int const slot = b < num_rows ? routing[e_a * BATCH + b] : 0;
          if (slot > 0) {
            mine |= static_cast<uint32_t>(slot) << (4 * b);
          }
        }
      }
    }
    unsigned const ballot = __ballot_sync(0xffffffffu, mine != 0);
    if (warp < 2 && lane == 0) {
      useful[warp] = __popc(ballot);
    }
    __syncthreads();
    if (mine != 0) {
      int const at = (warp ? useful[0] : 0) + __popc(ballot & ((1u << lane) - 1));
      useful[2 + at] = e_a;
      useful_slots[at] = mine;
    }
    __syncthreads();
    int k, g0, g1;
    bool const busy = v41_moe_split_chunk(column_task * EXPERT_STRIDE + expert_offset, useful[0] + useful[1],
                                          EXPERT_STRIDE * (OUT_N / ROWS), OUT_N / 32, k, g0, g1);
    int const e = busy ? useful[2 + k] : 0;
    uint32_t const slots = busy ? useful_slots[k] : 0;
    if (!busy) {
      return;
    }
    int const col0 = 32 * g0;
    size_t const base = static_cast<size_t>(e - EXPERT_LO) * N_FULL + col0;
    v41_moe_w13_act_mma<T, BATCH, ROWS, K, TOPK, UP, OUT_N, AQ, FP8, 1>(
        x, w + base * ROW_BYTES, s + base * (K / 32), slots, FP8 == 2 ? out : out + col0, limit, col0,
        32 * (g1 - g0));
    return;
  } else
  for (int a = expert_offset; a < active; a += EXPERT_STRIDE) {
    int const e = mask[a];
    uint32_t slots = 0; // the live tokens routed to e, 4 bits each
#pragma unroll
    for (int b = 0; b < BATCH; b++) {
      int const slot = b < num_rows ? routing[e * BATCH + b] : 0;
      if (slot > 0) {
        slots |= static_cast<uint32_t>(slot) << (4 * b);
      }
    }
    if (slots == 0) { // only dead rows route here: no weight to read
      continue;
    }
    if (e < EXPERT_LO || e >= EXPERT_LO + LOCAL_EXPERTS) {
      // another rank holds e: its slots contribute zero here
#pragma unroll
      for (int b = 0; b < BATCH; b++) {
        int const slot = (slots >> (4 * b)) & 15;
        if (slot && FP8 == 2) { // zero codes and scales for the task's columns of actq
          uint8_t *row = reinterpret_cast<uint8_t *>(out) + static_cast<size_t>(b * TOPK + slot - 1) *
                                                               v41_fp8_row_bytes(OUT_N);
          for (int r = threadIdx.x; r < ROWS + ROWS / 32; r += blockDim.x) {
            row[r < ROWS ? column_task * ROWS + r : OUT_N + column_task * (ROWS / 32) + r - ROWS] = 0;
          }
        } else if (slot) {
          T *ob = out + (b * TOPK + slot - 1) * OUT_N;
          for (int r = threadIdx.x; r < ROWS; r += blockDim.x) {
            ob[r] = T(0.0f);
          }
        }
      }
      continue;
    }
    // this task's first weight row of e (ACT: the weight is whole)
    size_t const base = static_cast<size_t>(e - EXPERT_LO) * N_FULL +
                        (ACT ? static_cast<size_t>(column_task) * ROWS : 0);
    if constexpr (ACT && FMT == V41_PACKED_FP4 && ROWS % 16 == 0 && K % 128 == 0) {
      v41_moe_w13_act_mma<T, BATCH, ROWS, K, TOPK, UP, OUT_N, AQ, FP8>(
          x, w + base * ROW_BYTES, s + base * (K / 32), slots, out, limit, column_task * ROWS);
      continue;
    }
    // one live token routed here (a decode step, or an expert the others do
    // not share): its row alone, through the batch-1 dot
    int const lead = (__ffs(static_cast<int>(slots)) - 1) / 4;
    int const lead_slot = (slots >> (4 * lead)) & 15;
    bool const single = BATCH == 1 || (slots >> (4 * lead)) <= 15;
    T const *x_lead =
        W13 ? x + lead * K : x + (lead * TOPK + lead_slot - 1) * K;
    T *out_lead = out + (lead * TOPK + lead_slot - 1) * OUT_N;
    for (int r = warp; r < ROWS; r += num_warps) {
      size_t const row = base + r;
      if (single) {
        float acc[1] = {0.0f}, up[1] = {0.0f};
        v41_packed_row_dot<T, FMT, K, 1>(
            w + row * ROW_BYTES, s + row * (K / 32), x_lead, K, lane, acc);
        if constexpr (ACT) {
          v41_packed_row_dot<T, FMT, K, 1>(w + (row + UP) * ROW_BYTES,
                                           s + (row + UP) * (K / 32), x_lead,
                                           K, lane, up);
        }
        float const sum = v41_packed_warp_sum(acc[0]);
        float const u = ACT ? v41_packed_warp_sum(up[0]) : 0.0f;
        if (lane == 0) {
          out_lead[r] = ACT ? v41_packed_swiglu<T>(sum, u, limit) : T(sum);
        }
        continue;
      }
      if constexpr (BATCH > 1) {
        float acc[BATCH], up[BATCH];
#pragma unroll
        for (int b = 0; b < BATCH; b++) {
          acc[b] = 0.0f;
          up[b] = 0.0f;
        }
        v41_packed_routed_dot<T, FMT, K, BATCH, TOPK, W13>(
            w + row * ROW_BYTES, s + row * (K / 32), x, slots, lane, acc);
        if constexpr (ACT) {
          v41_packed_routed_dot<T, FMT, K, BATCH, TOPK, W13>(
              w + (row + UP) * ROW_BYTES, s + (row + UP) * (K / 32), x, slots,
              lane, up);
        }
#pragma unroll
        for (int b = 0; b < BATCH; b++) {
          int const slot = (slots >> (4 * b)) & 15;
          if (slot) {
            float const sum = v41_packed_warp_sum(acc[b]);
            float const u = ACT ? v41_packed_warp_sum(up[b]) : 0.0f;
            if (lane == 0) {
              out[(b * TOPK + slot - 1) * OUT_N + r] =
                  ACT ? v41_packed_swiglu<T>(sum, u, limit) : T(sum);
            }
          }
        }
      }
    }
  }
} // SPLIT 0: one mask entry and a fixed ROWS

constexpr int V41_COMBINE_RING = 3; // the combine's cp.async stages a warp (2 chunks in flight past the one in use)

// v41_moe_w2_combine_mma's shared memory: the routed list, shared_y and ys, then each warp's ring (weights 1 KB and
// scales 128 B a stage, lane-major: no bank conflicts). The routed W2 at 256 threads, BATCH 8: 65 KB.
template <typename T, int BATCH, int ROWS, int TOPK, int LOCAL_EXPERTS>
__host__ __device__ constexpr size_t v41_moe_w2_combine_ring_offset() {
  constexpr int MAX_ROUTED = LOCAL_EXPERTS < BATCH * TOPK ? LOCAL_EXPERTS : BATCH * TOPK;
  return (16 + 8 * MAX_ROUTED + 4 * ROWS * BATCH + sizeof(T) * MAX_ROUTED * ((ROWS + 15) / 16) * 16 * 8 + 15) / 16 *
         16;
}
template <typename T, int BATCH, int ROWS, int TOPK, int LOCAL_EXPERTS>
__host__ __device__ constexpr size_t v41_moe_w2_combine_smem(int num_warps) {
  return v41_moe_w2_combine_ring_offset<T, BATCH, ROWS, TOPK, LOCAL_EXPERTS>() +
         static_cast<size_t>(num_warps) * V41_COMBINE_RING * (1024 + 128);
}

// mma.sync path of E3's routed W2 (FP4), the operands as v41_moe_w13_act_mma's. The task's rows go in 16-row tiles
// (40 as 3, the last half empty); a work item is one routed expert's tile over all of K, so no warp sums meet but an
// item's own. K is whole 32-groups: a last chunk of fewer than 4 (a TP-in-expert rank's slice, K 576 = 4.5 chunks)
// gets zeros for its missing groups (cp.async zero-fill, no x read); scale rows that are not whole words (K / 32 % 4)
// are read a byte a lane, a chunk ahead, instead of through the ring. An item's dots are rounded to bf16 into shared
// memory as experts_w2 stored them, and the combine sums them as before: out = bf16(shared) + sum over the experts,
// ascending, of y * topk_weight (fp32, one rounding). The shared expert's W2 (FP8, KS short) stays the SIMT row dot.
// smem: v41_moe_w2_combine_smem.
template <typename T, int BATCH, int ROWS, int K, int N, int KS, int EXPERTS, int TOPK, int EXPERT_LO,
          int LOCAL_EXPERTS, int AQ = 0, int FP8 = 0>
__device__ __forceinline__ void v41_moe_w2_combine_mma(T const *act, uint8_t const *w, uint8_t const *s,
                                                       int const *routing, float const *weight, T const *sx,
                                                       uint8_t const *sw, uint8_t const *ss, T *out, int num_rows) {
  constexpr int ROW_BYTES = K / 2, G = K / 32, CHUNKS = (G + 3) / 4, TILES = (ROWS + 15) / 16;
  constexpr bool WORD_SCALES = G % 4 == 0; // a chunk's 4 scale bytes of a row are one aligned word
  static_assert(K % 32 == 0, "whole 32-groups");
  constexpr int MAX_ROUTED = LOCAL_EXPERTS < BATCH * TOPK ? LOCAL_EXPERTS : BATCH * TOPK;
  constexpr size_t RING_OFFSET = v41_moe_w2_combine_ring_offset<T, BATCH, ROWS, TOPK, LOCAL_EXPERTS>();
  extern __shared__ char smem[];
  int *routed_count = reinterpret_cast<int *>(smem);
  int *routed_expert = routed_count + 4;                                               // [MAX_ROUTED] local index
  uint32_t *routed_slots = reinterpret_cast<uint32_t *>(routed_expert + MAX_ROUTED);  // [MAX_ROUTED]
  float *shared_y = reinterpret_cast<float *>(routed_slots + MAX_ROUTED);             // [ROWS][BATCH]
  T *ys = reinterpret_cast<T *>(shared_y + ROWS * BATCH);                              // [MAX_ROUTED][TILES 16][8]
  int const warp = threadIdx.x / 32, lane = threadIdx.x % 32, num_warps = blockDim.x / 32;
  int const quad = lane / 4, c = lane % 4;
  if (warp == 0) { // this rank's routed experts, ascending, with their live tokens' slots (4 bits each)
    int count = 0;
    for (int base = 0; base < LOCAL_EXPERTS; base += 32) {
      uint32_t mine = 0;
      if (base + lane < LOCAL_EXPERTS) {
#pragma unroll
        for (int b = 0; b < BATCH; b++) {
          int const slot = b < num_rows ? routing[(EXPERT_LO + base + lane) * BATCH + b] : 0;
          if (slot > 0) {
            mine |= static_cast<uint32_t>(slot) << (4 * b);
          }
        }
      }
      uint32_t const ballot = __ballot_sync(0xffffffff, mine != 0);
      if (mine != 0) {
        int const at = count + __popc(ballot & ((1u << lane) - 1u));
        routed_expert[at] = base + lane;
        routed_slots[at] = mine;
      }
      count += __popc(ballot);
    }
    if (lane == 0) {
      *routed_count = count;
    }
  }
  for (int r = warp; r < ROWS; r += num_warps) { // the shared expert: x_shared as shared_w2 stored it
    float acc[BATCH];
#pragma unroll
    for (int b = 0; b < BATCH; b++) {
      acc[b] = 0.0f;
    }
    v41_packed_row_dot<T, V41_PACKED_FP8, KS, BATCH>(sw + static_cast<size_t>(r) * KS, ss + r * (KS / 32), sx, KS,
                                                    lane, acc);
#pragma unroll
    for (int b = 0; b < BATCH; b++) {
      float const y = static_cast<float>(T(v41_packed_warp_sum(acc[b])));
      if (lane == 0) {
        shared_y[r * BATCH + b] = y;
      }
    }
  }
  __syncthreads();
  int const routed = *routed_count;
  // A warp's items (expert, tile) in turn, chunk by chunk; each chunk's weight rows and scales come through a ring of
  // RING stages of the warp's own (cp.async, RING - 1 chunks ahead of the math, across items), the token rows a chunk
  // ahead in registers.
  constexpr int RING = V41_COMBINE_RING;
  uint4 *ring_w = reinterpret_cast<uint4 *>(smem + RING_OFFSET) + warp * RING * 64; // [warps][RING][r0 / r1][32]
  uint32_t *ring_s = reinterpret_cast<uint32_t *>(reinterpret_cast<uint4 *>(smem + RING_OFFSET) +
                                                  num_warps * RING * 64) + warp * RING * 32;          // [warps][RING][32]
  int const items = routed * TILES;
  // the issue side: item `in_item`, chunk `in_ch`
  int in_item = warp, in_ch = 0, in_st = 0;
  uint8_t const *in_w0 = nullptr, *in_w1 = nullptr, *in_s0 = nullptr, *in_s1 = nullptr;
  bool in_v0 = false, in_v1 = false;
  auto in_rows = [&]() {
    if (in_item < items) {
      int const i = in_item / TILES, tile = in_item % TILES;
      size_t const er = static_cast<size_t>(routed_expert[i]) * N;
      int const r0 = 16 * tile + quad, r1 = r0 + 8;
      in_v0 = r0 < ROWS;
      in_v1 = r1 < ROWS;
      in_w0 = w + (er + (in_v0 ? r0 : 0)) * ROW_BYTES + c * 16;
      in_w1 = w + (er + (in_v1 ? r1 : 0)) * ROW_BYTES + c * 16;
      in_s0 = s + (er + (in_v0 ? r0 : 0)) * G;
      in_s1 = s + (er + (in_v1 ? r1 : 0)) * G;
    }
  };
  auto issue = [&]() {
    if (in_item < items) {
      bool const group = 4 * in_ch + c < G; // lane c's group of the chunk exists
      int const at = FP8 ? quad * 4 + (c ^ ((quad >> 1) & 3)) : lane; // FP8: as v41_moe_w13_act_mma's ring
      v41_cp_async16(ring_w + in_st * 64 + at, in_w0 + in_ch * 64, in_v0 && group);
      v41_cp_async16(ring_w + in_st * 64 + 32 + at, in_w1 + in_ch * 64, in_v1 && group);
      if constexpr (WORD_SCALES) { // lane c 0 / 1: row r0 / r1's 4 scale bytes; c 2 / 3 zero a spare word
        v41_cp_async4(ring_s + in_st * 32 + c * 8 + quad, (c & 1 ? in_s1 : in_s0) + 4 * in_ch,
                      c < 2 && (c ? in_v1 : in_v0));
      }
      in_st = in_st + 1 == RING ? 0 : in_st + 1;
      if (++in_ch == CHUNKS) {
        in_ch = 0;
        in_item += num_warps;
        in_rows();
      }
    }
    v41_cp_async_commit();
  };
  in_rows();
#pragma unroll
  for (int u = 0; u < RING - 1; u++) {
    issue();
  }
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  int st = 0;
  for (int item = warp; item < items; item += num_warps) {
    int const i = item / TILES, tile = item % TILES;
    uint32_t const slots = routed_slots[i];
    int const slot = quad < BATCH ? (slots >> (4 * quad)) & 15 : 0; // B token quad's slot here
    uint4 const *xrow = reinterpret_cast<uint4 const *>(act + (quad * TOPK + (slot ? slot - 1 : 0)) * K) + c * 4;
    // FP8: act is actq, v41_fp8_row_bytes(K)-byte rows; the c fragment's tokens 2 c, 2 c + 1 and their rows' scales
    constexpr int XS = v41_fp8_row_bytes(K);
    uint8_t const *aq = reinterpret_cast<uint8_t const *>(act);
    int const st0 = 2 * c < BATCH ? (slots >> (8 * c)) & 15 : 0, st1 = 2 * c + 1 < BATCH ? (slots >> (8 * c + 4)) & 15 : 0;
    uint8_t const *qrow = aq + (quad * TOPK + (slot ? slot - 1 : 0)) * XS + 8 * c;
    uint8_t const *srow_t0 = aq + (2 * c * TOPK + (st0 ? st0 - 1 : 0)) * XS + K;
    uint8_t const *srow_t1 = aq + ((2 * c + 1) * TOPK + (st1 ? st1 - 1 : 0)) * XS + K;
    // !WORD_SCALES: rows r0 / r1's scale bytes of lane c's groups, from global
    size_t const er = static_cast<size_t>(routed_expert[i]) * N;
    int const r0 = 16 * tile + quad, r1 = r0 + 8;
    uint8_t const *srow0 = s + (er + (r0 < ROWS ? r0 : 0)) * G + c, *srow1 = s + (er + (r1 < ROWS ? r1 : 0)) * G + c;
    uint4 xa[4], xb[4];
    uint32_t sa[2], sb[2];
    auto load_x = [&](int ch, uint4 (&x4)[4], uint32_t (&s2)[2]) {
      bool const group = 4 * ch + c < G;
      if constexpr (FP8) { // x4[gq].x, .y: lane c's 8 codes of group 4 ch + gq; x4[0].z, .w: tokens 2 c, 2 c + 1's
#pragma unroll                 // scale bytes of the chunk's groups
        for (int gq = 0; gq < 4; gq++) {
          uint2 const v = slot && 4 * ch + gq < G ? *reinterpret_cast<uint2 const *>(qrow + (4 * ch + gq) * 32)
                                                  : make_uint2(0, 0);
          x4[gq] = make_uint4(v.x, v.y, 0, 0);
        }
        x4[0].z = st0 ? *reinterpret_cast<uint32_t const *>(srow_t0 + 4 * ch) : 0u; // pad bytes past G: unused
        x4[0].w = st1 ? *reinterpret_cast<uint32_t const *>(srow_t1 + 4 * ch) : 0u;
      } else {
#pragma unroll
        for (int j = 0; j < 4; j++) {
          x4[j] = slot && group ? xrow[ch * 16 + j] : make_uint4(0, 0, 0, 0);
        }
      }
      if constexpr (!WORD_SCALES) {
        s2[0] = group && r0 < ROWS ? static_cast<uint32_t>(__ldg(srow0 + 4 * ch)) : 0u;
        s2[1] = group && r1 < ROWS ? static_cast<uint32_t>(__ldg(srow1 + 4 * ch)) : 0u;
      }
    };
    auto math = [&](int ch, uint4 const (&x4)[4], uint32_t const (&s2)[2]) { // chunk ch's
      v41_cp_async_wait<RING - 2>();
      __syncwarp();
      if constexpr (FP8) {
        int const sw = (quad >> 1) & 3;
        uint32_t const *row0 = reinterpret_cast<uint32_t const *>(ring_w + st * 64 + quad * 4);
        uint32_t const *row1 = reinterpret_cast<uint32_t const *>(ring_w + st * 64 + 32 + quad * 4);
        uint32_t wd0[4], wd1[4];
#pragma unroll
        for (int gq = 0; gq < 4; gq++) {
          wd0[gq] = row0[(gq ^ sw) * 4 + c];
          wd1[gq] = row1[(gq ^ sw) * 4 + c];
        }
        uint32_t se0, se1; // rows r0 / r1's scale bytes of the chunk's 4 groups
        if constexpr (WORD_SCALES) {
          se0 = ring_s[st * 32 + quad];
          se1 = ring_s[st * 32 + 8 + quad];
        } else { // lane c holds group c's: gather the quad's
          se0 = se1 = 0;
#pragma unroll
          for (int gq = 0; gq < 4; gq++) {
            se0 |= __shfl_sync(0xffffffff, s2[0], (lane & ~3) | gq) << (8 * gq);
            se1 |= __shfl_sync(0xffffffff, s2[1], (lane & ~3) | gq) << (8 * gq);
          }
        }
        __syncwarp();
        issue(); // into the stage the math before this one read
        st = st + 1 == RING ? 0 : st + 1;
#pragma unroll
        for (int gq = 0; gq < 4; gq++) {
          if (4 * ch + gq >= G) { // a K slice's tail (warp-uniform)
            break;
          }
          uint32_t a[4];
          v41_e2m1x8_e4m3(wd0[gq], a[0], a[2]);
          v41_e2m1x8_e4m3(wd1[gq], a[1], a[3]);
          float cf[4];
          v41_mma_e4m3(cf, a, x4[gq].x, x4[gq].y);
          float const w0 = v41_ue8m0_f(se0 >> (8 * gq) & 255u, 6), w1 = v41_ue8m0_f(se1 >> (8 * gq) & 255u, 6);
          float const x0 = v41_ue8m0_f(x4[0].z >> (8 * gq) & 255u), x1 = v41_ue8m0_f(x4[0].w >> (8 * gq) & 255u);
          acc[0] = fmaf(cf[0], w0 * x0, acc[0]);
          acc[1] = fmaf(cf[1], w0 * x1, acc[1]);
          acc[2] = fmaf(cf[2], w1 * x0, acc[2]);
          acc[3] = fmaf(cf[3], w1 * x1, acc[3]);
        }
        return;
      }
      uint4 const q0 = ring_w[st * 64 + lane], q1 = ring_w[st * 64 + 32 + lane];
      uint32_t e0, e1;
      if constexpr (WORD_SCALES) {
        e0 = ((ring_s[st * 32 + quad] >> (8 * c)) & 255u) + 62u;
        e1 = ((ring_s[st * 32 + 8 + quad] >> (8 * c)) & 255u) + 62u;
      } else {
        e0 = s2[0] + 62u;
        e1 = s2[1] + 62u;
      }
      __syncwarp();
      issue(); // into the stage the math before this one read
      st = st + 1 == RING ? 0 : st + 1;
      uint32_t b[16];
      uint32_t const two64 = (127u + 64u) << 7 | (127u + 64u) << 23;
      uint4 xq[4] = {x4[0], x4[1], x4[2], x4[3]};
      if constexpr (AQ) { // here, not in load_x: the loads stay a chunk ahead (a zero group stays zero)
        v41_act_quant32_x2p64(xq);
      }
#pragma unroll
      for (int j = 0; j < 4; j++) {
        uint4 const q = xq[j];
        b[4 * j + 0] = v41_b_pair<AQ>(__byte_perm(q.x, q.z, 0x5410), two64);
        b[4 * j + 1] = v41_b_pair<AQ>(__byte_perm(q.x, q.z, 0x7632), two64);
        b[4 * j + 2] = v41_b_pair<AQ>(__byte_perm(q.y, q.w, 0x5410), two64);
        b[4 * j + 3] = v41_b_pair<AQ>(__byte_perm(q.y, q.w, 0x7632), two64);
      }
      uint32_t const s0 = e0 << 7 | e0 << 23, s1 = e1 << 7 | e1 << 23;
      uint32_t const wl[4] = {q0.x, q0.y, q0.z, q0.w}, wh[4] = {q1.x, q1.y, q1.z, q1.w};
#pragma unroll
      for (int j = 0; j < 4; j++) {
        uint32_t al[4], ah[4];
        v41_e2m1x8_bf16(wl[j], al);
        v41_e2m1x8_bf16(wh[j], ah);
#pragma unroll
        for (int t = 0; t < 4; t++) {
          al[t] = v41_bf16x2_mul(al[t], s0);
          ah[t] = v41_bf16x2_mul(ah[t], s1);
        }
        uint32_t const a1[4] = {al[0], ah[0], al[1], ah[1]};
        uint32_t const a2[4] = {al[2], ah[2], al[3], ah[3]};
        v41_mma_bf16(acc, a1, b[4 * j + 0], b[4 * j + 1]);
        v41_mma_bf16(acc, a2, b[4 * j + 2], b[4 * j + 3]);
      }
    };
    load_x(0, xa, sa);
    int ch = 0;
#pragma unroll 1
    for (; ch + 2 <= CHUNKS; ch += 2) {
      load_x(ch + 1, xb, sb);
      math(ch, xa, sa);
      if (ch + 2 < CHUNKS) {
        load_x(ch + 2, xa, sa);
      }
      math(ch + 1, xb, sb);
    }
    if (ch < CHUNKS) {
      math(ch, xa, sa);
    }
#pragma unroll
    for (int j = 0; j < 4; j++) { // c fragment: rows quad (+ 8 for j >= 2), tokens 2 c + (j & 1)
      ys[(i * TILES * 16 + 16 * tile + quad + (j >= 2 ? 8 : 0)) * 8 + 2 * c + (j & 1)] = T(acc[j]);
      acc[j] = 0.0f;
    }
  }
  v41_cp_async_wait<0>();
  __syncthreads();
  for (int t = threadIdx.x; t < ROWS * num_rows; t += blockDim.x) {
    int const r = t / num_rows, b = t % num_rows;
    float total = shared_y[r * BATCH + b];
    for (int i = 0; i < routed; i++) {
      int const slot = (routed_slots[i] >> (4 * b)) & 15;
      if (slot) {
        float const y = static_cast<float>(ys[(i * TILES * 16 + r) * 8 + b]);
        total = fmaf(y, weight[b * TOPK + slot - 1], total);
      }
    }
    out[b * N + r] = T(total);
  }
}

// E3 (patch 0031): the routed experts' W2, the shared expert's W2 and the combine, one task per ROWS output columns.
//   out[b, c] = bf16(shared[b, c]) + sum over this rank's experts e routed to token b at slot j of
//               bf16(w2_e[c] . act[b, j]) * topk_weight[b, j]           (fp32 sum, one rounding)
// as shared_w2, experts_w2 and moe_mul_sum_add_sm100 compute it unfused (each rounded where they stored), so the
// rank partial feeds the allreduce directly. Weight rows outer: each expert's rows are read once per step for all
// its live tokens. The experts come from the routing table alone (no active list: 8 inputs is MPK's limit): each
// warp scans this rank's LOCAL experts 32 at a time and walks the routed ones with a ballot, ascending.
//   act      T     [BATCH, TOPK, K]       experts_act
//   w, s     uint8 [LOCAL, N, K/2], [LOCAL, N, K/32]   offset to this task's rows (FP4)
//   routing  int32 [EXPERTS, BATCH]       top-k slot + 1, 0 = not routed
//   weight   float [BATCH, TOPK]          topk_weight
//   sx       T     [BATCH, KS]            shared_act
//   sw, ss   uint8 [N, KS], [N, KS/32]    offset to this task's rows (FP8, row scales)
//   out      T     [BATCH, N]             offset to this task's columns
template <typename T,
          int BATCH,
          int ROWS,
          int K,
          int N,
          int KS,
          int EXPERTS,
          int TOPK,
          int EXPERT_LO,
          int LOCAL_EXPERTS,
          int AQ = 0,
          int FP8 = 0>
__device__ __forceinline__ void
    v41_moe_w2_combine_hopper_impl(void const *act_ptr,
                                   void const *w_ptr,
                                   void const *s_ptr,
                                   void const *routing_ptr,
                                   void const *weight_ptr,
                                   void const *sx_ptr,
                                   void const *sw_ptr,
                                   void const *ss_ptr,
                                   void *output_ptr,
                                   int num_rows = BATCH) {
  constexpr int ROW_BYTES = K / 2;
  static_assert(BATCH <= 8 && TOPK <= 15, "a token's slot is a 4-bit field");
  T const *act = static_cast<T const *>(act_ptr);
  uint8_t const *w = static_cast<uint8_t const *>(w_ptr);
  uint8_t const *s = static_cast<uint8_t const *>(s_ptr);
  int const *routing = static_cast<int const *>(routing_ptr);
  float const *weight = static_cast<float const *>(weight_ptr);
  T const *sx = static_cast<T const *>(sx_ptr);
  uint8_t const *sw = static_cast<uint8_t const *>(sw_ptr);
  uint8_t const *ss = static_cast<uint8_t const *>(ss_ptr);
  T *out = static_cast<T *>(output_ptr);
  static_assert(!AQ || K % 32 == 0, "act_quant (AQ) is on the routed W2 mma path only");
  static_assert(!FP8 || (K % 32 == 0 && !AQ), "FP8 act (actq rows, v41_fp8_row_bytes) is on the routed W2 mma path");
  if constexpr (K % 32 == 0) { // the routed W2 on tensor cores
    v41_moe_w2_combine_mma<T, BATCH, ROWS, K, N, KS, EXPERTS, TOPK, EXPERT_LO, LOCAL_EXPERTS, AQ, FP8>(
        act, w, s, routing, weight, sx, sw, ss, out, num_rows);
    return;
  }
  // Rows of a warp whose weight loads go out together: 5 (a 40-column task's
  // 5 rows a warp at 256 threads) at one row, where a row's few dependent
  // load rounds left the warp waiting (18.9 -> 13.0 us warm, sm_89); 2 past
  // it, where the task is issue-bound and more rows only add code.
  constexpr int RW = BATCH == 1 ? 5 : 2;
  int const warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  int const num_warps = blockDim.x / 32;
  // This rank's routed experts, once per warp (not per row): lane l of word i
  // holds expert 32 i + l's live tokens, 4 bits each; routed[i] the ballot.
  constexpr int WORDS = (LOCAL_EXPERTS + 31) / 32;
  uint32_t mine[WORDS], routed[WORDS];
#pragma unroll
  for (int i = 0; i < WORDS; i++) {
    mine[i] = 0;
    if (32 * i + lane < LOCAL_EXPERTS) {
      int const e = EXPERT_LO + 32 * i + lane;
#pragma unroll
      for (int b = 0; b < BATCH; b++) {
        int const slot = b < num_rows ? routing[e * BATCH + b] : 0;
        if (slot > 0) {
          mine[i] |= static_cast<uint32_t>(slot) << (4 * b);
        }
      }
    }
    routed[i] = __ballot_sync(0xffffffff, mine[i] != 0);
  }
  // RW of the warp's rows at a time (rows warp, warp + num_warps,
  // ...), their weight loads issued together: a row's dot is a few dependent
  // load rounds, so one row at a time left the warp waiting on memory. Each
  // row's sums run in the order they did one row at a time (bit-identical).
  for (int r0 = warp; r0 < ROWS; r0 += RW * num_warps) {
    float total[RW][BATCH];
    bool live[RW];
#pragma unroll
    for (int k = 0; k < RW; k++) {
      int const r = r0 + k * num_warps;
      live[k] = r < ROWS;
      float acc[BATCH];
#pragma unroll
      for (int b = 0; b < BATCH; b++) {
        acc[b] = 0.0f;
      }
      // the shared expert: x_shared as shared_w2 stored it
      if (live[k]) {
        v41_packed_row_dot<T, V41_PACKED_FP8, KS, BATCH>(
            sw + static_cast<size_t>(r) * KS, ss + r * (KS / 32), sx, KS, lane,
            acc);
      }
#pragma unroll
      for (int b = 0; b < BATCH; b++) {
        total[k][b] = static_cast<float>(T(v41_packed_warp_sum(acc[b])));
      }
    }
#pragma unroll
    for (int i = 0; i < WORDS; i++) {
      uint32_t left = routed[i];
      while (left) {
        int const l = __ffs(static_cast<int>(left)) - 1;
        left &= left - 1;
        uint32_t const slots = __shfl_sync(0xffffffff, mine[i], l);
        size_t const expert_row = static_cast<size_t>(32 * i + l) * N;
        float acc[RW][BATCH];
#pragma unroll
        for (int k = 0; k < RW; k++) {
#pragma unroll
          for (int b = 0; b < BATCH; b++) {
            acc[k][b] = 0.0f;
          }
        }
        constexpr int GROUPS = K / 32;
#pragma unroll 2
        for (int g = lane; g < GROUPS; g += 32) {
          uint4 q[RW];
          uint8_t sc[RW];
#pragma unroll
          for (int k = 0; k < RW; k++) {
            size_t const row = expert_row + r0 + k * num_warps;
            if (live[k]) {
              q[k] = __ldg(reinterpret_cast<uint4 const *>(w + row * ROW_BYTES + g * 16));
              sc[k] = s[row * (K / 32) + g];
            }
          }
#pragma unroll
          for (int k = 0; k < RW; k++) {
            if (!live[k]) {
              continue;
            }
            float v[32];
            uint32_t const words[4] = {q[k].x, q[k].y, q[k].z, q[k].w};
#pragma unroll
            for (int wi = 0; wi < 4; wi++) {
#pragma unroll
              for (int j = 0; j < 2; j++) {
                float2 a2, b2;
                v41_packed_e2m1x4(words[wi] >> (16 * j), a2, b2);
                v[8 * wi + 4 * j] = a2.x;
                v[8 * wi + 4 * j + 1] = a2.y;
                v[8 * wi + 4 * j + 2] = b2.x;
                v[8 * wi + 4 * j + 3] = b2.y;
              }
            }
            float const scale = v41_packed_ue8m0(sc[k]) * V41_PACKED_FP4_UNIT;
#pragma unroll
            for (int b = 0; b < BATCH; b++) {
              int const slot = (slots >> (4 * b)) & 15;
              if (slot) {
                acc[k][b] = fmaf(v41_packed_dot32(v, act + (b * TOPK + slot - 1) * K + g * 32), scale,
                                 acc[k][b]);
              }
            }
          }
        }
#pragma unroll
        for (int k = 0; k < RW; k++) {
#pragma unroll
          for (int b = 0; b < BATCH; b++) {
            int const slot = (slots >> (4 * b)) & 15;
            if (slot) {
              float const y = static_cast<float>(T(v41_packed_warp_sum(acc[k][b])));
              total[k][b] = fmaf(y, weight[b * TOPK + slot - 1], total[k][b]);
            }
          }
        }
      }
    }
    if (lane == 0) {
#pragma unroll
      for (int k = 0; k < RW; k++) {
        if (live[k]) {
          for (int b = 0; b < num_rows; b++) {
            out[b * N + r0 + k * num_warps] = T(total[k][b]);
          }
        }
      }
    }
  }
}

} // namespace kernel
