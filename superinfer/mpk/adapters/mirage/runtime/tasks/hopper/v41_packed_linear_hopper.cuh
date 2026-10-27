// SuperInfer task for the copied Mirage runtime (Apache-2.0); see NOTICE.
#pragma once
#include "../common/utils.cuh"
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

// The 32 weight values of group g of one row, unscaled (FP4: times 2^-14).
template <int FMT>
__device__ __forceinline__ void v41_packed_group(uint8_t const *row, int g,
                                                 float (&v)[32]) {
  if constexpr (FMT == V41_PACKED_FP8) {
    uint4 const *p = reinterpret_cast<uint4 const *>(row + g * 32);
    uint4 const q[2] = {__ldg(p), __ldg(p + 1)};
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
    uint4 const q = __ldg(reinterpret_cast<uint4 const *>(row + g * 16));
    uint32_t const words[4] = {q.x, q.y, q.z, q.w};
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

template <typename T,
          int BATCH,
          int ROWS,
          int K,
          int FMT,
          int X_STRIDE,
          int OUT_STRIDE,
          int RES_STRIDE,
          int ACT = 0>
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
  auto store = [&](int b, int r, float sum, float up) {
    if (lane == 0) {
      T y;
      if constexpr (ACT) {
        y = v41_packed_swiglu<T>(sum, up, limit);
      } else {
        y = T(sum);
        if (residual != nullptr) {
          y = y + residual[b * RES_STRIDE + r];
        }
      }
      out[b * OUT_STRIDE + r] = y;
    }
  };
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
          int ACT = 0>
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
        if (slot) {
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
          int LOCAL_EXPERTS>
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
