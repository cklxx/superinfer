// SuperInfer task for the copied Mirage runtime (Apache-2.0); see NOTICE.
#pragma once
#include "../common/worker_config.h" // inf: argmax_partial's floor (format 3)
#include <cuda_bf16.h>
#include <stdint.h>

// ================= DeepSeek-V4.1 BF16 linear, few rows a task (the router gate) ========
//
// out[b, r] = bf16(sum over k of w[r, k] * x[b, k]), fp32 sums, for the task's ROWS weight rows and the step's live
// token rows b < num_rows. v41_linear_packed_sm90 format 2 (patch 0043) emits it for a BF16 weight: the router gate
// (gate.weight [384, 5120]), which linear_swapAB ran as 48 tasks of 8 rows at 14.8 us each on the H200 (80 KB at
// 5.4 GB/s: a TMA pipeline with few rows waits on its stages). Here K is split over the warps and each pass a lane
// issues one 16-byte load of each of the ROWS rows before its math, so the task's loads are all in flight at once
// (and the 0041 prefetch has them in L2): 8 rows (80 KB) took 2.8 us cold on an sm_89 (a 96 MB flush before each
// launch), 4 rows 2.3 us. Three loads a row a pass ran 7% faster cold but held the worker 7 registers more.
// The sums: a lane's products in k order, the warp's lanes by a butterfly, then the warps in warp order in shared
// memory: deterministic, though not linear_swapAB's order (the logits can differ in their last fp32 bits).
//   x    T     [num_rows, K], row stride X_STRIDE
//   w    T     [ROWS, K]      this task's rows
//   out  T     [num_rows, ROWS], row stride OUT_STRIDE (this task's columns)
// smem: num_warps * ROWS * BATCH floats.
namespace kernel {

template <typename T, int BATCH, int ROWS, int K, int X_STRIDE, int OUT_STRIDE>
__device__ __forceinline__ void v41_linear_bf16_hopper_impl(void const *x_ptr, void const *w_ptr, void *output_ptr,
                                                            int num_rows = BATCH) {
  static_assert(sizeof(T) == 2 && K % 8 == 0 && X_STRIDE % 8 == 0, "16-byte loads of bf16 rows");
  constexpr int V = K / 8; // a row's 16-byte vectors
  constexpr int U = 1;     // a lane's vectors a row a pass
  T const *x = static_cast<T const *>(x_ptr);
  T const *w = static_cast<T const *>(w_ptr);
  T *out = static_cast<T *>(output_ptr);
  extern __shared__ char smem[];
  float *part = reinterpret_cast<float *>(smem); // [warps][ROWS][BATCH]
  int const warp = threadIdx.x / 32, lane = threadIdx.x % 32, num_warps = blockDim.x / 32;
  int const v0 = warp * V / num_warps, v1 = (warp + 1) * V / num_warps;
  float acc[ROWS][BATCH];
#pragma unroll
  for (int r = 0; r < ROWS; r++) {
#pragma unroll
    for (int b = 0; b < BATCH; b++) {
      acc[r][b] = 0.0f;
    }
  }
  for (int p = v0; p < v1; p += 32 * U) {
    uint4 q[ROWS][U];
#pragma unroll
    for (int r = 0; r < ROWS; r++) {
#pragma unroll
      for (int i = 0; i < U; i++) {
        int const v = p + lane + 32 * i;
        q[r][i] = v < v1 ? __ldg(reinterpret_cast<uint4 const *>(w + static_cast<size_t>(r) * K) + v)
                         : make_uint4(0, 0, 0, 0);
      }
    }
#pragma unroll
    for (int i = 0; i < U; i++) {
      int const v = p + lane + 32 * i;
      if (v >= v1) {
        break;
      }
#pragma unroll
      for (int b = 0; b < BATCH; b++) {
        if (b < num_rows) {
          uint4 const xv = reinterpret_cast<uint4 const *>(x + b * X_STRIDE)[v];
          __nv_bfloat162 const *xh = reinterpret_cast<__nv_bfloat162 const *>(&xv);
#pragma unroll
          for (int r = 0; r < ROWS; r++) {
            __nv_bfloat162 const *wh = reinterpret_cast<__nv_bfloat162 const *>(&q[r][i]);
#pragma unroll
            for (int j = 0; j < 4; j++) {
              float2 const a = __bfloat1622float2(wh[j]), c = __bfloat1622float2(xh[j]);
              acc[r][b] = fmaf(a.x, c.x, acc[r][b]);
              acc[r][b] = fmaf(a.y, c.y, acc[r][b]);
            }
          }
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < ROWS; r++) {
#pragma unroll
    for (int b = 0; b < BATCH; b++) {
      float v = acc[r][b];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, o);
      }
      if (lane == 0) {
        part[(warp * ROWS + r) * BATCH + b] = v;
      }
    }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < num_rows * ROWS; i += blockDim.x) {
    int const b = i / ROWS, r = i % ROWS;
    float sum = 0.0f;
    for (int u = 0; u < num_warps; u++) {
      sum += part[(u * ROWS + r) * BATCH + b];
    }
    out[b * OUT_STRIDE + r] = T(sum);
  }
  __syncthreads(); // part is the next task's shared memory
}

// ================= the DSpark Markov head with its argmax (patch 0050) ========
//
// v41_linear_packed_sm90 format 3: a DSpark Markov step's head, logits = bf16(e . w) + residual (the draft logits'
// slice), as linear_swapAB_with_residual rounds them (bfloat16(sum) + residual), and straight from them the task's
// argmax as argmax_partial_sm100 takes it (strict >, lowest row on a tie, values at or below T(-inf) never win,
// index -1) and argmax_pack writes it (v41_argmax_slots_hopper.cuh: 8 bf16 lanes, the value's fp32 bits then the
// task-local row, a byte each). The logits are not stored: their one reader was the argmax. So the step's head,
// argmax_partial and argmax_pack tasks are one, and the slots go straight to the argmax exchange (0048 B's tail).
// A rank's 32320 rows of markov_head.head [129280, 256] stay on the head's grid: 101 tasks of 320 rows (164 KB).
// Warp w takes rows w, w + warps, ... in order, FLIGHT of them in flight: one 16-byte load a lane a row at K 256
// (a row is 512 B, a warp's load), each lane's products in k order, then a butterfly, which leaves every lane the
// same sum (each step adds a pair in both lanes). The sums are deterministic, not linear_swapAB's order, so a logit
// can differ in its last bits and a near-tie draft can flip; the argmax over the task's own logits is exact.
//   x         T  [num_rows, K], row stride X_STRIDE (the step's markov embed row)
//   w         T  [ROWS, K]      this task's rows
//   residual  T  [num_rows, ROWS], row stride RES_STRIDE (this task's columns of the draft logits)
//   slots     T  [num_rows, 8], row stride SLOT_STRIDE (this task's candidate)
// smem: 2 * BATCH * warps words.
template <typename T, int BATCH, int ROWS, int K, int X_STRIDE, int RES_STRIDE, int SLOT_STRIDE>
__device__ __forceinline__ void v41_linear_bf16_argmax_hopper_impl(void const *x_ptr, void const *w_ptr,
                                                                   void const *residual_ptr, void *slots_ptr,
                                                                   int num_rows = BATCH) {
  static_assert(sizeof(T) == 2 && K % 256 == 0 && X_STRIDE % 8 == 0, "16-byte loads of bf16 rows, 32 a pass");
  static_assert(BATCH <= 8, "a lane holds every row's x");
  constexpr int U = K / 256;  // a lane's 16-byte vectors a row
  constexpr int LOG = 3, FLIGHT = 1 << LOG; // rows a warp has in flight
  constexpr int LANES = 8;    // V41_ARGMAX_SLOT_LANES
  T const *x = static_cast<T const *>(x_ptr);
  uint4 const *w = static_cast<uint4 const *>(w_ptr);
  T const *residual = static_cast<T const *>(residual_ptr);
  T *slots = static_cast<T *>(slots_ptr);
  extern __shared__ char smem[];
  int const warp = threadIdx.x / 32, lane = threadIdx.x % 32, num_warps = blockDim.x / 32;
  float *warp_val = reinterpret_cast<float *>(smem); // [BATCH][warps]
  int *warp_at = reinterpret_cast<int *>(warp_val + BATCH * num_warps);
  float const floor_val = float(T(-inf));
  uint4 xv[BATCH][U];
  float best[BATCH];
  int at[BATCH];
#pragma unroll
  for (int b = 0; b < BATCH; b++) {
    best[b] = floor_val, at[b] = -1;
#pragma unroll
    for (int u = 0; u < U; u++) {
      xv[b][u] = b < num_rows ? reinterpret_cast<uint4 const *>(x + b * X_STRIDE)[lane + 32 * u] : make_uint4(0, 0, 0, 0);
    }
  }
  // after the reduce-scatter below, this lane holds row `mine` of the pass's FLIGHT (its top LOG lane bits)
  int const mine = lane >> (5 - LOG);
  for (int r0 = warp; r0 < ROWS; r0 += FLIGHT * num_warps) {
    uint4 q[FLIGHT][U];
#pragma unroll
    for (int i = 0; i < FLIGHT; i++) {
      int const row = r0 + i * num_warps;
#pragma unroll
      for (int u = 0; u < U; u++) {
        q[i][u] = row < ROWS ? __ldg(w + static_cast<size_t>(row) * (K / 8) + lane + 32 * u) : make_uint4(0, 0, 0, 0);
      }
    }
    int const row = r0 + mine * num_warps;
    T res[BATCH];
#pragma unroll
    for (int b = 0; b < BATCH; b++) {
      res[b] = row < ROWS && b < num_rows ? residual[b * RES_STRIDE + row] : T(0.0f);
    }
#pragma unroll
    for (int b = 0; b < BATCH; b++) {
      if (b >= num_rows) {
        break;
      }
      float s[FLIGHT];
#pragma unroll
      for (int i = 0; i < FLIGHT; i++) {
        s[i] = 0.0f;
#pragma unroll
        for (int u = 0; u < U; u++) {
          __nv_bfloat162 const *wh = reinterpret_cast<__nv_bfloat162 const *>(&q[i][u]);
          __nv_bfloat162 const *xh = reinterpret_cast<__nv_bfloat162 const *>(&xv[b][u]);
#pragma unroll
          for (int j = 0; j < 4; j++) {
            float2 const a = __bfloat1622float2(wh[j]), c = __bfloat1622float2(xh[j]);
            s[i] = fmaf(a.x, c.x, s[i]);
            s[i] = fmaf(a.y, c.y, s[i]);
          }
        }
      }
      // reduce-scatter: at offset 16, 8, 4 a lane keeps half its rows and adds its partner's copies of them
#pragma unroll
      for (int n = FLIGHT / 2, o = 16; n > 0; n /= 2, o /= 2) {
        bool const hi = lane & o;
#pragma unroll
        for (int i = 0; i < n; i++) {
          float const give = hi ? s[i] : s[i + n];
          s[i] = (hi ? s[i + n] : s[i]) + __shfl_xor_sync(0xffffffff, give, o);
        }
      }
#pragma unroll
      for (int o = 16 >> LOG; o > 0; o /= 2) { // a row's lanes: one sum (each adds a pair both ways)
        s[0] += __shfl_xor_sync(0xffffffff, s[0], o);
      }
      float const logit = float(T(s[0]) + res[b]); // linear_swapAB's residual epilogue
      if (row < ROWS && logit > best[b]) { // a lane's rows ascend
        best[b] = logit, at[b] = row;
      }
    }
  }
#pragma unroll
  for (int b = 0; b < BATCH; b++) { // the warp's lanes: lowest row on a tie
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      float const ov = __shfl_xor_sync(0xffffffff, best[b], o);
      int const oa = __shfl_xor_sync(0xffffffff, at[b], o);
      if (ov > best[b] || (ov == best[b] && oa < at[b])) {
        best[b] = ov, at[b] = oa;
      }
    }
  }
  if (lane == 0) {
#pragma unroll
    for (int b = 0; b < BATCH; b++) {
      warp_val[b * num_warps + warp] = best[b];
      warp_at[b * num_warps + warp] = at[b];
    }
  }
  __syncthreads();
  if (threadIdx.x < num_rows) {
    int const b = threadIdx.x;
    float v = floor_val;
    int a = -1;
    for (int u = 0; u < num_warps; u++) { // the warps' rows interleave: lowest row on a tie
      float const ov = warp_val[b * num_warps + u];
      int const oa = warp_at[b * num_warps + u];
      if (ov > v || (ov == v && oa < a)) {
        v = ov, a = oa;
      }
    }
    uint32_t const bits = __float_as_uint(float(T(v))), id = static_cast<uint32_t>(a);
#pragma unroll
    for (int l = 0; l < LANES; l++) {
      uint32_t const word = l < 4 ? bits : id;
      slots[b * SLOT_STRIDE + l] = T(static_cast<float>((word >> (8 * (l % 4))) & 0xFF));
    }
  }
  __syncthreads(); // warp_val is the next task's shared memory
}

} // namespace kernel
