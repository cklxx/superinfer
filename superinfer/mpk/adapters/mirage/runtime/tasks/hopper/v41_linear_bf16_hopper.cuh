// SuperInfer task for the copied Mirage runtime (Apache-2.0); see NOTICE.
#pragma once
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

} // namespace kernel
