// Standalone launcher for v41_linear_packed_norm (prenorm_device_check.py): q_b_proj with q_a_norm as its prologue,
// one block per task on wire.py's grid (the packed linear's column tasks), and the pair it replaces -- rms_norm_hopper
// one row a task, then v41_linear_packed over the normalised rows -- on the same inputs, at BATCH = 1, 4 and 8. x has
// q_a's row stride (a view of q_a_kv). PK, PN, PX_STRIDE come from -D. Host buffers are copied to and from the device.
#include "v41_linear_packed_norm_hopper.cuh"

#include "harness_launch.cuh"
#include <cuda_runtime.h>

using kernel::bfloat16;

#ifndef PROWS
#define PROWS 64
#endif
#ifndef PWIDE_TASKS
#define PWIDE_TASKS 0
#endif
constexpr int K = PK, N = PN, X_STRIDE = PX_STRIDE, ROWS = PROWS, THREADS = 256;
constexpr int WIDE_TASKS = PWIDE_TASKS;
static_assert(WIDE_TASKS * 80 <= N && (N - WIDE_TASKS * 80) % ROWS == 0, "whole split tiles");

template <int B, int TILE = ROWS>
constexpr size_t fused_smem() {
  return (3 * sizeof(bfloat16) * K + sizeof(float) * (THREADS / 32) + 15) / 16 * 16 +
         (B * K * sizeof(bfloat16) + 15) / 16 * 16 + kernel::v41_linear_fp8_mma_smem<B, TILE>(THREADS / 32);
}

template <int B, int TILE = ROWS>
__global__ void fused_kernel(bfloat16 const *x, bfloat16 const *gamma, uint8_t const *w, uint8_t const *s,
                             bfloat16 *out, float eps, int num_rows, int offset = 0) {
  size_t const row = offset + blockIdx.x * TILE;
  kernel::v41_linear_packed_norm_hopper_impl<bfloat16, B, TILE, K, kernel::V41_PACKED_FP8, X_STRIDE, N, THREADS>(
      x, gamma, w + row * K, s + row * (K / 32), out + row, eps, num_rows);
}

// the pair: q_a_norm one row a task (the rmsnorm task at BATCH 1), then q_b_proj on its output
__global__ void norm_kernel(bfloat16 const *x, bfloat16 const *gamma, bfloat16 *normed, float eps) {
  size_t const b = blockIdx.x;
  kernel::rms_norm_hopper_impl<bfloat16, 1, K, THREADS>(x + b * X_STRIDE, gamma, normed + b * K, eps);
}

template <int B>
__global__ void linear_kernel(bfloat16 const *normed, uint8_t const *w, uint8_t const *s, bfloat16 *out,
                              int num_rows) {
  size_t const bx = blockIdx.x;
  kernel::v41_linear_packed_hopper_impl<bfloat16, B, ROWS, K, kernel::V41_PACKED_FP8, K, N, 0>(
      normed, w + bx * ROWS * K, s + bx * ROWS * (K / 32), nullptr, out + bx * ROWS, num_rows);
}

static void *up(void const *host, size_t bytes) {
  void *dev = nullptr;
  cudaMalloc(&dev, bytes);
  cudaMemcpy(dev, host, bytes, cudaMemcpyHostToDevice);
  return dev;
}

// fused != 0: the fused task into out; else the pair into out. x [B, X_STRIDE], gamma [K], w [N, K], s [N, K / 32],
// out [B, N] (its dead rows' contents are kept: the check reads them back).
template <int B>
static int run(int fused, void const *x, void const *gamma, void const *w, void const *s, void *out, float eps,
               int num_rows) {
  int rc = cudaFuncSetAttribute(fused_kernel<B>, cudaFuncAttributeMaxDynamicSharedMemorySize, fused_smem<B>());
  if (rc != cudaSuccess) return rc;
  if constexpr (WIDE_TASKS > 0) {
    rc = cudaFuncSetAttribute(fused_kernel<B, 80>, cudaFuncAttributeMaxDynamicSharedMemorySize, fused_smem<B, 80>());
    if (rc != cudaSuccess) return rc;
  }
  void *dx = up(x, (size_t)B * X_STRIDE * 2), *dg = up(gamma, (size_t)K * 2), *dw = up(w, (size_t)N * K);
  void *ds = up(s, (size_t)N * (K / 32)), *dout = up(out, (size_t)B * N * 2), *dn = nullptr;
  auto launch = [&]() -> int {
    if (fused == 2) {
      if constexpr (WIDE_TASKS > 0) {
        SI_CUDA_LAUNCH(fused_kernel<B, 80><<<WIDE_TASKS, THREADS, fused_smem<B, 80>()>>>(
            (bfloat16 const *)dx, (bfloat16 const *)dg, (uint8_t const *)dw, (uint8_t const *)ds,
            (bfloat16 *)dout, eps, num_rows));
        int launch_rc = cudaGetLastError();
        if (launch_rc != cudaSuccess) return launch_rc;
        SI_CUDA_LAUNCH(fused_kernel<B><<<(N - WIDE_TASKS * 80) / ROWS, THREADS, fused_smem<B>()>>>(
            (bfloat16 const *)dx, (bfloat16 const *)dg, (uint8_t const *)dw, (uint8_t const *)ds,
            (bfloat16 *)dout, eps, num_rows, WIDE_TASKS * 80));
      } else {
        return -2;
      }
    } else if (fused) {
      SI_CUDA_LAUNCH(fused_kernel<B><<<N / ROWS, THREADS, fused_smem<B>()>>>((bfloat16 const *)dx, (bfloat16 const *)dg,
                                                              (uint8_t const *)dw, (uint8_t const *)ds,
                                                              (bfloat16 *)dout, eps, num_rows));
    } else {
      cudaMalloc(&dn, (size_t)B * K * 2);
      SI_CUDA_LAUNCH(norm_kernel<<<num_rows, THREADS, 3 * K * 2 + 4 * (THREADS / 32)>>>((bfloat16 const *)dx, (bfloat16 const *)dg,
                                                                         (bfloat16 *)dn, eps));
      int launch_rc = cudaGetLastError();
      if (launch_rc != cudaSuccess) return launch_rc;
      SI_CUDA_LAUNCH(linear_kernel<B><<<N / ROWS, THREADS, kernel::v41_linear_fp8_mma_smem<B, ROWS>(THREADS / 32)>>>((bfloat16 const *)dn, (uint8_t const *)dw, (uint8_t const *)ds,
                                              (bfloat16 *)dout, num_rows));
    }
    return cudaGetLastError();
  };
  rc = launch();
  if (rc == cudaSuccess) rc = cudaDeviceSynchronize();
  if (rc == cudaSuccess) rc = cudaMemcpy(out, dout, (size_t)B * N * 2, cudaMemcpyDeviceToHost);
  for (void *p : {dx, dg, dw, ds, dout, dn}) {
    cudaFree(p);
  }
  return rc;
}

extern "C" int prenorm_run(int batch, int fused, void const *x, void const *gamma, void const *w, void const *s,
                           void *out, float eps, int num_rows) {
  switch (batch) {
    case 1: return run<1>(fused, x, gamma, w, s, out, eps, num_rows);
    case 4: return run<4>(fused, x, gamma, w, s, out, eps, num_rows);
    case 8: return run<8>(fused, x, gamma, w, s, out, eps, num_rows);
    case 5: return run<5>(fused, x, gamma, w, s, out, eps, num_rows);
    case 6: return run<6>(fused, x, gamma, w, s, out, eps, num_rows);
  }
  return -1;
}
