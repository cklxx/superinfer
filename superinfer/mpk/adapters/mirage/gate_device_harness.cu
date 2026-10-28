// Standalone launcher for v41_linear_bf16 (gate_device_check.py): the router gate as wire registers it (patch 0043),
// one block per task over GATE_N / ROWS tasks, on host buffers copied to and from the device. GATE_N, GATE_K come
// from -D. The launch gives a task warps * ROWS * BATCH floats of dynamic shared memory.
#include "v41_linear_bf16_hopper.cuh"

#include "harness_launch.cuh"
#include <cuda_runtime.h>

using bf16 = __nv_bfloat16;

template <int B, int ROWS>
__global__ void gate_kernel(bf16 const *x, bf16 const *w, bf16 *out, int num_rows) {
  kernel::v41_linear_bf16_hopper_impl<bf16, B, ROWS, GATE_K, GATE_K, GATE_N>(
      x, w + (size_t)blockIdx.x * ROWS * GATE_K, out + blockIdx.x * ROWS, num_rows);
}

static void *up(void const *host, size_t bytes) {
  void *dev = nullptr;
  cudaMalloc(&dev, bytes);
  cudaMemcpy(dev, host, bytes, cudaMemcpyHostToDevice);
  return dev;
}

template <int B, int ROWS>
static int gate(void const *x, void const *w, void *out, int num_rows, int threads) {
  void *dx = up(x, (size_t)B * GATE_K * 2), *dw = up(w, (size_t)GATE_N * GATE_K * 2);
  void *dout = up(out, (size_t)B * GATE_N * 2);
  SI_CUDA_LAUNCH(gate_kernel<B, ROWS><<<GATE_N / ROWS, threads, threads / 32 * ROWS * B * 4>>>(
      (bf16 const *)dx, (bf16 const *)dw, (bf16 *)dout, num_rows));
  int rc = cudaDeviceSynchronize();
  cudaMemcpy(out, dout, (size_t)B * GATE_N * 2, cudaMemcpyDeviceToHost);
  for (void *p : {dx, dw, dout}) {
    cudaFree(p);
  }
  return rc;
}

// x [batch, K] bf16, w [N, K] bf16 -> out [batch, N] bf16 (rows >= num_rows untouched). Returns the CUDA error, -1
// for a shape the harness has no instance of.
extern "C" int gate_run(int batch, int rows, void const *x, void const *w, void *out, int num_rows, int threads) {
  switch (batch * 100 + rows) {
    case 104: return gate<1, 4>(x, w, out, num_rows, threads);
    case 108: return gate<1, 8>(x, w, out, num_rows, threads);
    case 404: return gate<4, 4>(x, w, out, num_rows, threads);
    case 504: return gate<5, 4>(x, w, out, num_rows, threads);
    case 804: return gate<8, 4>(x, w, out, num_rows, threads);
    case 808: return gate<8, 8>(x, w, out, num_rows, threads);
  }
  return -1;
}
