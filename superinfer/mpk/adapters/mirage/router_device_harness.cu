// Standalone launcher for v41_router_topk (router_device_check.py): the MoE router as wire registers it, one task
// (grid 1) over the plan's rows, on host buffers copied to and from the device. ROUTER_EXPERTS, ROUTER_TOPK,
// ROUTER_STRIDE come from -D. The launch gives the task wire's dynamic shared memory, EXPERTS * 8 + 64 bytes.
#include "v41_router_topk_hopper.cuh"

#include "harness_launch.cuh"
#include <cuda_runtime.h>

using kernel::bfloat16;

__device__ long long router_cycles;

__global__ void router_kernel(bfloat16 const *logits, float const *bias, float *weights, int *indices, int *active,
                              int rows, float scale) {
  long long const c0 = clock64();
  kernel::v41_router_topk_hopper_impl<bfloat16, ROUTER_EXPERTS, ROUTER_TOPK, ROUTER_STRIDE>(logits, bias, weights,
                                                                                             indices, active, rows,
                                                                                             scale);
  __syncthreads();
  if (threadIdx.x == 0) {
    router_cycles = clock64() - c0;
  }
}

static void *up(void const *host, size_t bytes) {
  void *dev = nullptr;
  cudaMalloc(&dev, bytes);
  cudaMemcpy(dev, host, bytes, cudaMemcpyHostToDevice);
  return dev;
}

// logits [rows, STRIDE] bf16, bias [EXPERTS] fp32 -> weights [rows, TOPK] fp32, indices [EXPERTS, rows] int32,
// active [EXPERTS + 1] int32 (the ROUTER_ prefixes dropped). The task runs reps times (the later ones warm); *cycles
// gets the last launch's clock64 span of thread 0. Returns the CUDA error.
extern "C" int router_run(int threads, void const *logits, void const *bias, void *weights, void *indices,
                          void *active, int rows, float scale, int reps, long long *cycles) {
  void *dl = up(logits, (size_t)rows * ROUTER_STRIDE * 2), *db = up(bias, (size_t)ROUTER_EXPERTS * 4);
  void *dw = up(weights, (size_t)rows * ROUTER_TOPK * 4), *di = up(indices, (size_t)ROUTER_EXPERTS * rows * 4);
  void *da = up(active, (size_t)(ROUTER_EXPERTS + 1) * 4);
  for (int r = 0; r < reps; r++) {
    SI_CUDA_LAUNCH(router_kernel<<<1, threads, ROUTER_EXPERTS * 8 + 64>>>((bfloat16 const *)dl, (float const *)db, (float *)dw,
                                                           (int *)di, (int *)da, rows, scale));
  }
  int rc = cudaDeviceSynchronize();
  cudaMemcpyFromSymbol(cycles, router_cycles, sizeof(long long));
  cudaMemcpy(weights, dw, (size_t)rows * ROUTER_TOPK * 4, cudaMemcpyDeviceToHost);
  cudaMemcpy(indices, di, (size_t)ROUTER_EXPERTS * rows * 4, cudaMemcpyDeviceToHost);
  cudaMemcpy(active, da, (size_t)(ROUTER_EXPERTS + 1) * 4, cudaMemcpyDeviceToHost);
  for (void *p : {dl, db, dw, di, da}) {
    cudaFree(p);
  }
  return rc;
}
