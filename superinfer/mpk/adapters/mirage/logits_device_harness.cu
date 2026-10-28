// Standalone launcher for v41_index_logits (logits_device_check.py): the indexer's per-page logits as wire registers
// them, grid (pages, rows), on host buffers copied to and from the device. LG_HEADS, LG_DIM come from -D; the page is
// 64 index-K tokens and the request's step `num_tokens` rows (rows past it return).
#include "v41_index_hopper.cuh"

#include "harness_launch.cuh"
#include <cuda_runtime.h>

using kernel::bfloat16;

constexpr int PAGE = 64;
constexpr int SMEM = (LG_HEADS * (LG_DIM + 4) + PAGE * LG_DIM) * 4; // the task's shared memory
__device__ long long logits_cycles;

__global__ void logits_kernel(uint8_t const *q, float const *w, uint8_t const *k, float const *k_scale, bfloat16 *out,
                              int const *qo, int pages) {
  long long const c0 = clock64();
  int const p = blockIdx.x, t = blockIdx.y;
  kernel::v41_index_logits_hopper_impl<bfloat16, LG_HEADS, LG_DIM, PAGE>(
      q + (size_t)t * LG_HEADS * LG_DIM, w + t * LG_HEADS, k + (size_t)p * PAGE * LG_DIM, k_scale + p * PAGE,
      out + (size_t)t * pages * PAGE + p * PAGE, qo, t);
  __syncthreads();
  if (threadIdx.x == 0 && p == 0 && t == 0) {
    logits_cycles = clock64() - c0;
  }
}

static void *up(void const *host, size_t bytes) {
  void *dev = nullptr;
  cudaMalloc(&dev, bytes);
  cudaMemcpy(dev, host, bytes, cudaMemcpyHostToDevice);
  return dev;
}

// q [rows, HEADS, DIM] and k [pages * 64, DIM] in the index byte layout, w [rows, HEADS] fp32, k_scale [pages * 64] fp32
// -> out [rows, pages * 64] bf16 (given; rows past num_tokens keep it). The tasks run reps times (the later ones
// warm); *cycles gets the last launch's clock64 span of task (0, 0)'s thread 0. Returns the CUDA error.
extern "C" int logits_run(int threads, int pages, int rows, int num_tokens, void const *q, void const *w,
                          void const *k, void const *k_scale, void *out, int reps, long long *cycles) {
  size_t const nq = (size_t)rows * LG_HEADS * LG_DIM, nw = (size_t)rows * LG_HEADS * 4;
  size_t const nk = (size_t)pages * PAGE * LG_DIM, ns = (size_t)pages * PAGE * 4, no = (size_t)rows * pages * PAGE * 2;
  int const qo[2] = {0, num_tokens};
  void *dq = up(q, nq), *dw = up(w, nw), *dk = up(k, nk), *ds = up(k_scale, ns), *dout = up(out, no);
  void *dqo = up(qo, sizeof qo);
  cudaFuncSetAttribute(logits_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
  for (int r = 0; r < reps; r++) {
    SI_CUDA_LAUNCH(logits_kernel<<<dim3(pages, rows), threads, SMEM>>>((uint8_t const *)dq, (float const *)dw, (uint8_t const *)dk,
                                                        (float const *)ds, (bfloat16 *)dout, (int const *)dqo, pages));
  }
  int rc = cudaDeviceSynchronize();
  cudaMemcpyFromSymbol(cycles, logits_cycles, sizeof(long long));
  cudaMemcpy(out, dout, no, cudaMemcpyDeviceToHost);
  for (void *p : {dq, dw, dk, ds, dout, dqo}) {
    cudaFree(p);
  }
  return rc;
}
