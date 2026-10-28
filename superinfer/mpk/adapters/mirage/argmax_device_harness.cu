// Standalone launcher for argmax_partial_sm100 (argmax_device_check.py): the lm_head argmax's partial task as wire
// registers it on SM90, one task over the step's rows, on host buffers copied to and from the device. AM_BATCH,
// AM_CHUNK, AM_TASKS, AM_VOCAB come from -D (the template's BATCH_SIZE, CHUNK_SIZE, NUM_PARTIAL_TASKS, VOCAB_SIZE).
#include "tasks/ampere/argmax.cuh"
#include "tasks/blackwell/argmax_sm100.cuh"

#include "harness_launch.cuh"
#include <cuda_runtime.h>

using kernel::bfloat16;

__device__ long long argmax_cycles;

__global__ void argmax_kernel(bfloat16 const *logits, bfloat16 *value, long long *index, int rows, int task) {
  long long const c0 = clock64();
  kernel::argmax_partial_sm100_kernel<bfloat16, AM_BATCH, AM_CHUNK, AM_TASKS, AM_VOCAB>(
      logits + task * AM_CHUNK, value + task, index + task, rows, task * AM_CHUNK);
  __syncthreads();
  if (threadIdx.x == 0) {
    argmax_cycles = clock64() - c0;
  }
}

static void *up(void const *host, size_t bytes) {
  void *dev = nullptr;
  cudaMalloc(&dev, bytes);
  cudaMemcpy(dev, host, bytes, cudaMemcpyHostToDevice);
  return dev;
}

// logits [rows, CHUNK * TASKS] bf16 -> value [rows, TASKS] bf16, index [rows, TASKS] int64 (the AM_ prefixes
// dropped): task `task`'s chunk, as task_offset `task` (columns past VOCAB are padding). The task runs reps times (the
// later ones warm); *cycles gets the last launch's clock64 span of thread 0. Returns the CUDA error.
extern "C" int argmax_run(int threads, int rows, int task, void const *logits, void *value, void *index, int reps,
                          long long *cycles) {
  size_t const nl = (size_t)rows * AM_CHUNK * AM_TASKS, no = (size_t)rows * AM_TASKS;
  void *dl = up(logits, nl * 2), *dv = up(value, no * 2), *di = up(index, no * 8);
  for (int r = 0; r < reps; r++) {
    SI_CUDA_LAUNCH(argmax_kernel<<<1, threads, 128 + 8 * 32 * 8>>>((bfloat16 const *)dl, (bfloat16 *)dv, (long long *)di, rows, task));
  }
  int rc = cudaDeviceSynchronize();
  cudaMemcpyFromSymbol(cycles, argmax_cycles, sizeof(long long));
  cudaMemcpy(value, dv, no * 2, cudaMemcpyDeviceToHost);
  cudaMemcpy(index, di, no * 8, cudaMemcpyDeviceToHost);
  for (void *p : {dl, dv, di}) {
    cudaFree(p);
  }
  return rc;
}

// argmax_reduce (tasks/ampere/argmax.cuh, the SM90 path too) over AM_WORLD candidates a row, each covering AM_CHUNK
// rows: value [rows, WORLD] bf16, index [rows, WORLD] int64 -> token [rows] int64. Returns the CUDA error.
__global__ void reduce_kernel(bfloat16 const *value, long long const *index, long long *token, int rows) {
  kernel::argmax_reduce_kernel<bfloat16, AM_BATCH, AM_CHUNK, AM_WORLD>(value, index, token, rows);
}

extern "C" int argmax_reduce_run(int threads, int rows, void const *value, void const *index, void *token) {
  size_t const n = (size_t)rows * AM_WORLD;
  void *dv = up(value, n * 2), *di = up(index, n * 8), *dt = up(token, (size_t)rows * 8);
  SI_CUDA_LAUNCH(reduce_kernel<<<1, threads, 128 + 32 * 8 + 32 * 2>>>((bfloat16 const *)dv, (long long const *)di, (long long *)dt,
                                                       rows));
  int rc = cudaDeviceSynchronize();
  cudaMemcpy(token, dt, (size_t)rows * 8, cudaMemcpyDeviceToHost);
  for (void *p : {dv, di, dt}) {
    cudaFree(p);
  }
  return rc;
}
