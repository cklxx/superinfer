// Standalone launcher for v41_index_topk (topk_device_check.py): the indexer's top-k as wire registers it, one task per
// token row (grid.y), on host buffers copied to and from the device. TK_N (candidates, the plan's MAX_VALID too),
// TK_K (index_topk) and TK_RATIO come from -D; the paged metadata is one request of `num_tokens` rows ending at
// position kv_len - 1 (page size 64).
#include "v41_index_hopper.cuh"

#include "harness_launch.cuh"
#include <cuda_runtime.h>

using kernel::bfloat16;

constexpr int PAGE = 64;
__device__ long long topk_cycles;

__global__ void topk_kernel(bfloat16 const *logits, int *out, int const *qo, int const *kv, int const *last) {
  long long const c0 = clock64();
  int const t = blockIdx.y;
  kernel::v41_index_topk_hopper_impl<bfloat16, TK_N, TK_K, TK_N, TK_RATIO, PAGE>(
      logits + (size_t)t * TK_N, out + (size_t)t * TK_K, qo, kv, last, t);
  __syncthreads();
  if (threadIdx.x == 0 && t == 0) {
    topk_cycles = clock64() - c0;
  }
}

static void *up(void const *host, size_t bytes) {
  void *dev = nullptr;
  cudaMalloc(&dev, bytes);
  cudaMemcpy(dev, host, bytes, cudaMemcpyHostToDevice);
  return dev;
}

// logits [rows, N] bf16 -> out [rows, K] int32 (given; rows the task skips keep it). The task runs reps times (the
// later ones warm); *cycles gets the last launch's clock64 span of row 0's thread 0. Returns the CUDA error.
extern "C" int topk_run(int threads, int rows, int num_tokens, int kv_len, void const *logits, void *out, int reps,
                        long long *cycles) {
  size_t const nl = (size_t)rows * TK_N * 2, no = (size_t)rows * TK_K * 4;
  int const qo[2] = {0, num_tokens}, kv[2] = {0, (kv_len + PAGE - 1) / PAGE}, last[1] = {kv_len - (kv[1] - 1) * PAGE};
  void *dl = up(logits, nl), *dout = up(out, no);
  void *dqo = up(qo, sizeof qo), *dkv = up(kv, sizeof kv), *dlast = up(last, sizeof last);
  int const smem = (256 + ((TK_N + 31) / 32 + 3) / 4 * 4 + 4 + (TK_K + 63) / 64 * 64) * 4 + TK_N * 2;  // the header's
  for (int r = 0; r < reps; r++) {
    SI_CUDA_LAUNCH(topk_kernel<<<dim3(1, rows), threads, smem>>>((bfloat16 const *)dl, (int *)dout, (int const *)dqo,
                                                  (int const *)dkv, (int const *)dlast));
  }
  int rc = cudaDeviceSynchronize();
  cudaMemcpyFromSymbol(cycles, topk_cycles, sizeof(long long));
  cudaMemcpy(out, dout, no, cudaMemcpyDeviceToHost);
  for (void *p : {dl, dout, dqo, dkv, dlast}) {
    cudaFree(p);
  }
  return rc;
}
