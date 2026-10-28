// Standalone launcher for v41_index_k_store (kstore_device_check.py): the index-K store as wire registers it, one
// task (grid 1) over the step's tokens, on host buffers copied to and from the device: index head 128, RoPE on the last
// 64 lanes (interleaved, fp32 tables), KS_RATIO from -D, KS_SLOTS compressed slots; the paged metadata is one request
// of `live` tokens ending at position kv_len - 1 (page size 64).
#include "v41_index_k_store_hopper.cuh"

#include "harness_launch.cuh"
#include <cuda_runtime.h>

using kernel::bfloat16;

constexpr int PAGE = 64, DIM = 128, ROPE = 64;
__device__ long long kstore_cycles;

__global__ void kstore_kernel(bfloat16 const *k_in, bfloat16 const *weight, float const *cos, float const *sin,
                              uint8_t *k_out, float *k_scale, int const *qo, int const *kv, int const *last,
                              float eps) {
  long long const c0 = clock64();
  kernel::v41_index_k_store_hopper_impl<bfloat16, float, DIM, ROPE, KS_RATIO, KS_SLOTS, PAGE, true>(
      k_in, weight, cos, sin, k_out, k_scale, qo, kv, last, eps);
  __syncthreads();
  if (threadIdx.x == 0) {
    kstore_cycles = clock64() - c0;
  }
}

static void *up(void const *host, size_t bytes) {
  void *dev = nullptr;
  cudaMalloc(&dev, bytes);
  cudaMemcpy(dev, host, bytes, cudaMemcpyHostToDevice);
  return dev;
}

// k_in [live, 128] bf16, weight [128] bf16, cos/sin [positions, 32] fp32 -> k_out [SLOTS, 128] uint8, k_scale [SLOTS]
// fp32 (both given: slots no token completes keep them). The task runs reps times; *cycles gets the last launch's
// clock64 span of thread 0. Returns the CUDA error.
extern "C" int kstore_run(int threads, int live, int kv_len, int positions, void const *k_in, void const *weight,
                          void const *cos, void const *sin, void *k_out, void *k_scale, float eps, int reps,
                          long long *cycles) {
  size_t const nk = (size_t)live * DIM * 2, nt = (size_t)positions * (ROPE / 2) * 4;
  size_t const no = (size_t)KS_SLOTS * DIM, ns = (size_t)KS_SLOTS * 4;
  int const qo[2] = {0, live}, kv[2] = {0, (kv_len + PAGE - 1) / PAGE}, last[1] = {kv_len - (kv[1] - 1) * PAGE};
  void *dk = up(k_in, nk), *dw = up(weight, DIM * 2), *dc = up(cos, nt), *ds = up(sin, nt);
  void *dout = up(k_out, no), *dsc = up(k_scale, ns);
  void *dqo = up(qo, sizeof qo), *dkv = up(kv, sizeof kv), *dl = up(last, sizeof last);
  for (int r = 0; r < reps; r++) {
    SI_CUDA_LAUNCH(kstore_kernel<<<1, threads, (DIM + 32) * 4>>>((bfloat16 const *)dk, (bfloat16 const *)dw, (float const *)dc,
                                                  (float const *)ds, (uint8_t *)dout, (float *)dsc,
                                                  (int const *)dqo, (int const *)dkv, (int const *)dl, eps));
  }
  int rc = cudaDeviceSynchronize();
  cudaMemcpyFromSymbol(cycles, kstore_cycles, sizeof(long long));
  cudaMemcpy(k_out, dout, no, cudaMemcpyDeviceToHost);
  cudaMemcpy(k_scale, dsc, ns, cudaMemcpyDeviceToHost);
  for (void *p : {dk, dw, dc, ds, dout, dsc, dqo, dkv, dl}) {
    cudaFree(p);
  }
  return rc;
}
