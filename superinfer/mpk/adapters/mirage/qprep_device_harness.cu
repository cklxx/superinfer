// Standalone launcher for v41_index_q_prep (qprep_device_check.py): the indexer's query prep as wire registers it,
// one task (grid 1) over the step's tokens, on host buffers copied to and from the device. QP_HEADS, QP_DIM, QP_ROPE
// come from -D; the paged metadata is one request of `live` tokens ending at position kv_len - 1 (page size 64).
#include "v41_index_q_prep_hopper.cuh"

#include "harness_launch.cuh"
#include <cuda_runtime.h>

using kernel::bfloat16;

constexpr int PAGE = 64;
__device__ long long qprep_cycles;

__global__ void qprep_kernel(bfloat16 const *q, bfloat16 const *w, float const *cos, float const *sin,
                             uint8_t *q_out, float *w_out, int const *qo, int const *kv, int const *last) {
  long long const c0 = clock64();
  kernel::v41_index_q_prep_hopper_impl<bfloat16, float, QP_HEADS, QP_DIM, QP_ROPE, PAGE, true>(
      q, w, cos, sin, q_out, w_out, qo, kv, last);
  __syncthreads();
  if (threadIdx.x == 0) {
    qprep_cycles = clock64() - c0;
  }
}

static void *up(void const *host, size_t bytes) {
  void *dev = nullptr;
  cudaMalloc(&dev, bytes);
  cudaMemcpy(dev, host, bytes, cudaMemcpyHostToDevice);
  return dev;
}

// q [rows, HEADS * DIM] bf16, w [rows, HEADS] bf16, cos/sin [positions, ROPE / 2] fp32 -> q_out [rows, HEADS * DIM]
// index byte layout per head, w_out [rows, HEADS] fp32 (the QP_ prefixes dropped; rows past `live` are left as given). The task runs
// reps times (the later ones warm); *cycles gets the last launch's clock64 span of thread 0. Returns the CUDA error.
extern "C" int qprep_run(int threads, int rows, int live, int kv_len, int positions, void const *q, void const *w,
                         void const *cos, void const *sin, void *q_out, void *w_out, int reps, long long *cycles) {
  size_t const nq = (size_t)rows * QP_HEADS * QP_DIM, nw = (size_t)rows * QP_HEADS;
  size_t const nt = (size_t)positions * (QP_ROPE / 2);
  int const qo[2] = {0, live}, kv[2] = {0, (kv_len + PAGE - 1) / PAGE}, last[1] = {kv_len - (kv[1] - 1) * PAGE};
  void *dq = up(q, nq * 2), *dw = up(w, nw * 2), *dc = up(cos, nt * 4), *ds = up(sin, nt * 4);
  void *dqo = up(q_out, nq), *dwo = up(w_out, nw * 4);
  void *dqi = up(qo, sizeof qo), *dkv = up(kv, sizeof kv), *dl = up(last, sizeof last);
  for (int r = 0; r < reps; r++) {
    SI_CUDA_LAUNCH(qprep_kernel<<<1, threads, QP_HEADS * QP_DIM * 4>>>((bfloat16 const *)dq, (bfloat16 const *)dw,
                                                        (float const *)dc, (float const *)ds, (uint8_t *)dqo,
                                                        (float *)dwo, (int const *)dqi, (int const *)dkv,
                                                        (int const *)dl));
  }
  int rc = cudaDeviceSynchronize();
  cudaMemcpyFromSymbol(cycles, qprep_cycles, sizeof(long long));
  cudaMemcpy(q_out, dqo, nq, cudaMemcpyDeviceToHost);
  cudaMemcpy(w_out, dwo, nw * 4, cudaMemcpyDeviceToHost);
  for (void *p : {dq, dw, dc, ds, dqo, dwo, dqi, dkv, dl}) {
    cudaFree(p);
  }
  return rc;
}
