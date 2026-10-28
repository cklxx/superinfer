// Standalone launcher for v41_sparse_mla_split (split_device_check.py): the attention split as wire registers it,
// one task per tile (grid.x) and token row (grid.y), on host buffers copied to and from the device. SP_HEADS, SP_DIM,
// SP_TILE, SP_ROPE come from -D (cos/sin fp32, as the release's tables); the paged metadata is one request of
// `num_tokens` rows ending at position kv_len - 1 (page size 64).
#include "v41_sparse_mla_hopper.cuh"

#include "harness_launch.cuh"
#include <cuda_runtime.h>

using kernel::bfloat16;

constexpr int PAGE = 64;
constexpr int SMEM = SP_TILE * SP_DIM * 2 + SP_HEADS * SP_TILE * 4 + 16 * (SP_DIM + 8) * 2; // the task's shared memory
__device__ long long split_cycles;

__global__ void split_kernel(bfloat16 const *q, bfloat16 const *rows, int const *valid, float const *cos,
                             float const *sin, float *partial, float *lse, float scale, int tiles, int const *qo,
                             int const *kv, int const *last) {
  long long const c0 = clock64();
  int const s = blockIdx.x, t = blockIdx.y;
  size_t const tile = (size_t)t * tiles + s;
  kernel::v41_sparse_mla_split_hopper_impl<bfloat16, float, SP_HEADS, SP_DIM, SP_TILE, SP_ROPE, PAGE>(
      q + (size_t)t * SP_HEADS * SP_DIM, rows + tile * SP_TILE * SP_DIM, valid + tile * SP_TILE, cos, sin,
      partial + tile * SP_HEADS * SP_DIM, lse + tile * SP_HEADS, scale, nullptr, 0, qo, kv, last, t);
  __syncthreads();
  if (threadIdx.x == 0 && s == 0 && t == 0) {
    split_cycles = clock64() - c0;
  }
}

__global__ void l2_flush(int *b, int n) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    b[i] += 1;
  }
}

static void *up(void const *host, size_t bytes) {
  void *dev = nullptr;
  cudaMalloc(&dev, bytes);
  cudaMemcpy(dev, host, bytes, cudaMemcpyHostToDevice);
  return dev;
}

// q [rows, HEADS, DIM] bf16, tiles of rows [rows, tiles, TILE, DIM] bf16 and valid [rows, tiles, TILE] int32, cos/sin
// [positions, ROPE / 2] fp32 -> partial [rows, tiles, HEADS, DIM] fp32, lse [rows, tiles, HEADS] fp32 (given; rows
// past num_tokens keep them). The tasks run reps times; with cold, a 256 MB write before each launch flushes L2.
// *cycles gets the mean clock64 span of task (0, 0)'s thread 0 over the launches after the first. Returns the CUDA
// error.
extern "C" int split_run(int threads, int rows, int tiles, int num_tokens, int kv_len, int positions, void const *q,
                         void const *tile_rows, void const *valid, void const *cos, void const *sin, void *partial,
                         void *lse, float scale, int reps, int cold, long long *cycles) {
  size_t const nq = (size_t)rows * SP_HEADS * SP_DIM * 2, nr = (size_t)rows * tiles * SP_TILE * SP_DIM * 2;
  size_t const nv = (size_t)rows * tiles * SP_TILE * 4, nt = (size_t)positions * (SP_ROPE / 2) * 4;
  size_t const np = (size_t)rows * tiles * SP_HEADS * SP_DIM * 4, nl = (size_t)rows * tiles * SP_HEADS * 4;
  int const qo[2] = {0, num_tokens}, kv[2] = {0, (kv_len + PAGE - 1) / PAGE}, last[1] = {kv_len - (kv[1] - 1) * PAGE};
  void *dq = up(q, nq), *dr = up(tile_rows, nr), *dv = up(valid, nv), *dc = up(cos, nt), *ds = up(sin, nt);
  void *dp = up(partial, np), *dl = up(lse, nl);
  void *dqo = up(qo, sizeof qo), *dkv = up(kv, sizeof kv), *dlast = up(last, sizeof last);
  int *flush = nullptr;
  if (cold) {
    cudaMalloc(&flush, 256 << 20);
  }
  cudaFuncSetAttribute(split_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
  long long total = 0;
  for (int r = 0; r < reps; r++) {
    if (cold) {
      SI_CUDA_LAUNCH(l2_flush<<<1024, 256>>>(flush, 64 << 20));
    }
    SI_CUDA_LAUNCH(split_kernel<<<dim3(tiles, rows), threads, SMEM>>>((bfloat16 const *)dq, (bfloat16 const *)dr, (int const *)dv,
                                                       (float const *)dc, (float const *)ds, (float *)dp,
                                                       (float *)dl, scale, tiles, (int const *)dqo,
                                                       (int const *)dkv, (int const *)dlast));
    long long c = 0;
    cudaMemcpyFromSymbol(&c, split_cycles, sizeof c);
    total += r > 0 ? c : 0;
  }
  int rc = cudaDeviceSynchronize();
  *cycles = reps > 1 ? total / (reps - 1) : 0;
  cudaMemcpy(partial, dp, np, cudaMemcpyDeviceToHost);
  cudaMemcpy(lse, dl, nl, cudaMemcpyDeviceToHost);
  for (void *p : {dq, dr, dv, dc, ds, dp, dl, dqo, dkv, dlast, (void *)flush}) {
    cudaFree(p);
  }
  return rc;
}
