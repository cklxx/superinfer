// Standalone launcher for the V4.1 sliding-window KV store (swa_device_check.py) at the release's shape: the unfused
// v41_swa_kv_store (one task) and the store fused into the window gather (patch 0039, grid (chunks, rows)), on host
// buffers copied to and from the device. The pass is `rows` token rows of one request ending at position kv_len - 1
// (page size 64); the ring holds SLIDING + R_MAX records of 512 E4M3 codes + 16 UE8M0 scales.
#include "v41_kv_store_gather_hopper.cuh"

#include "harness_launch.cuh"
#include <cuda_runtime.h>

using kernel::bfloat16;

constexpr int D = 512, ROPE = 64, STRIDE = 1792, KV_OFF = 1280, PAGE = 64, R_MAX = 8, SLIDING = 128;
constexpr int SLOTS = SLIDING + R_MAX, RECORD = D + D / 32, CHUNK = 64, CHUNKS = SLIDING / CHUNK;
constexpr int STORE_SMEM = (D + 32) * 4, FUSED_SMEM = (R_MAX * RECORD + 15) / 16 * 16 + STORE_SMEM;
__device__ long long swa_cycles;

struct Meta {
  int const *qo, *kv, *last;
};

__global__ void store_kernel(bfloat16 const *in, bfloat16 const *w, bfloat16 const *cos, bfloat16 const *sin,
                             uint8_t *ring, int rows, Meta m) {
  long long const c0 = clock64();
  kernel::v41_swa_kv_store_hopper_impl<bfloat16, bfloat16, D, ROPE, STRIDE, KV_OFF, SLOTS, PAGE, true>(
      in, w, cos, sin, ring, nullptr, rows, nullptr, m.qo, m.kv, m.last, 1e-6f);
  __syncthreads();
  if (threadIdx.x == 0) {
    swa_cycles = clock64() - c0;
  }
}

// grid (CHUNKS, rows): chunk c of row t's window; the timed task is the last chunk of the last row, which computes
// every pass row's record
__global__ void fused_kernel(bfloat16 const *in, bfloat16 const *w, bfloat16 const *cos, bfloat16 const *sin,
                             uint8_t *ring, bfloat16 *rows_out, int *valid, Meta m) {
  long long const c0 = clock64();
  int const c = blockIdx.x, t = blockIdx.y;
  kernel::v41_swa_store_gather_hopper_impl<bfloat16, bfloat16, D, ROPE, STRIDE, KV_OFF, true, R_MAX, SLOTS, SLIDING,
                                           0, PAGE, PAGE, SLIDING, false, CHUNK>(
      in, w, cos, sin, ring, nullptr, nullptr, nullptr, rows_out + ((size_t)t * SLIDING + c * CHUNK) * D,
      valid + t * SLIDING + c * CHUNK, nullptr, m.qo, m.kv, m.last, 1e-6f, t | c << 16);
  __syncthreads();
  if (threadIdx.x == 0 && c == CHUNKS - 1 && t == gridDim.y - 1) {
    swa_cycles = clock64() - c0;
  }
}

static void *up(void const *host, size_t bytes) {
  void *dev = nullptr;
  cudaMalloc(&dev, bytes);
  if (host != nullptr) {
    cudaMemcpy(dev, host, bytes, cudaMemcpyHostToDevice);
  } else {
    cudaMemset(dev, 0, bytes);
  }
  return dev;
}

// in [rows, STRIDE] bf16, w [D] bf16, cos/sin [positions, ROPE / 2] bf16, ring [SLOTS, RECORD] (in and out); fused
// also rows_out [rows, SLIDING, D] bf16 and valid [rows, SLIDING] int32. The task(s) run reps times on the same
// buffers (the later ones warm; every run writes the same bytes); *cycles gets the last run's timed task. Returns
// the CUDA error.
extern "C" int swa_run(int fused, int threads, int rows, int kv_len, int positions, void const *in, void const *w,
                       void const *cos, void const *sin, void *ring, void *rows_out, void *valid, int reps,
                       long long *cycles) {
  int const qo[2] = {0, rows}, kv[2] = {0, (kv_len + PAGE - 1) / PAGE}, last[1] = {kv_len - (kv[1] - 1) * PAGE};
  size_t const tab = (size_t)positions * (ROPE / 2) * 2, ring_b = (size_t)SLOTS * RECORD;
  size_t const rows_b = (size_t)rows * SLIDING * D * 2, valid_b = (size_t)rows * SLIDING * 4;
  void *din = up(in, (size_t)rows * STRIDE * 2), *dw = up(w, D * 2), *dc = up(cos, tab), *ds = up(sin, tab);
  void *dring = up(ring, ring_b), *drows = up(nullptr, rows_b), *dvalid = up(nullptr, valid_b);
  void *dqo = up(qo, sizeof qo), *dkv = up(kv, sizeof kv), *dlast = up(last, sizeof last);
  Meta m{(int const *)dqo, (int const *)dkv, (int const *)dlast};
  for (int r = 0; r < reps; r++) {
    if (fused) {
      SI_CUDA_LAUNCH(fused_kernel<<<dim3(CHUNKS, rows), threads, FUSED_SMEM>>>((bfloat16 const *)din, (bfloat16 const *)dw,
                                                                (bfloat16 const *)dc, (bfloat16 const *)ds,
                                                                (uint8_t *)dring, (bfloat16 *)drows, (int *)dvalid, m));
    } else {
      SI_CUDA_LAUNCH(store_kernel<<<1, threads, STORE_SMEM>>>((bfloat16 const *)din, (bfloat16 const *)dw, (bfloat16 const *)dc,
                                               (bfloat16 const *)ds, (uint8_t *)dring, rows, m));
    }
  }
  int rc = cudaDeviceSynchronize();
  cudaMemcpyFromSymbol(cycles, swa_cycles, sizeof(long long));
  cudaMemcpy(ring, dring, ring_b, cudaMemcpyDeviceToHost);
  if (fused) {
    cudaMemcpy(rows_out, drows, rows_b, cudaMemcpyDeviceToHost);
    cudaMemcpy(valid, dvalid, valid_b, cudaMemcpyDeviceToHost);
  }
  for (void *p : {din, dw, dc, ds, dring, drows, dvalid, dqo, dkv, dlast}) {
    cudaFree(p);
  }
  return rc ? rc : (int)cudaGetLastError();
}
