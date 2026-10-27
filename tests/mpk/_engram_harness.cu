// Standalone launcher for the host-resident Engram tasks (tests/mpk/test_engram_host_device.py).
// One block per task, as the MPK runtime runs them; the gather's table pointer is pinned host memory (UVA).
// The other V4.1 task headers first, as tasks/hopper/task_header.cuh includes them, so a helper name that clashes
// with theirs fails here and not only in the megakernel build.
#include "v41_packed_linear_hopper.cuh"
#include "v41_engram_hopper.cuh"

#include <cuda_runtime.h>

using kernel::bfloat16;

#define FINISH() return (int)cudaDeviceSynchronize() | (int)cudaGetLastError()

// The tiny test config: batch 3, window 4, 2 heads, head dim 64, hc_mult 4, hidden 64.
__global__ void hash_kernel(void const *windows, void const *constants, void *ids) {
  kernel::v41_engram_hash_hopper_impl<3, 4, 2>(windows, constants, ids);
}

template <bool PACKED>
__global__ void gather_kernel(void const *ids, void const *table, void const *scale, void *rows) {
  kernel::v41_engram_gather_host_hopper_impl<bfloat16, 3, 6, 64, PACKED, 0>(ids, table, scale, rows);
}

template <int EPS_BITS, int CLAMP_BITS>
__global__ void gate_kernel(void const *hidden, void const *kv, void const *q, void const *k, void *out) {
  kernel::v41_engram_gate_hopper_impl<bfloat16, 3, 4, 64, EPS_BITS, CLAMP_BITS>(hidden, kv, q, k, out);
}

extern "C" int launch_hash(void const *windows, void const *constants, void *ids, int threads) {
  hash_kernel<<<1, threads>>>(windows, constants, ids);
  FINISH();
}

extern "C" int launch_gather(int packed, void const *ids, void const *table, void const *scale, void *rows,
                             int threads) {
  if (packed) {
    gather_kernel<true><<<1, threads>>>(ids, table, scale, rows);
  } else {
    gather_kernel<false><<<1, threads>>>(ids, table, scale, rows);
  }
  FINISH();
}

// eps 1e-6 (0x358637BD) and clamp 1e-6, the tiny config's values
extern "C" int launch_gate(void const *hidden, void const *kv, void const *q, void const *k, void *out, int threads) {
  gate_kernel<0x358637BD, 0x358637BD><<<1, threads, 3 * 32 * sizeof(float)>>>(hidden, kv, q, k, out);
  FINISH();
}
