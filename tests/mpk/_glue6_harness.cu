// Standalone launcher for the V4.1 SM90 glue tasks (tests/mpk/test_glue6_device.py).
// Each task impl runs in its own __global__ wrapper; blockIdx.x plays the MPK task index and offsets the
// pointers the way the runtime's input maps partition a tensor along grid.x. SIMT only, so it also runs on SM80+.
#include "v41_index_hopper.cuh"
#include "v41_inverse_rope_hopper.cuh"
#include "v41_router_topk_hopper.cuh"
#include "v41_sparse_mla_hopper.cuh"

#include <cuda_runtime.h>

using kernel::bfloat16;

#define SMEM_LAUNCH(kern, grid, threads, smem, ...)                                                                    \
  do {                                                                                                                 \
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)(smem));                             \
    kern<<<grid, threads, smem>>>(__VA_ARGS__);                                                                        \
    return (int)cudaDeviceSynchronize() | (int)cudaGetLastError();                                                    \
  } while (0)

// ---- router ----------------------------------------------------------------------------------------------------
template <int E, int K, int S>
__global__ void router_kernel(void const *logits, void const *bias, void *w, void *idx, void *act, int rows,
                              float scale) {
  kernel::v41_router_topk_hopper_impl<bfloat16, E, K, S>(logits, bias, w, idx, act, rows, scale);
}

extern "C" int launch_router(int variant, void const *logits, void const *bias, void *w, void *idx, void *act,
                             int rows, float scale, int threads) {
  if (variant == 0) {
    SMEM_LAUNCH((router_kernel<384, 6, 384>), 1, threads, 384 * 8 + 64, logits, bias, w, idx, act, rows, scale);
  }
  SMEM_LAUNCH((router_kernel<24, 3, 32>), 1, threads, 24 * 8 + 64, logits, bias, w, idx, act, rows, scale);
}

// ---- inverse RoPE: grid.x splits the heads ---------------------------------------------------------------------
template <typename TC, int H, int D, int R, int IO, bool IL>
__global__ void rope_kernel(void const *in, void const *cos, void const *sin, void *out, int const *qo,
                            int const *indptr, int const *last) {
  size_t off = (size_t)blockIdx.x * H * D;
  kernel::v41_inverse_rope_hopper_impl<bfloat16, TC, H, D, R, IO, 64, IL>(
      static_cast<bfloat16 const *>(in) + off, cos, sin, static_cast<bfloat16 *>(out) + off, qo, indptr, last);
}

extern "C" int launch_rope(int variant, void const *in, void const *cos, void const *sin, void *out, int const *qo,
                           int const *indptr, int const *last, int tasks, int threads) {
  if (variant == 0) {  // V4.1: 64 heads x 512, rope on the last 64 lanes, interleaved, fp32 tables
    SMEM_LAUNCH((rope_kernel<float, 64, 512, 64, 32768, true>), tasks, threads, 0, in, cos, sin, out, qo, indptr,
                last);
  }
  // 4 heads x 128, NeoX halves on the last 32 lanes, bf16 tables
  SMEM_LAUNCH((rope_kernel<bfloat16, 4, 128, 32, 512, false>), tasks, threads, 0, in, cos, sin, out, qo, indptr,
              last);
}

// ---- sparse MLA split (grid.x = splits) and merge (grid.x splits the heads) ------------------------------------
template <int H, int D, int TILE>
__global__ void split_kernel(void const *q, void const *rows, void *partial, void *lse, float scale) {
  kernel::v41_sparse_mla_split_hopper_impl<bfloat16, H, D, TILE>(
      q, static_cast<bfloat16 const *>(rows) + (size_t)blockIdx.x * TILE * D,
      static_cast<float *>(partial) + (size_t)blockIdx.x * H * D, static_cast<float *>(lse) + blockIdx.x * H, scale);
}

template <int S, int HT, int H, int D>
__global__ void merge_kernel(void const *partial, void const *lse, void const *sink, void *out) {
  kernel::v41_sparse_mla_merge_hopper_impl<bfloat16, S, HT, D, H * D, H>(
      static_cast<float const *>(partial) + (size_t)blockIdx.x * HT * D,
      static_cast<float const *>(lse) + blockIdx.x * HT,
      sink == nullptr ? nullptr : static_cast<float const *>(sink) + blockIdx.x * HT,
      static_cast<bfloat16 *>(out) + (size_t)blockIdx.x * HT * D);
}

extern "C" int launch_split(int variant, void const *q, void const *rows, void *partial, void *lse, float scale,
                            int splits, int threads) {
  if (variant == 0) {
    SMEM_LAUNCH((split_kernel<64, 512, 64>), splits, threads, 64 * 512 * 2, q, rows, partial, lse, scale);
  }
  SMEM_LAUNCH((split_kernel<4, 256, 16>), splits, threads, 16 * 256 * 2, q, rows, partial, lse, scale);
}

extern "C" int launch_merge(int variant, void const *partial, void const *lse, void const *sink, void *out,
                            int threads) {
  if (variant == 0) {  // 10 splits, 64 heads, 8 tasks of 8 heads
    SMEM_LAUNCH((merge_kernel<10, 8, 64, 512>), 8, threads, 8 * 11 * 4, partial, lse, sink, out);
  }
  if (variant == 1) {  // 2 splits, 64 heads, one task
    SMEM_LAUNCH((merge_kernel<2, 64, 64, 512>), 1, threads, 64 * 3 * 4, partial, lse, sink, out);
  }
  SMEM_LAUNCH((merge_kernel<3, 4, 4, 256>), 1, threads, 4 * 4 * 4, partial, lse, sink, out);
}

// ---- indexer: logits (grid.x = pages) and top-k ----------------------------------------------------------------
template <int H, int D, int PS>
__global__ void logits_kernel(void const *q, void const *w, void const *k, void const *k_scale, void *out) {
  kernel::v41_index_logits_hopper_impl<bfloat16, H, D, PS>(
      q, w, static_cast<uint8_t const *>(k) + (size_t)blockIdx.x * PS * D,
      static_cast<float const *>(k_scale) + blockIdx.x * PS, static_cast<bfloat16 *>(out) + blockIdx.x * PS);
}

extern "C" int launch_logits(void const *q, void const *w, void const *k, void const *k_scale, void *out, int pages,
                             int threads) {
  SMEM_LAUNCH((logits_kernel<32, 128, 64>), pages, threads, (32 * 129 + 64 * 128) * 4, q, w, k, k_scale, out);
}

template <int N, int K, int NV>
__global__ void topk_kernel(void const *logits, void *out) {
  kernel::v41_index_topk_hopper_impl<bfloat16, N, K, NV>(logits, out);
}

extern "C" int launch_topk(int variant, void const *logits, void *out, int threads) {
  constexpr int SMEM = 256 * 4 + 32 * 4 + 512 * 8 + 16;
  if (variant == 0) {
    SMEM_LAUNCH((topk_kernel<1152, 512, 1152>), 1, threads, SMEM, logits, out);
  }
  if (variant == 1) {
    SMEM_LAUNCH((topk_kernel<1152, 512, 1000>), 1, threads, SMEM, logits, out);
  }
  SMEM_LAUNCH((topk_kernel<256, 512, 200>), 1, threads, SMEM, logits, out);
}
