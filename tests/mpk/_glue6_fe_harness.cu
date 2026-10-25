// Standalone launcher for the V4.1 SM90 front-end glue tasks (tests/mpk/test_glue6_fe_device.py).
// Each task impl runs in its own __global__ wrapper, one block, as the MPK runtime runs these one-task kinds.
// SIMT only, so it also runs on SM80+.
#include "v41_index_k_store_hopper.cuh"
#include "v41_index_q_prep_hopper.cuh"
#include "v41_kv_compress_hopper.cuh"
#include "v41_kv_gather_hopper.cuh"
#include "v41_swa_kv_store_hopper.cuh"

#include <cuda_runtime.h>

using kernel::bfloat16;

#define SMEM_LAUNCH(kern, threads, smem, ...)                                                                          \
  do {                                                                                                                 \
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)(smem));                             \
    kern<<<1, threads, smem>>>(__VA_ARGS__);                                                                           \
    return (int)cudaDeviceSynchronize() | (int)cudaGetLastError();                                                    \
  } while (0)

#define META int const *qo, int const *indptr, int const *last

// V4.1: head_dim 512, rope 64 interleaved, q_a_kv = [q_lora 1280 | kv 512], window 128, page 64, fp32 tables
template <bool IL, int D, int R, int STRIDE, int OFF, int W>
__global__ void swa_kernel(void const *in, void const *w, void const *cos, void const *sin, void *cache, META,
                           float eps) {
  kernel::v41_swa_kv_store_hopper_impl<bfloat16, float, D, R, STRIDE, OFF, W, 64, IL>(in, w, cos, sin, cache, qo,
                                                                                       indptr, last, eps);
}

extern "C" int launch_swa_store(int variant, void const *in, void const *w, void const *cos, void const *sin,
                                void *cache, META, float eps, int threads) {
  if (variant == 0) {
    SMEM_LAUNCH((swa_kernel<true, 512, 64, 1792, 1280, 128>), threads, (512 + 32) * 4, in, w, cos, sin, cache, qo,
                indptr, last, eps);
  }
  // NeoX halves, 256 lanes (rope 32), window 16, the KV row at the start of a 320-wide row
  SMEM_LAUNCH((swa_kernel<false, 256, 32, 320, 0, 16>), threads, (256 + 32) * 4, in, w, cos, sin, cache, qo, indptr,
              last, eps);
}

template <int W, int WR, int K, int SLOTS>
__global__ void gather_kernel(void const *swa, void const *topk, void const *cache_c, void *rows, META) {
  kernel::v41_kv_gather_hopper_impl<bfloat16, 512, W, WR, K, SLOTS, 64>(swa, topk, cache_c, rows, qo, indptr, last);
}

extern "C" int launch_gather(int variant, void const *swa, void const *topk, void const *cache_c, void *rows, META,
                             int threads) {
  if (variant == 0) {  // a sparse layer: window 128 + top-512 of 18 pages of compressed records
    SMEM_LAUNCH((gather_kernel<128, 128, 512, 18 * 64>), threads, 0, swa, topk, cache_c, rows, qo, indptr, last);
  }
  // a window-only layer whose context is shorter than the window: 100 rows of a 128 ring
  SMEM_LAUNCH((gather_kernel<128, 100, 0, 0>), threads, 0, swa, topk, cache_c, rows, qo, indptr, last);
}

template <bool IL>
__global__ void q_prep_kernel(void const *q_in, void const *w_in, void const *cos, void const *sin, void *q_out,
                              void *w_out, META) {
  kernel::v41_index_q_prep_hopper_impl<bfloat16, float, 32, 128, 64, 64, IL>(q_in, w_in, cos, sin, q_out, w_out, qo,
                                                                             indptr, last);
}

extern "C" int launch_q_prep(int interleaved, void const *q_in, void const *w_in, void const *cos, void const *sin,
                             void *q_out, void *w_out, META, int threads) {
  if (interleaved) {
    SMEM_LAUNCH(q_prep_kernel<true>, threads, 32 * 128 * 4, q_in, w_in, cos, sin, q_out, w_out, qo, indptr, last);
  }
  SMEM_LAUNCH(q_prep_kernel<false>, threads, 32 * 128 * 4, q_in, w_in, cos, sin, q_out, w_out, qo, indptr, last);
}

template <int RATIO>
__global__ void k_store_kernel(void const *k_in, void const *w, void const *cos, void const *sin, void *k_out,
                               void *k_scale, META, float eps) {
  kernel::v41_index_k_store_hopper_impl<bfloat16, float, 128, 64, RATIO, 18 * 64, 64, true>(
      k_in, w, cos, sin, k_out, k_scale, qo, indptr, last, eps);
}

extern "C" int launch_k_store(int ratio, void const *k_in, void const *w, void const *cos, void const *sin,
                              void *k_out, void *k_scale, META, float eps, int threads) {
  if (ratio == 2) {
    SMEM_LAUNCH(k_store_kernel<2>, threads, (128 + 32) * 4, k_in, w, cos, sin, k_out, k_scale, qo, indptr, last, eps);
  }
  SMEM_LAUNCH(k_store_kernel<1>, threads, (128 + 32) * 4, k_in, w, cos, sin, k_out, k_scale, qo, indptr, last, eps);
}

template <int RATIO>
__global__ void compress_kernel(void const *proj, void const *w, void const *cos, void const *sin, void *state,
                                void *cache_c, void *kv_c, META, float eps) {
  kernel::v41_kv_compress_hopper_impl<bfloat16, float, 512, 64, RATIO, 18 * 64, 64, true>(
      proj, w, cos, sin, state, cache_c, kv_c, qo, indptr, last, eps);
}

extern "C" int launch_compress(int ratio, void const *proj, void const *w, void const *cos, void const *sin,
                               void *state, void *cache_c, void *kv_c, META, float eps, int threads) {
  if (ratio == 2) {
    SMEM_LAUNCH(compress_kernel<2>, threads, (512 + 32) * 4, proj, w, cos, sin, state, cache_c, kv_c, qo, indptr,
                last, eps);
  }
  SMEM_LAUNCH(compress_kernel<1>, threads, (512 + 32) * 4, proj, w, cos, sin, state, cache_c, kv_c, qo, indptr, last,
              eps);
}
