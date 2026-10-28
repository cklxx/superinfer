// SuperInfer task for the copied Mirage runtime (Apache-2.0); see NOTICE.
#pragma once
#include "../common/copy_sm80.cuh" // load_smem, which rmsnorm_hopper.cuh uses
#include "rmsnorm_hopper.cuh"
#include "v41_packed_linear_hopper.cuh"

// ============ DeepSeek-V4.1 packed linear with an RMSNorm prologue ============
//
// q_b_proj(q_a_norm(q_a)) as one task (E1): each linear task normalises the
// step's rows of x itself, so the linear waits for x, not for a norm task, and
// the decode chain loses one hop per layer. The normalised rows are the
// rmsnorm task's (rms_norm_hopper_impl) bit for bit: its reduction depends on
// the row and the thread count only, NUM_THREADS = 256 as the worker runs. Then
// the packed linear (v41_packed_linear_hopper.cuh) reads them from shared
// memory. Each task recomputes the norm of a K-wide row: 2 * K bytes of x and
// of the weight, against ROWS * K bytes of its packed weight rows.
//
// All live rows go in one pass (v41_rms_norm_rows): one copy of the rows and
// gamma, each row's sum in rms_norm_hopper_impl's order, three barriers. The
// row-at-a-time rms_norm_hopper_impl paid a load round trip and five barriers
// per row, about half of the q_b task at R 6 (sm_89, cold L2, 40 x 1280: 24.2K
// -> 18.6K cycles). Shapes the pass does not cover (rows of a size or stride
// that is not whole 16-byte copies, more row sums than the norm region holds,
// a warp count that is not a power of two up to 32) keep the row-at-a-time
// path.
//
//   x       T     [BATCH, K]   row stride X_STRIDE (q_a: a view of q_a_kv)
//   gamma   T     [K]
//   w, s    as v41_linear_packed_hopper_impl, this task's rows
//   out     T     [BATCH, ROWS] row stride OUT_STRIDE
// num_rows <= BATCH rows live this step; rows num_rows.. are neither read nor
// written. Shared memory: the norm's 3 * K * sizeof(T) + its reduction, then
// BATCH * K * sizeof(T) of normalised rows, then the linear's mma sums
// (v41_linear_fp8_mma_smem). blockDim.x = NUM_THREADS.

namespace kernel {

// RMSNorm of x's num_rows rows in place: the rows are copied to rows (row
// stride K), gamma and the row sums to norm (the norm region), and each row
// gets rms_norm_hopper_impl<T, 1, K, NUM_THREADS>'s arithmetic: thread t sums
// v * v over k = t, t + NUM_THREADS, ..., the warp's xor tree, an xor tree of
// the NUM_THREADS / 32 warp sums, rsqrt(sum / K + eps), v *= rs * gamma,
// rounded to T. Each element is read and rewritten by one thread.
template <typename T, int BATCH, int K, int X_STRIDE, int NUM_THREADS>
__device__ __forceinline__ void v41_rms_norm_rows(T const *x,
                                                  T const *gamma,
                                                  T *rows,
                                                  char *norm,
                                                  float eps,
                                                  int num_rows) {
  constexpr int NUM_WARPS = NUM_THREADS / NUM_THREADS_PER_WARP;
  constexpr int CHUNKS = K * sizeof(T) / 16; // 16-byte copies a row
  T *gs = reinterpret_cast<T *>(norm);
  float *warp_sums = reinterpret_cast<float *>(norm + K * sizeof(T)); // [BATCH][NUM_WARPS]
  float *row_scale = warp_sums + BATCH * NUM_WARPS;                   // [BATCH]
#pragma unroll 1
  for (int i = threadIdx.x; i < (num_rows + 1) * CHUNKS; i += NUM_THREADS) {
    int const b = i / CHUNKS, c = i % CHUNKS;
    char const *src = reinterpret_cast<char const *>(b < num_rows ? x + b * X_STRIDE : gamma);
    char *dst = reinterpret_cast<char *>(b < num_rows ? rows + b * K : gs);
    v41_cp_async16(dst + c * 16, src + c * 16, true);
  }
  v41_cp_async_commit();
  v41_cp_async_wait<0>();
  __syncthreads();
  int const warp = threadIdx.x / NUM_THREADS_PER_WARP, lane = threadIdx.x % NUM_THREADS_PER_WARP;
#pragma unroll 1
  for (int b = 0; b < num_rows; b++) {
    float sum = 0.0f;
#pragma unroll 1
    for (int i = threadIdx.x; i < K; i += NUM_THREADS) {
      float val = (float)rows[b * K + i];
      sum += val * val;
    }
#pragma unroll
    for (int offset = NUM_THREADS_PER_WARP / 2; offset > 0; offset /= 2) {
      sum += shfl_xor_sync(sum, offset);
    }
    if (lane == 0) {
      warp_sums[b * NUM_WARPS + warp] = sum;
    }
  }
  __syncthreads();
  for (int b = warp; b < num_rows; b += NUM_WARPS) {
    float sum = lane < NUM_WARPS ? warp_sums[b * NUM_WARPS + lane] : 0.0f;
#pragma unroll
    for (int offset = NUM_WARPS / 2; offset > 0; offset /= 2) {
      sum += shfl_xor_sync(sum, offset);
    }
    if (lane == 0) {
      row_scale[b] = rsqrt(sum / float(K) + eps);
    }
  }
  __syncthreads();
#pragma unroll 1
  for (int i = threadIdx.x; i < num_rows * K; i += NUM_THREADS) {
    int const b = i / K, k = i % K;
    float val = (float)rows[b * K + k];
    float w = (float)gs[k];
    val *= row_scale[b] * w;
    rows[b * K + k] = (T)val;
  }
  __syncthreads();
}

template <typename T,
          int BATCH,
          int ROWS,
          int K,
          int FMT,
          int X_STRIDE,
          int OUT_STRIDE,
          int NUM_THREADS = 256>
__device__ __forceinline__ void
    v41_linear_packed_norm_hopper_impl(void const *x_ptr,
                                       void const *gamma_ptr,
                                       void const *w_ptr,
                                       void const *s_ptr,
                                       void *output_ptr,
                                       float eps,
                                       int num_rows = BATCH) {
  extern __shared__ char smem[];
  // rms_norm_hopper_impl's own buffers come first; the rows go after them
  constexpr size_t NORM_BYTES = 3 * sizeof(T) * K +
                                sizeof(float) * (NUM_THREADS / 32);
  constexpr size_t ROWS_OFFSET = (NORM_BYTES + 15) / 16 * 16;
  static_assert(K * sizeof(T) % 16 == 0, "16-byte loads of the rows");
  T *rows = reinterpret_cast<T *>(smem + ROWS_OFFSET);
  T const *x = static_cast<T const *>(x_ptr);
  constexpr int NUM_WARPS = NUM_THREADS / NUM_THREADS_PER_WARP;
  constexpr bool ONE_PASS =
      K * sizeof(T) % 16 == 0 && X_STRIDE * sizeof(T) % 16 == 0 &&
      NUM_THREADS % NUM_THREADS_PER_WARP == 0 && NUM_WARPS <= NUM_THREADS_PER_WARP &&
      (NUM_WARPS & (NUM_WARPS - 1)) == 0 &&
      K * sizeof(T) + sizeof(float) * BATCH * (NUM_WARPS + 1) <= NORM_BYTES;
  if constexpr (ONE_PASS) {
    v41_rms_norm_rows<T, BATCH, K, X_STRIDE, NUM_THREADS>(
        x, static_cast<T const *>(gamma_ptr), rows, smem, eps, num_rows);
  } else {
    for (int b = 0; b < num_rows; b++) {
      rms_norm_hopper_impl<T, 1, K, NUM_THREADS>(
          x + b * X_STRIDE, gamma_ptr, rows + b * K, eps);
      __syncthreads();
    }
  }
  constexpr size_t MMA_OFFSET = ROWS_OFFSET + (BATCH * K * sizeof(T) + 15) / 16 * 16;
#if defined(MPK_TARGET_CC)
  // the runtime build (persistent_kernel.py's -DMPK_TARGET_CC; runtime_header.h comes before the task headers): the
  // norm region, the rows and the mma's sums within the worker's dynamic shared memory. Standalone harnesses size
  // their own launch.
  static_assert(MMA_OFFSET + v41_linear_fp8_mma_smem<BATCH, ROWS>(NUM_THREADS / NUM_THREADS_PER_WARP) <=
                    mirage::runtime::MAX_DYNAMIC_SHARED_MEMORY_SIZE,
                "v41_linear_packed_norm: norm region + rows + mma sums exceed MAX_DYNAMIC_SHARED_MEMORY_SIZE");
#endif
  v41_linear_packed_hopper_impl<T, BATCH, ROWS, K, FMT, K, OUT_STRIDE, 0, 0, MMA_OFFSET>(
      rows, w_ptr, s_ptr, nullptr, output_ptr, num_rows);
}

} // namespace kernel
