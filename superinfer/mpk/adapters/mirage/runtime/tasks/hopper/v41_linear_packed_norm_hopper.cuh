// SuperInfer task for the copied Mirage runtime (Apache-2.0); see NOTICE.
#pragma once
#include "../common/copy_sm80.cuh" // load_smem, which rmsnorm_hopper.cuh uses
#include "rmsnorm_hopper.cuh"
#include "v41_packed_linear_hopper.cuh"

// ============ DeepSeek-V4.1 packed linear with an RMSNorm prologue ============
//
// q_b_proj(q_a_norm(q_a)) as one task (E1): each linear task normalises the
// step's rows of x itself, so the linear waits for x, not for a norm task, and
// the decode chain loses one hop per layer. The norm is rms_norm_hopper_impl,
// one row at a time into shared memory, so the normalised rows are the
// rmsnorm task's bit for bit (its reduction depends on the row and the thread
// count only, NUM_THREADS = 256 as the worker runs); then the packed linear
// (v41_packed_linear_hopper.cuh) reads them from there. Each task recomputes
// the norm of a K-wide row: 2 * K bytes of x and of the weight, against
// ROWS * K bytes of its packed weight rows.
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
  for (int b = 0; b < num_rows; b++) {
    rms_norm_hopper_impl<T, 1, K, NUM_THREADS>(
        x + b * X_STRIDE, gamma_ptr, rows + b * K, eps);
    __syncthreads();
  }
  constexpr size_t MMA_OFFSET = ROWS_OFFSET + (BATCH * K * sizeof(T) + 15) / 16 * 16;
  v41_linear_packed_hopper_impl<T, BATCH, ROWS, K, FMT, K, OUT_STRIDE, 0, 0, MMA_OFFSET>(
      rows, w_ptr, s_ptr, nullptr, output_ptr, num_rows);
}

} // namespace kernel
