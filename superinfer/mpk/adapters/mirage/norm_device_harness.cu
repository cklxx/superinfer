// Standalone launcher for rms_norm_hopper_impl on a strided input (norm_device_check.py): q_a_norm reads q_a, the
// first NORM_WIDTH columns of q_a_kv rows NORM_STRIDE apart, at NORM_ROWS rows. Two layouts:
//   one task   grid 1, BATCH_SIZE = R, the task's input the view's base (wire before the fix: rows_bounded at R > 1);
//   per row    grid R, BATCH_SIZE = 1, task t's input the view's row t (the runtime's split of a view).
#include "../common/copy_sm80.cuh"  // load_smem, as tasks/hopper/task_header.cuh includes it first
#include "rmsnorm_hopper.cuh"

#include "harness_launch.cuh"
#include <cuda_runtime.h>

using kernel::bfloat16;

constexpr int R_ = NORM_ROWS, W_ = NORM_WIDTH, S_ = NORM_STRIDE, THREADS = 256;
constexpr size_t SMEM = sizeof(bfloat16) * 3 * W_ + 1024;

__global__ void one_task(bfloat16 const *x, bfloat16 const *w, bfloat16 *out, float eps, int live) {
  kernel::rms_norm_hopper_impl<bfloat16, R_, W_, THREADS>(x, w, out, eps, live);
}
__global__ void per_row(bfloat16 const *x, bfloat16 const *w, bfloat16 *out, float eps) {
  int const t = blockIdx.x;
  kernel::rms_norm_hopper_impl<bfloat16, 1, W_, THREADS>(x + (size_t)t * S_, w, out + (size_t)t * W_, eps);
}

// x: host [R, S], w: [W], out: host [R, W]; per_row_layout 0 or 1; live: the rows this step.
extern "C" int norm_run(void const *x, void const *w, void *out, float eps, int per_row_layout, int live) {
  void *dx, *dw, *dout;
  cudaMalloc(&dx, sizeof(bfloat16) * R_ * S_);
  cudaMalloc(&dw, sizeof(bfloat16) * W_);
  cudaMalloc(&dout, sizeof(bfloat16) * R_ * W_);
  cudaMemcpy(dx, x, sizeof(bfloat16) * R_ * S_, cudaMemcpyHostToDevice);
  cudaMemcpy(dw, w, sizeof(bfloat16) * W_, cudaMemcpyHostToDevice);
  cudaMemcpy(dout, out, sizeof(bfloat16) * R_ * W_, cudaMemcpyHostToDevice);
  if (per_row_layout) {
    cudaFuncSetAttribute(per_row, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    SI_CUDA_LAUNCH(per_row<<<R_, THREADS, SMEM>>>((bfloat16 const *)dx, (bfloat16 const *)dw, (bfloat16 *)dout, eps));
  } else {
    cudaFuncSetAttribute(one_task, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    SI_CUDA_LAUNCH(one_task<<<1, THREADS, SMEM>>>((bfloat16 const *)dx, (bfloat16 const *)dw, (bfloat16 *)dout, eps, live));
  }
  int rc = cudaDeviceSynchronize();
  cudaMemcpy(out, dout, sizeof(bfloat16) * R_ * W_, cudaMemcpyDeviceToHost);
  cudaFree(dx);
  cudaFree(dw);
  cudaFree(dout);
  return rc;
}
