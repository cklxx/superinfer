// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Diagnostic: take SMs away from kernels on the current stream, so a small
// GPU sees the per-SM bandwidth demand of a large one. occupy(k) parks one
// block holding all of an SM's shared memory on k SMs (side stream, no memory
// traffic) and makes the current stream wait until all k are resident;
// release() lets them exit after the current stream's work.
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

namespace superinfer::moe_gemm::starve {

__global__ void park(int* flags) {
  extern __shared__ int smem[];
  if (threadIdx.x == 0) {
    smem[0] = 0;
    atomicAdd(&flags[0], 1);
    while (atomicAdd(&flags[1], 0) == 0) __nanosleep(2000);
  }
  __syncthreads();
}

__global__ void gate(int* flags, int k) {
  while (atomicAdd(&flags[0], 0) < k) __nanosleep(500);
}

__global__ void release(int* flags) { atomicExch(&flags[1], 1); }

void occupy(torch::Tensor flags, int64_t k) {
  TORCH_CHECK(flags.scalar_type() == at::kInt && flags.numel() >= 2);
  static cudaStream_t side = nullptr;
  static cudaEvent_t ready = nullptr;
  if (side == nullptr) {
    C10_CUDA_CHECK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    C10_CUDA_CHECK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    // Under lazy module loading a first launch waits for running kernels,
    // which would deadlock against the parked blocks: load everything now.
    // Callers must also have run their own kernels once before occupy().
    cudaFuncAttributes attr;
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, park));
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, gate));
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attr, release));
  }
  int device = 0, smem = 0;
  C10_CUDA_CHECK(cudaGetDevice(&device));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(
      &smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
  C10_CUDA_CHECK(cudaFuncSetAttribute(
      park, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
  int* f = flags.data_ptr<int>();
  C10_CUDA_CHECK(cudaMemsetAsync(f, 0, 2 * sizeof(int), stream));
  if (k == 0) return;
  C10_CUDA_CHECK(cudaEventRecord(ready, stream));
  C10_CUDA_CHECK(cudaStreamWaitEvent(side, ready, 0));
  park<<<k, 1024, smem, side>>>(f);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  gate<<<1, 1, 0, stream>>>(f, int(k));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void release_all(torch::Tensor flags) {
  release<<<1, 1, 0, c10::cuda::getCurrentCUDAStream()>>>(
      flags.data_ptr<int>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace superinfer::moe_gemm::starve

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("occupy", &superinfer::moe_gemm::starve::occupy);
  m.def("release", &superinfer::moe_gemm::starve::release_all);
}
