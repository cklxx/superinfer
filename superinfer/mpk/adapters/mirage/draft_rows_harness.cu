// draft_rows_check substitutes the emitted HC body and graph's draft bitset.
#include "v41_hc_hopper.cuh"
#include "task_rows.cuh"
#include "harness_launch.cuh"
#include <cuda_runtime.h>
using kernel::bfloat16;
constexpr int K = @ROWS@;
__device__ unsigned int bits[] = {@BITS@};
__device__ unsigned int positions[] = {@POSITIONS@};
__device__ int draft_qo[] = {0, K};
struct Task {
  void const *input_ptrs[2];
  void *output_ptrs[1];
  struct { int merge_task_offset; } task_metadata;
};
__global__ void run(void const *trunk, void const *pre, void *hidden, int live, int draft) {
  int row = blockIdx.x;
  int target_qo[] = {0, live};
  // Position zero is the graph's termination task, never a draft task. Using it
  // exercises the unchanged target-pointer branch with the same emitted body.
  unsigned int pos = draft ? positions[row] : 0;
  int *task_qo_indptr = @SELECTOR@;
  Task task{{static_cast<bfloat16 const *>(trunk) + row * 4 * 5120,
             static_cast<float const *>(pre) + row * 4},
            {static_cast<bfloat16 *>(hidden) + row * 5120}, {row}};
  Task const *task_desc = &task;
@BODY@
}

extern "C" int replay(void const *trunk, void const *pre, void *hidden, int live, int draft) {
  void *dt = nullptr, *dp = nullptr, *dh = nullptr;
  constexpr size_t nt = K * 4 * 5120 * sizeof(bfloat16);
  constexpr size_t np = K * 4 * sizeof(float);
  constexpr size_t nh = K * 5120 * sizeof(bfloat16);
  cudaError_t rc = cudaSuccess;
#define CHECK(call) do { rc = call; if (rc != cudaSuccess) goto done; } while (0)
  CHECK(cudaMalloc(&dt, nt));
  CHECK(cudaMalloc(&dp, np));
  CHECK(cudaMalloc(&dh, nh));
  CHECK(cudaMemcpy(dt, trunk, nt, cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(dp, pre, np, cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(dh, hidden, nh, cudaMemcpyHostToDevice));
  SI_CUDA_LAUNCH(run<<<K, 128>>>(dt, dp, dh, live, draft));
  CHECK(cudaDeviceSynchronize());
  CHECK(cudaMemcpy(hidden, dh, nh, cudaMemcpyDeviceToHost));
done:
  cudaFree(dt);
  cudaFree(dp);
  cudaFree(dh);
  return static_cast<int>(rc);
#undef CHECK
}
