// Copied from mirage-project/mirage@63af900 (Apache-2.0) and modified in place; see NOTICE.
/* Copyright 2026 CMU
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once
#include "device_host/nvshmem_types.h"
#include "tasks/common/common_header.cuh"
#include "tasks/common/plan_rows.cuh"

#ifdef USE_NVSHMEM
#include <nvshmem.h>
#include <nvshmemx.h>
#endif

namespace kernel {

#ifdef USE_NVSHMEM

template <typename T, int BATCH_SIZE, int OUTPUT_SIZE, int OUTPUT_STRIDE>
__device__ __forceinline__ void nvshmem_tile_allreduce(void *input_ptr,
                                                       void *output_ptr,
                                                       void *_teams,
                                                       int task_offset,
                                                       int active_tokens) {
  // Output stride is the same as hidden size
  using c_hidden = ConstInt<OUTPUT_STRIDE>;
  using c_output = ConstInt<OUTPUT_SIZE>;
  using c_batch = ConstInt<BATCH_SIZE>;
  using c_1 = ConstInt<1>;
  auto tile_shape =
      nvshmemx::make_shape<c_output, int>(c_output{}, active_tokens);
  auto tile_stride = nvshmemx::make_stride<c_1, c_hidden>(c_1{}, c_hidden{});
  auto tile_layout = nvshmemx::make_layout(tile_shape, tile_stride);
  auto src_tensor = nvshmemx::Tensor<T, decltype(tile_layout)>(
      reinterpret_cast<T *>(input_ptr), tile_layout);
  auto dst_tensor = nvshmemx::Tensor<T, decltype(tile_layout)>(
      reinterpret_cast<T *>(output_ptr), tile_layout);

  nvshmem_team_t *teams = reinterpret_cast<nvshmem_team_t *>(_teams);

  struct empty {};
  int const rc = nvshmemx::tile_sum_reduce_block<
      decltype(src_tensor),
      decltype(dst_tensor),
      empty,
      nvshmemx::tile_coll_algo_t::NVLS_ONE_SHOT_PULL_NBI>(
      teams[task_offset], src_tensor, dst_tensor, empty{}, empty{}, 0, 0);
  // A non-zero rc means dst was never written: no multicast pointer for the
  // team (no NVLS: nvshmemi_mc_ptr returns NULL, NVSHMEM 3.8 reduce.cuh:2291)
  // or an invalid tile. Stop the kernel rather than return wrong tokens.
  // The printf is a debug build's (-DMPK_TRAP_PRINTF): vprintf is an extern
  // call, and any extern call in worker_kernel makes ptxas serialize every
  // wgmma in it (C7509).
  if (rc != 0) {
#ifdef MPK_TRAP_PRINTF
    if (threadIdx.x == 0) {
      printf("MPK: nvshmem_tile_allreduce failed on PE %d, task_offset %d, "
             "rc %d (NVLS multicast unavailable?)\n",
             nvshmem_my_pe(),
             task_offset,
             rc);
    }
#endif
    __trap();
  }

  // // Ensure completion of the NBI tile collective before reusing dst.
  // nvshmemx::tile_collective_wait_block<
  //     nvshmemx::tile_coll_algo_t::NVLS_ONE_SHOT_PULL_NBI>(teams[task_offset],
  //     0);
}

// One-shot P2P allreduce (MPK_ALLREDUCE=oneshot, superinfer patch 0030), one
// task per tile of OUTPUT_SIZE columns: the rank packs its partial's
// active_tokens rows into slot RANK of its tile of the symmetric buffer, one
// warp per peer puts that slot into the same slot of the peer's buffer with a
// signal add of 1, the task waits until its own tile signal reaches WORLD - 1,
// then sums the WORLD slots in rank order in fp32: every rank gets the same
// bits. buffer: this tile's [WORLD * BATCH_SIZE * OUTPUT_SIZE + 32] T, the 32
// T at the end the tile's uint64 signal (zeroed at allocation, patch 0030's
// runtime.cc). The task sets the signal back to 0 after its wait: a peer's
// next put into this tile comes from the same allreduce one step later, after
// it has used this rank's later partials, so after this reset. The wait
// spins inline (ld.acquire.sys), as the kernel's NVSHMEM event wait does: an
// nvshmem wait call is an extern call in worker_kernel (C7509). Peer puts are
// NVLink stores under NVSHMEM_BUILD_P2P_ONLY.
__device__ __forceinline__ unsigned long long
    oneshot_ld_acquire_sys_u64(unsigned long long const *p) {
  unsigned long long v;
  asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
               : "=l"(v)
               : "l"(p)
               : "memory");
  return v;
}

template <typename T,
          int BATCH_SIZE,
          int OUTPUT_SIZE,
          int OUTPUT_STRIDE,
          int WORLD,
          int RANK>
__device__ __forceinline__ void nvshmem_oneshot_allreduce(void const *input_ptr,
                                                          void *buffer_ptr,
                                                          void *output_ptr,
                                                          int active_tokens) {
  static_assert(WORLD >= 2 && 0 <= RANK && RANK < WORLD, "rank outside the world");
  static_assert(sizeof(T) == 2, "bf16 partials");
  constexpr int SLOT = BATCH_SIZE * OUTPUT_SIZE;
  T const *in = static_cast<T const *>(input_ptr);
  T *buffer = static_cast<T *>(buffer_ptr);
  T *out = static_cast<T *>(output_ptr);
  unsigned long long *signal =
      reinterpret_cast<unsigned long long *>(buffer + WORLD * SLOT);
  int const n = plan_rows<BATCH_SIZE>(active_tokens) * OUTPUT_SIZE; // common/plan_rows.cuh
  T *mine = buffer + RANK * SLOT;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    mine[i] = in[(i / OUTPUT_SIZE) * OUTPUT_STRIDE + i % OUTPUT_SIZE];
  }
  __syncthreads();
  for (int j = threadIdx.x / 32; j < WORLD - 1; j += blockDim.x / 32) {
    nvshmemx_putmem_signal_nbi_warp(mine,
                                    mine,
                                    n * sizeof(T),
                                    reinterpret_cast<uint64_t *>(signal),
                                    1,
                                    NVSHMEM_SIGNAL_ADD,
                                    j < RANK ? j : j + 1);
  }
  if (threadIdx.x == 0) {
    while (oneshot_ld_acquire_sys_u64(signal) < WORLD - 1) {
      __nanosleep(10);
    }
    *signal = 0;
    __threadfence();
  }
  __syncthreads();
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    float sum = 0.0f;
#pragma unroll
    for (int p = 0; p < WORLD; p++) {
      sum += float(buffer[p * SLOT + i]);
    }
    out[(i / OUTPUT_SIZE) * OUTPUT_STRIDE + i % OUTPUT_SIZE] = T(sum);
  }
}

#endif // USE_NVSHMEM

} // namespace kernel