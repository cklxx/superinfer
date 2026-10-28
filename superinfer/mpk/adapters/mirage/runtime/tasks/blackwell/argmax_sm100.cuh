// Copied from mirage-project/mirage@63af900 (Apache-2.0) and modified in place; see NOTICE.
/* Copyright 2025 CMU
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
#include "tasks/common/utils.cuh"
#include "tasks/common/plan_rows.cuh"

#include <cutlass/arch/barrier.h>

namespace kernel {
#ifdef MPK_CAPTURE_TARGET_LOGITS
__device__ uint16_t *v41_target_logits_trace;
__device__ uint16_t const *v41_target_logits_source;
__device__ int const *v41_target_logits_step;
#endif
#ifdef MPK_CAPTURE_LOGITS
// Diagnostic only: one request row, copied before reduction. No sampling or
// reduction changes; the host reads this after the complete launch synchronizes.
__device__ uint16_t *v41_diagnostic_logits;
__device__ int const *v41_diagnostic_step;
#endif

template <typename T>
__device__ __forceinline__ void warp_reduce_max_idx_sm100(T &val,
                                                          long long &idx) {
#pragma unroll
  for (int offset = 16; offset > 0; offset /= 2) {
    float tmp = __shfl_down_sync(0xffffffff, (float)val, offset);
    T other_val = (T)tmp;
    long long other_idx = __shfl_down_sync(0xffffffff, idx, offset);
    // an exact tie keeps the lower index: argmax_reduce's (candidate, index)
    // packing orders it as the global id, so the lowest id (torch.argmax)
    if (other_val > val || (other_val == val && other_idx < idx)) {
      val = other_val;
      idx = other_idx;
    }
  }
}

template <typename T>
__device__ __forceinline__ void block_reduce_max_idx_sm100(T &val,
                                                           long long &idx) {
  // Align the shared memory to 128 bytes
  extern __shared__ char smem[];
  long long *smem_idxs =
      (long long *)((reinterpret_cast<uintptr_t>(smem) + 127) / 128 * 128);
  T *smem_vals = reinterpret_cast<T *>(smem_idxs + 32); // max 32 warps

  cutlass::arch::NamedBarrier wg_barrier(NUM_THREADS, /*bar-id*/ 6);

  warp_reduce_max_idx_sm100(val, idx);

  int my_lane_id = lane_id();
  int my_warp_id = warp_id();

  if (my_lane_id == 0) {
    smem_vals[my_warp_id] = val;
    smem_idxs[my_warp_id] = idx;
  }

  wg_barrier.arrive_and_wait();

  // Only thread 0 holds the final result
  if (my_warp_id == 0) {
    T block_max_val = T(-inf);
    long long block_max_idx = -1;

    int num_warps = (NUM_THREADS + 31) >> log2_constexpr(NUM_THREADS_PER_WARP);
    if (my_lane_id < num_warps) {
      block_max_val = smem_vals[my_lane_id];
      block_max_idx = smem_idxs[my_lane_id];
    }
    warp_reduce_max_idx_sm100(block_max_val, block_max_idx);

    if (my_lane_id == 0) {
      val = block_max_val;
      idx = block_max_idx;
    }
  }
}

template <typename T,
          int BATCH_SIZE,
          int CHUNK_SIZE,
          int NUM_PARTIAL_TASKS,
          int VOCAB_SIZE = CHUNK_SIZE *NUM_PARTIAL_TASKS>
__device__ __forceinline__ void
    argmax_partial_sm100_kernel(void const *__restrict__ input_ptr,
                                void *__restrict__ output_val_ptr,
                                void *__restrict__ output_idx_ptr,
                                int num_active_tokens,
                                int chunk_start = 0) {
  num_active_tokens = plan_rows<BATCH_SIZE>(num_active_tokens); // superinfer: common/plan_rows.cuh
  T const *__restrict__ input = static_cast<T const *>(input_ptr);
  T *__restrict__ output_val = static_cast<T *>(output_val_ptr);
  long long *__restrict__ output_idx = static_cast<long long *>(output_idx_ptr);

  int tidx = threadIdx.x;
  // Positions at/after VOCAB_SIZE are lm_head padding rows; keep them out of
  // the reduction so a padding logit can never win the argmax.
  int const valid_len = min(CHUNK_SIZE, VOCAB_SIZE - chunk_start);

#ifdef MPK_CAPTURE_TARGET_LOGITS
  // Pointer identity excludes the draft and Markov heads, even with the same
  // template shape. A later verify overwrites only previously rejected rows:
  // the runtime advances step past every committed row before the next pass.
  if (reinterpret_cast<uint16_t const *>(input) == v41_target_logits_source + chunk_start) {
    for (int r = 0; r < num_active_tokens; ++r) {
      int const pos = *v41_target_logits_step + r + 1;
      if (pos >= 0 && pos < MPK_TARGET_LOGITS_ROWS) {
        for (int i = tidx; i < valid_len; i += blockDim.x) {
          v41_target_logits_trace[size_t(pos) * MPK_TARGET_LOGITS_COLS + chunk_start + i] =
              reinterpret_cast<uint16_t const *>(input)[size_t(r) * CHUNK_SIZE * NUM_PARTIAL_TASKS + i];
        }
      }
    }
  }
#endif

#ifdef MPK_CAPTURE_LOGITS
  static_assert(BATCH_SIZE == 1 && VOCAB_SIZE == MPK_CAPTURE_LOGITS_COLS);
  int const trace_row = *v41_diagnostic_step + 1 - MPK_CAPTURE_LOGITS_START;
  if (tidx < NUM_THREADS && trace_row >= 0 && trace_row < MPK_CAPTURE_LOGITS_ROWS && num_active_tokens == 1) {
    for (int i = tidx; i < valid_len; i += NUM_THREADS) {
      v41_diagnostic_logits[static_cast<size_t>(trace_row) * VOCAB_SIZE + chunk_start + i] =
          reinterpret_cast<uint16_t const *>(input)[i];
    }
  }
#endif

  // Every worker thread scans (the old body used NUM_THREADS, 128 of the Hopper
  // worker's 256): a row's chunk as 16-byte loads, ARGMAX_LOADS of them in
  // flight per thread, each thread visiting its elements in increasing index,
  // so a strict > keeps its lowest index of the max (bf16: a vector's __hmax2
  // maximum, then its first element equal to it). A warp then reduces each
  // row in registers, lowest index on a tie (torch.argmax's first maximum),
  // and one barrier per ARGMAX_ROWS rows lets warp g reduce row g's warps.
  // Values at or below T(-inf) never win (index -1), as before. An unaligned
  // chunk or row stride scans element by element.
  constexpr int VEC = 16 / sizeof(T);
  constexpr int ARGMAX_LOADS = 8;
  constexpr int ARGMAX_ROWS = BATCH_SIZE < 8 ? BATCH_SIZE : 8;
  constexpr size_t ROW_STRIDE = size_t(CHUNK_SIZE) * NUM_PARTIAL_TASKS;
  float const floor_val = float(T(-inf));
  int const nthreads = blockDim.x, warp = tidx / 32, lane = tidx % 32;
  int const num_warps = nthreads / 32;
  bool const vec = reinterpret_cast<uintptr_t>(input) % 16 == 0 &&
                   ROW_STRIDE * sizeof(T) % 16 == 0;
  int const num_vecs = vec ? valid_len / VEC : 0;
  extern __shared__ char smem[];
  float *warp_val =
      reinterpret_cast<float *>((reinterpret_cast<uintptr_t>(smem) + 127) / 128 * 128);
  int *warp_idx = reinterpret_cast<int *>(warp_val + ARGMAX_ROWS * 32);

  for (int r0 = 0; r0 < num_active_tokens; r0 += ARGMAX_ROWS) {
    int const rows = min(ARGMAX_ROWS, num_active_tokens - r0);
    for (int g = 0; g < rows; g++) {
      T const *row = input + (r0 + g) * ROW_STRIDE;
      float best = floor_val;
      int at = -1;
      for (int v0 = tidx; v0 < num_vecs; v0 += nthreads * ARGMAX_LOADS) {
        uint4 raw[ARGMAX_LOADS];
#pragma unroll
        for (int u = 0; u < ARGMAX_LOADS; u++) {
          int const v = v0 + u * nthreads;
          if (v < num_vecs) {
            raw[u] = reinterpret_cast<uint4 const *>(row)[v];
          }
        }
#pragma unroll
        for (int u = 0; u < ARGMAX_LOADS; u++) {
          int const v = v0 + u * nthreads;
          if (v < num_vecs) {
            if constexpr (std::is_same_v<T, bfloat16>) {
              // the vector's max by packed bf16 max; `at` keeps the vector,
              // resolved to its first maximum below
              __nv_bfloat162 const *h = reinterpret_cast<__nv_bfloat162 const *>(&raw[u]);
              __nv_bfloat162 const m2 = __hmax2(__hmax2(h[0], h[1]), __hmax2(h[2], h[3]));
              float const x = fmaxf(__low2float(m2), __high2float(m2));
              if (x > best) {
                best = x;
                at = v;
              }
            } else {
              T const *e = reinterpret_cast<T const *>(&raw[u]);
#pragma unroll
              for (int j = 0; j < VEC; j++) {
                float const x = float(e[j]);
                if (x > best) {
                  best = x;
                  at = v * VEC + j;
                }
              }
            }
          }
        }
      }
      if constexpr (std::is_same_v<T, bfloat16>) {
        if (at >= 0) { // the first element of the winning vector equal to its max
          uint4 const raw = reinterpret_cast<uint4 const *>(row)[at];
          T const *e = reinterpret_cast<T const *>(&raw);
          int j = VEC - 1;
#pragma unroll
          for (int k = VEC - 1; k >= 0; k--) {
            if (float(e[k]) == best) {
              j = k;
            }
          }
          best = float(e[j]);
          at = at * VEC + j;
        }
      }
      for (int i = num_vecs * VEC + tidx; i < valid_len; i += nthreads) {
        float const x = float(row[i]);
        if (x > best) {
          best = x;
          at = i;
        }
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset /= 2) {
        float const ov = __shfl_xor_sync(0xffffffff, best, offset);
        int const oi = __shfl_xor_sync(0xffffffff, at, offset);
        if (ov > best || (ov == best && oi < at)) {
          best = ov;
          at = oi;
        }
      }
      if (lane == 0) {
        warp_val[g * 32 + warp] = best;
        warp_idx[g * 32 + warp] = at;
      }
    }
    __syncthreads();
    for (int g = warp; g < rows; g += num_warps) {
      float best = lane < num_warps ? warp_val[g * 32 + lane] : floor_val;
      int at = lane < num_warps ? warp_idx[g * 32 + lane] : -1;
#pragma unroll
      for (int offset = 16; offset > 0; offset /= 2) {
        float const ov = __shfl_xor_sync(0xffffffff, best, offset);
        int const oi = __shfl_xor_sync(0xffffffff, at, offset);
        if (ov > best || (ov == best && oi < at)) {
          best = ov;
          at = oi;
        }
      }
      if (lane == 0) {
        output_val[(r0 + g) * NUM_PARTIAL_TASKS] = T(best);
        output_idx[(r0 + g) * NUM_PARTIAL_TASKS] = at;
      }
    }
    if (r0 + ARGMAX_ROWS < num_active_tokens) {
      __syncthreads();
    }
  }
}

template <typename T, int BATCH_SIZE, int CHUNK_SIZE, int NUM_PARTIAL_TASKS>
__device__ __forceinline__ void
    argmax_reduce_sm100_kernel(void const *__restrict__ input_val_ptr,
                               void const *__restrict__ input_idx_ptr,
                               void *__restrict__ final_output_ptr,
                               int num_active_tokens) {
  num_active_tokens = plan_rows<BATCH_SIZE>(num_active_tokens); // superinfer: common/plan_rows.cuh
  // int step,
  // long long *tokens) {
  T const *__restrict__ partial_vals = static_cast<T const *>(input_val_ptr);
  long long const *__restrict__ partial_idxs =
      static_cast<long long const *>(input_idx_ptr);
  long long *__restrict__ final_output =
      static_cast<long long *>(final_output_ptr);

  int tidx = threadIdx.x;
  if (tidx < NUM_THREADS) {
// TODO: try vectorize
#pragma unroll
    for (int batch_idx = 0; batch_idx < num_active_tokens; batch_idx++) {
      T local_max = T(-inf);
      // Pack (chunk_index, relative_index) into a single 64-bit integer
      long long local_packed_idx = -1;

#pragma unroll
      for (int i = tidx; i < NUM_PARTIAL_TASKS; i += NUM_THREADS) {
        T current_val = partial_vals[i + batch_idx * NUM_PARTIAL_TASKS];
        if (current_val > local_max) {
          local_max = current_val;
          // Higher 32 bits for chunk_index (i), lower 32 for relative_index
          local_packed_idx = ((long long)i << 32) |
                             partial_idxs[i + batch_idx * NUM_PARTIAL_TASKS];
        }
      }

      block_reduce_max_idx_sm100(local_max, local_packed_idx);

      if (tidx == 0) {
        if (local_packed_idx != -1) {
          long long winning_chunk_idx = local_packed_idx >> 32;
          long long winning_relative_idx = local_packed_idx & 0xFFFFFFFF;
          final_output[batch_idx] =
              winning_chunk_idx * CHUNK_SIZE + winning_relative_idx;
          // tokens[step + 1] = winning_chunk_idx * CHUNK_SIZE +
          // winning_relative_idx;
        } else {
          final_output[batch_idx] = -1;
          // tokens[step + 1] = -1;
        }
      }
    }
  }
}

} // namespace kernel
