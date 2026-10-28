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
#include "tasks/hopper/v41_hc_hopper.cuh"

#ifdef USE_NVSHMEM
#include <nvshmem.h>
#include <nvshmemx.h>
#endif

// MPK_AR_STAMP(phase): a timing hook at the oneshot's phase boundaries, empty unless a harness defines it
// (ar_device_harness.cu): 0 the task's entry, 1 packed, 2 thread 0's warp issued its put, 3 thread 0 saw every
// peer's signal, 4 the signal reset and the block synced, 5 summed (and the hc_post tail run).
#ifndef MPK_AR_STAMP
#define MPK_AR_STAMP(phase)
#endif

namespace kernel {

// superinfer patch 0048: the tail of nvshmem_oneshot_argmax_step (below),
// on the exchanged buffer: what argmax_unpack, argmax_reduce and a DSpark
// Markov step's next embed did. Every candidate is read from its own rank's
// slot (the slot sum the allreduce would store: the other ranks add +0); the
// token is the first of the largest values in slot order (argmax_reduce: a
// strict > per candidate from its -inf, which is -5e4, an exact tie to the
// lower candidate), chunk * CHUNK + its rank-local index, -1 if none beats
// that start; with EMBED, that token's row
// of the embed table (zeros for -1, as embedding_kernel_hopper). Warp 0 runs
// it; no NVSHMEM, so a one-card harness can check it. A slot row is
// WORLD * TASKS candidates (argmax_pack's, the rank's in slot RANK), or the
// rank's TASKS alone (0050's head, v41_linear_bf16_argmax_hopper_impl).
template <typename T, int BATCH_SIZE, int OUTPUT_SIZE, int WORLD, int TASKS, int CHUNK, int DIM, bool EMBED>
__device__ __forceinline__ void v41_argmax_step_tail(T const *buffer,
                                                     T const *table,
                                                     long long *token,
                                                     T *e,
                                                     int rows) {
  constexpr int SLOT = BATCH_SIZE * OUTPUT_SIZE, LANES = 8, CANDIDATES = WORLD * TASKS;
  constexpr bool ALL = OUTPUT_SIZE == CANDIDATES * LANES; // else the rank's own candidates only
  static_assert(ALL || OUTPUT_SIZE == TASKS * LANES, "the slots of argmax_pack or 0050's head");
  if (threadIdx.x >= 32) {
    return;
  }
  int const lane = threadIdx.x;
  for (int b = 0; b < rows; b++) {
    T best = T(-inf); // argmax_reduce's start (common/worker_config.h: inf is 5e4)
    int at = -1;
    long long rel = 0;
    for (int c = lane; c < CANDIDATES; c += 32) {
      T const *lanes = buffer + (c / TASKS) * SLOT + b * OUTPUT_SIZE + (ALL ? c : c % TASKS) * LANES;
      uint32_t bits = 0, id = 0;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        bits |= static_cast<uint32_t>(static_cast<float>(lanes[j])) << (8 * j);
        id |= static_cast<uint32_t>(static_cast<float>(lanes[4 + j])) << (8 * j);
      }
      T const v = T(__uint_as_float(bits));
      if (v > best) {
        best = v, at = c, rel = id;
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o /= 2) {
      T const ov = __shfl_xor_sync(0xffffffff, best, o);
      int const oat = __shfl_xor_sync(0xffffffff, at, o);
      long long const orel = __shfl_xor_sync(0xffffffff, rel, o);
      if (oat != -1 && (at == -1 || ov > best || (ov == best && oat < at))) {
        best = ov, at = oat, rel = orel;
      }
    }
    long long const t = at == -1 ? -1 : static_cast<long long>(at) * CHUNK + rel;
    if (lane == 0) {
      token[b] = t;
    }
    if constexpr (EMBED) {
      for (int i = lane; i < DIM; i += 32) {
        e[b * DIM + i] = t >= 0 ? table[t * DIM + i] : T(0.0f);
      }
    }
  }
}

// superinfer patch 0054: the target lm_head's argmax lanes (v41_tile_argmax.cuh: the first 8 columns of each
// swapAB task's slice of a logits row, TASKS tasks of CHUNK columns) gathered into the compact slot row 0050's
// head writes, the front of nvshmem_oneshot_argmax_lanes_step below. No NVSHMEM, so a one-card harness can check
// it.
template <typename T, int TASKS, int CHUNK, int STRIDE>
__device__ __forceinline__ void v41_argmax_lanes_gather(T const *logits, T *slots, int rows) {
  constexpr int ROW = TASKS * 8;
  for (int i = threadIdx.x; i < rows * ROW; i += blockDim.x) {
    int const b = i / ROW, t = (i % ROW) / 8, j = i % 8;
    slots[i] = logits[b * STRIDE + t * CHUNK + j];
  }
}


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

// superinfer patch 0056 (wire.py MPK_AR_LL, -DMPK_AR_LL): the exchange as
// NCCL's low-latency (LL) protocol instead of put, fence and signal. Each value
// goes to every peer as one 64-bit store of {its bits, the pass's epoch << 32}
// into the peer's LL words (after the tile's 32 trailing T: [WORLD * SLOT]
// uint64, slot RANK this rank's), and a reader spins on its own words until
// their epoch is the pass's, then copies the value into the slot the sums read:
// a 64-bit store lands whole, so no fence, no signal and no reset. The epoch is
// the tile's pass count, kept in its trailing word (the signal's) and the same
// on every rank: every rank runs every pass of the tile. A peer's next store
// into a word comes one pass later, after it has used this rank's later
// partials (the reset argument above), so after this pass has read the word.
// The buffer is zeroed at allocation (patch 0030's runtime.cc), so the first
// pass's epoch is 1. The sums are unchanged: the same slots, in rank order.
__device__ __forceinline__ unsigned long long
    oneshot_ld_relaxed_sys_u64(unsigned long long const *p) {
  unsigned long long v;
  asm volatile("ld.relaxed.sys.global.u64 %0, [%1];"
               : "=l"(v)
               : "l"(p)
               : "memory");
  return v;
}

__device__ __forceinline__ void oneshot_st_relaxed_sys_u64(unsigned long long *p,
                                                           unsigned long long v) {
  asm volatile("st.relaxed.sys.global.u64 [%0], %1;" : : "l"(p), "l"(v) : "memory");
}

// The exchange: pack, put to every peer with a signal, wait for theirs, reset
// the signal (with MPK_AR_LL, the LL exchange above). n: the values of the
// tile's rows this pass covers.
template <typename T,
          int BATCH_SIZE,
          int OUTPUT_SIZE,
          int OUTPUT_STRIDE,
          int WORLD,
          int RANK>
__device__ __forceinline__ void nvshmem_oneshot_exchange(T const *in,
                                                         T *buffer,
                                                         int n) {
  static_assert(WORLD >= 2 && 0 <= RANK && RANK < WORLD, "rank outside the world");
  static_assert(sizeof(T) == 2, "bf16 partials");
  constexpr int SLOT = BATCH_SIZE * OUTPUT_SIZE;
  unsigned long long *signal =
      reinterpret_cast<unsigned long long *>(buffer + WORLD * SLOT);
  T *mine = buffer + RANK * SLOT;
#ifdef MPK_AR_LL
  static_assert(SLOT % 4 == 0, "the LL words start 8-byte aligned");
  unsigned long long *ll = reinterpret_cast<unsigned long long *>(buffer + WORLD * SLOT + 32);
  unsigned long long *peer[WORLD - 1];
#pragma unroll
  for (int j = 0; j < WORLD - 1; j++) {
    peer[j] = static_cast<unsigned long long *>(nvshmem_ptr(ll + RANK * SLOT, j < RANK ? j : j + 1));
  }
  unsigned long long const epoch =
      (*reinterpret_cast<unsigned long long volatile *>(signal) + 1) & 0xffffffffull;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    T const v = in[(i / OUTPUT_SIZE) * OUTPUT_STRIDE + i % OUTPUT_SIZE];
    mine[i] = v;
    unsigned long long const word =
        (epoch << 32) | *reinterpret_cast<unsigned short const *>(&v);
#pragma unroll
    for (int j = 0; j < WORLD - 1; j++) {
      oneshot_st_relaxed_sys_u64(peer[j] + i, word);
    }
  }
  MPK_AR_STAMP(1);
  MPK_AR_STAMP(2);
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
#pragma unroll
    for (int p = 0; p < WORLD; p++) {
      if (p != RANK) {
        unsigned long long w;
        do {
          w = oneshot_ld_relaxed_sys_u64(ll + p * SLOT + i);
        } while ((w >> 32) != epoch);
        unsigned short const bits = static_cast<unsigned short>(w);
        buffer[p * SLOT + i] = *reinterpret_cast<T const *>(&bits);
      }
    }
  }
  MPK_AR_STAMP(3);
  __syncthreads();
  if (threadIdx.x == 0) {
    *signal = epoch;  // every thread read the old epoch before the sync
  }
  MPK_AR_STAMP(4);
#else
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    mine[i] = in[(i / OUTPUT_SIZE) * OUTPUT_STRIDE + i % OUTPUT_SIZE];
  }
  __syncthreads();
  MPK_AR_STAMP(1);
  for (int j = threadIdx.x / 32; j < WORLD - 1; j += blockDim.x / 32) {
    nvshmemx_putmem_signal_nbi_warp(mine,
                                    mine,
                                    n * sizeof(T),
                                    reinterpret_cast<uint64_t *>(signal),
                                    1,
                                    NVSHMEM_SIGNAL_ADD,
                                    j < RANK ? j : j + 1);
  }
  MPK_AR_STAMP(2);
  if (threadIdx.x == 0) {
    while (oneshot_ld_acquire_sys_u64(signal) < WORLD - 1) {
      __nanosleep(10);
    }
    MPK_AR_STAMP(3);
    *signal = 0;
    __threadfence();
  }
  __syncthreads();
  MPK_AR_STAMP(4);
#endif
}

template <typename T,
          int BATCH_SIZE,
          int OUTPUT_SIZE,
          int OUTPUT_STRIDE,
          int WORLD,
          int RANK,
          bool CAP = false>
__device__ __forceinline__ void nvshmem_oneshot_allreduce(void const *input_ptr,
                                                          void *buffer_ptr,
                                                          void *output_ptr,
                                                          int active_tokens,
                                                          int const *cap_rows = nullptr) {
  MPK_AR_STAMP(0);
  constexpr int SLOT = BATCH_SIZE * OUTPUT_SIZE;
  T *buffer = static_cast<T *>(buffer_ptr);
  T *out = static_cast<T *>(output_ptr);
  // CAP (patch 0051): the confidence cap verified fewer rows than the plan, and cap_rows[0] is that count, written
  // by the cap task the previous launch (rank 0's, so the same on every rank). Only a wide plan reads it, and only
  // when it is set: 0 means no cap yet, so the first launch exchanges everything. The cap never raises the rows: a
  // pass clamped near max_seq_length feeds fewer tokens than the cap kept, and the min takes those. A narrow plan is
  // a fixed-row module (plan_rows: BATCH_SIZE below MPK_MAX_NUM_BATCHED_TOKENS), and reading the pass count there is
  // the row mismatch that hung run 3's DSpark. Without CAP, plan_rows decides, as before.
  int const capped = (CAP && cap_rows != nullptr) ? cap_rows[0] : 0;
  int const rows = (capped > 0 && plan_takes_pass_rows<BATCH_SIZE>())
                       ? min(capped, plan_rows<BATCH_SIZE>(active_tokens))
                       : plan_rows<BATCH_SIZE>(active_tokens);
  int const n = rows * OUTPUT_SIZE;
  nvshmem_oneshot_exchange<T, BATCH_SIZE, OUTPUT_SIZE, OUTPUT_STRIDE, WORLD, RANK>(
      static_cast<T const *>(input_ptr), buffer, n);
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    float sum = 0.0f;
#pragma unroll
    for (int p = 0; p < WORLD; p++) {
      sum += float(buffer[p * SLOT + i]);
    }
    out[(i / OUTPUT_SIZE) * OUTPUT_STRIDE + i % OUTPUT_SIZE] = T(sum);
  }
  MPK_AR_STAMP(5);
}

// superinfer patch 0044 (wire.py MPK_HC_AR_POST): the oneshot allreduce of the
// x an hc_post reads, with that hc_post and the next site's pre_apply run on
// each column this tile sums (v41_hc_post_pre_apply_col): no x is stored, the
// tile writes its columns of trunk' and of the pre_apply's x (y; its rmsnorm,
// if any, is the next task, v41_hc_norm_hopper_impl). trunk and trunk_out:
// this tile's columns of the [BATCH_SIZE * HC, HIDDEN] trunk view, row stride
// HIDDEN; y: of [BATCH_SIZE, HIDDEN]; post, pre [BATCH_SIZE, HC] and comb
// [BATCH_SIZE, HC * HC] fp32 whole. post_rows: the hc tasks' row bound (patch
// 0019), at most the pass's rows. Each thread loads the trunk of its first
// column before the wait.
template <typename T,
          int BATCH_SIZE,
          int OUTPUT_SIZE,
          int OUTPUT_STRIDE,
          int WORLD,
          int RANK,
          int HC,
          int HIDDEN,
          bool CAP = false>
__device__ __forceinline__ void
    nvshmem_oneshot_allreduce_hc_post(void const *input_ptr,
                                      void *buffer_ptr,
                                      void const *trunk_ptr,
                                      void const *post_ptr,
                                      void const *comb_ptr,
                                      void const *pre_ptr,
                                      void *trunk_out_ptr,
                                      void *y_ptr,
                                      int active_tokens,
                                      int post_rows,
                                      int const *cap_rows = nullptr) {
  MPK_AR_STAMP(0);
  constexpr int SLOT = BATCH_SIZE * OUTPUT_SIZE;
  T *buffer = static_cast<T *>(buffer_ptr);
  T const *trunk = static_cast<T const *>(trunk_ptr);
  float const *post = static_cast<float const *>(post_ptr);
  float const *comb = static_cast<float const *>(comb_ptr);
  float const *pre = static_cast<float const *>(pre_ptr);
  T *trunk_out = static_cast<T *>(trunk_out_ptr);
  T *y = static_cast<T *>(y_ptr);
  // CAP as in nvshmem_oneshot_allreduce: cap_rows[0] bounds the tail of a wide plan, only when it is set, and never
  // above the pass's rows.
  int const capped = (CAP && cap_rows != nullptr) ? cap_rows[0] : 0;
  int const rows = (capped > 0 && plan_takes_pass_rows<BATCH_SIZE>())
                       ? min(capped, plan_rows<BATCH_SIZE>(active_tokens))
                       : plan_rows<BATCH_SIZE>(active_tokens);
  int const n = rows * OUTPUT_SIZE;
  int const m = min(n, post_rows * OUTPUT_SIZE);
  float first[HC];
  if (threadIdx.x < m) {
    int const b = threadIdx.x / OUTPUT_SIZE, c = threadIdx.x % OUTPUT_SIZE;
#pragma unroll
    for (int s = 0; s < HC; s++) {
      first[s] = static_cast<float>(trunk[(b * HC + s) * HIDDEN + c]);
    }
  }
  nvshmem_oneshot_exchange<T, BATCH_SIZE, OUTPUT_SIZE, OUTPUT_STRIDE, WORLD, RANK>(
      static_cast<T const *>(input_ptr), buffer, n);
  for (int i = threadIdx.x; i < m; i += blockDim.x) {
    float sum = 0.0f;
#pragma unroll
    for (int p = 0; p < WORLD; p++) {
      sum += float(buffer[p * SLOT + i]);
    }
    int const b = i / OUTPUT_SIZE, c = i % OUTPUT_SIZE;
    float tv[HC];
#pragma unroll
    for (int s = 0; s < HC; s++) {
      tv[s] = i == threadIdx.x ? first[s]
                               : static_cast<float>(trunk[(b * HC + s) * HIDDEN + c]);
    }
    // x as the allreduce would have stored it, then the hc_post's reading of it
    v41_hc_post_pre_apply_col<T, HC>(static_cast<float>(T(sum)), tv, post, comb, pre, b,
                                     trunk_out + (b * HC) * HIDDEN + c, HIDDEN,
                                     y + b * HIDDEN + c);
  }
  MPK_AR_STAMP(5);
}

// superinfer patch 0048 (wire.py MPK_MARKOV_FUSED): a DSpark Markov step's
// argmax slots (v41_argmax_slots_hopper.cuh's pack: rank r's TASKS candidates
// as 8 byte lanes each in slot r of WORLD, +0 elsewhere) exchanged as the
// oneshot allreduce exchanges a partial, then v41_argmax_step_tail: the
// unpack, argmax_reduce and the next step's markov embed, bit for bit.
template <typename T,
          int BATCH_SIZE,
          int OUTPUT_SIZE,
          int OUTPUT_STRIDE,
          int WORLD,
          int RANK,
          int TASKS,
          int CHUNK,
          int DIM,
          bool EMBED>
__device__ __forceinline__ void
    nvshmem_oneshot_argmax_step(void const *slots_ptr,
                                void *buffer_ptr,
                                void const *table_ptr,
                                void *token_ptr,
                                void *e_ptr,
                                int active_tokens) {
  T *buffer = static_cast<T *>(buffer_ptr);
  int const rows = plan_rows<BATCH_SIZE>(active_tokens);
  nvshmem_oneshot_exchange<T, BATCH_SIZE, OUTPUT_SIZE, OUTPUT_STRIDE, WORLD, RANK>(
      static_cast<T const *>(slots_ptr), buffer, rows * OUTPUT_SIZE);
  v41_argmax_step_tail<T, BATCH_SIZE, OUTPUT_SIZE, WORLD, TASKS, CHUNK, DIM, EMBED>(
      buffer, static_cast<T const *>(table_ptr), static_cast<long long *>(token_ptr), static_cast<T *>(e_ptr),
      rows);
}

// superinfer patch 0054 (wire.py MPK_TARGET_ARGMAX_FUSED): a target lm_head
// argmax's partial, argmax_pack, argmax_allreduce, argmax_unpack and
// argmax_reduce as one task after the lm_head's swapAB tasks wrote their
// candidates' lanes into the logits (linear_swapAB_kernel_hopper Argmax):
// the lanes gathered into `slots` (a scratch row of TASKS * 8), then
// exchanged and tailed exactly as 0048's step on 0050's compact slots,
// writing the reduce's token. The slots pointer stands in for the step's
// table and embedding row: with EMBED false the tail reads and writes neither.
template <typename T, int BATCH_SIZE, int TASKS, int CHUNK, int STRIDE, int WORLD, int RANK>
__device__ __forceinline__ void nvshmem_oneshot_argmax_lanes_step(void const *logits_ptr,
                                                                  void *slots_ptr,
                                                                  void *buffer_ptr,
                                                                  void *token_ptr,
                                                                  int active_tokens) {
  v41_argmax_lanes_gather<T, TASKS, CHUNK, STRIDE>(static_cast<T const *>(logits_ptr), static_cast<T *>(slots_ptr),
                                                   plan_rows<BATCH_SIZE>(active_tokens));
  __syncthreads(); // the exchange copies the slots with other threads than wrote them
  nvshmem_oneshot_argmax_step<T, BATCH_SIZE, TASKS * 8, TASKS * 8, WORLD, RANK, TASKS, CHUNK, 1, false>(
      slots_ptr, buffer_ptr, slots_ptr, token_ptr, slots_ptr, active_tokens);
}

#endif // USE_NVSHMEM

} // namespace kernel