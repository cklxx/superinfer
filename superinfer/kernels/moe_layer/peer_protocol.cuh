// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <cuda/atomic>
#include <cuda_bf16.h>
#include <stdint.h>

namespace superinfer::moe {

constexpr int kMaxRanks = 4;

// Pointers must remain valid for the graph lifetime. The host owns allocation,
// peer accessibility and native system-atomic capability checks.
struct PeerViews {
  __nv_bfloat16* payload[kMaxRanks];  // Each peer: [2, elements].
  uint64_t* ready[kMaxRanks];         // Each peer: [2, tiles].
  uint64_t* consumed[kMaxRanks];      // Each peer: one epoch, initially zero.
  int ranks;
  int elements;
  int tiles;
};

__device__ inline uint64_t acquire_epoch(uint64_t* address) {
  cuda::atomic_ref<uint64_t, cuda::thread_scope_system> flag(*address);
  return flag.load(cuda::memory_order_acquire);
}

__device__ inline void release_epoch(uint64_t* address, uint64_t epoch) {
  cuda::atomic_ref<uint64_t, cuda::thread_scope_system> flag(*address);
  flag.store(epoch, cuda::memory_order_release);
}

// Called by the wrapper before any CTA overwrites this rank's parity slot.
__device__ inline bool can_reuse_slot(const PeerViews& peers, uint64_t epoch) {
  if (epoch <= 2) return true;
  for (int peer = 0; peer < peers.ranks; ++peer) {
    if (acquire_epoch(peers.consumed[peer]) < epoch - 2) return false;
  }
  return true;
}

__device__ inline bool tile_ready(const PeerViews& peers, uint64_t epoch,
                                  int tile) {
  int slot = epoch & 1;
  for (int peer = 0; peer < peers.ranks; ++peer) {
    if (acquire_epoch(peers.ready[peer] + slot * peers.tiles + tile) != epoch)
      return false;
  }
  return true;
}

// All payload-writing threads in the owning CTA must participate. A leader's
// release alone does not publish writes performed by the other threads.
__device__ inline void publish_tile(const PeerViews& peers, int rank,
                                    uint64_t epoch, int tile) {
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    release_epoch(peers.ready[rank] + (epoch & 1) * peers.tiles + tile, epoch);
  }
  __syncthreads();
}

// Caller must acquire every peer's tile tag before any reader enters here.
__device__ inline __nv_bfloat16 reduce_element(const PeerViews& peers,
                                               uint64_t epoch, int element) {
  float value = 0.0f;
  for (int peer = 0; peer < peers.ranks; ++peer) {
    const volatile uint16_t* source =
        reinterpret_cast<const volatile uint16_t*>(
            peers.payload[peer] + (epoch & 1) * peers.elements + element);
    value = __fadd_rn(value, __bfloat162float(__ushort_as_bfloat16(*source)));
  }
  return __float2bfloat16_rn(value);
}

// Synchronize all payload-reading CTAs before one thread publishes this ack.
// The persistent wrapper uses grid-sync; a block barrier suffices only when
// exactly one CTA reads peer payloads for the rank.
__device__ inline void publish_consumed(const PeerViews& peers, int rank,
                                        uint64_t epoch) {
  release_epoch(peers.consumed[rank], epoch);
}

}  // namespace superinfer::moe
