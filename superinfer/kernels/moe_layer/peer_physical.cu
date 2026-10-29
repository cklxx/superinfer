// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include "peer_protocol.cuh"

#include <cooperative_groups.h>
#include <cuda_runtime.h>

using namespace superinfer::moe;

namespace {
constexpr int kThreads = 256;
struct PhysicalViews {
  PeerViews peers;
  uint64_t* armed[kMaxRanks];
  uint64_t* published[kMaxRanks];
  int* error[kMaxRanks];
};

enum class Wait { Reuse, Ready, Armed };

__device__ bool all_reached(uint64_t* const* flags, uint64_t epoch) {
  for (int peer = 0; peer < kMaxRanks; ++peer) {
    if (acquire_epoch(flags[peer]) < epoch) return false;
  }
  return true;
}

__device__ bool wait_for(const PhysicalViews& views, int rank, uint64_t epoch,
                         Wait kind, uint64_t timeout_ticks) {
  __shared__ int ok;
  if (threadIdx.x == 0) {
    uint64_t start = clock64();
    ok = 1;
    while (true) {
      bool done = kind == Wait::Reuse   ? can_reuse_slot(views.peers, epoch)
                  : kind == Wait::Ready ? tile_ready(views.peers, epoch, 0)
                                        : all_reached(views.armed, epoch);
      if (done) break;
      bool failed = false;
      for (int peer = 0; peer < kMaxRanks; ++peer) {
        cuda::atomic_ref<int, cuda::thread_scope_system> error(
            *views.error[peer]);
        failed |= error.load(cuda::memory_order_acquire) != 0;
      }
      if (failed || clock64() - start > timeout_ticks) {
        cuda::atomic_ref<int, cuda::thread_scope_system> error(
            *views.error[rank]);
        error.fetch_or(kind == Wait::Reuse ? 1 : 2, cuda::memory_order_release);
        ok = 0;
        break;
      }
      __nanosleep(128);
    }
  }
  __syncthreads();
  return ok;
}

// One producer CTA can run ahead while the consumer CTA still reads the old
// parity slot. Only the consumer owns payload reads and consumption
// publication.
__global__ void peer_physical(PhysicalViews views, int rank,
                              const __nv_bfloat16* input, __nv_bfloat16* output,
                              uint64_t* epochs, int steps, bool stress,
                              int suppress_ack_rank, uint64_t timeout_ticks) {
  auto grid = cooperative_groups::this_grid();
  uint64_t initial = *epochs;
  grid.sync();
  bool ok = true;
  if (blockIdx.x == 0) {
    for (int step = 0; step < steps && ok; ++step) {
      uint64_t epoch = initial + step + 1;
      ok = wait_for(views, rank, epoch, Wait::Reuse, timeout_ticks);
      if (!ok) break;
      for (int i = threadIdx.x; i < views.peers.elements; i += blockDim.x) {
        views.peers.payload[rank][(epoch & 1) * views.peers.elements + i] =
            input[size_t(step) * views.peers.elements + i];
      }
      publish_tile(views.peers, rank, epoch, 0);
      if (threadIdx.x == 0) release_epoch(views.published[rank], epoch);
      if (stress && step == 0)
        ok = wait_for(views, rank, epoch, Wait::Armed, timeout_ticks);
    }
  } else {
    const int reads = stress ? 1 : steps;
    for (int step = 0; step < reads && ok; ++step) {
      uint64_t epoch = initial + step + 1;
      ok = wait_for(views, rank, epoch, Wait::Ready, timeout_ticks);
      if (!ok) break;
      if (stress && threadIdx.x == 0) {
        release_epoch(views.armed[rank], epoch);
        uint64_t start = clock64();
        // The correct producer stalls at e+2. The skip-reuse mutant publishes
        // e+2 while these readers hold e, causing an actual payload mismatch.
        while (!all_reached(views.published, epoch + 2) &&
               clock64() - start < timeout_ticks / 10)
          __nanosleep(128);
      }
      __syncthreads();
      for (int i = threadIdx.x; i < views.peers.elements; i += blockDim.x) {
        output[size_t(step) * views.peers.elements + i] =
            reduce_element(views.peers, epoch, i);
      }
      __syncthreads();
      if (threadIdx.x == 0 && rank != suppress_ack_rank)
        publish_consumed(views.peers, rank, epoch);
      __syncthreads();
    }
  }
  grid.sync();
  if (blockIdx.x == 0 && threadIdx.x == 0) *epochs = initial + steps;
}
}  // namespace

extern "C" int check_peer_atomics(int device, int peer) {
  int supported = 0;
  cudaError_t status = cudaDeviceGetP2PAttribute(
      &supported, cudaDevP2PAttrNativeAtomicSupported, device, peer);
  if (status != cudaSuccess) return -static_cast<int>(status);
  return supported;
}

extern "C" int launch_peer_physical(void* input, void* output, void** bases,
                                    void* epochs, int rank, int elements,
                                    int steps, int stress,
                                    int suppress_ack_rank,
                                    uint64_t timeout_ticks, void* stream) {
  if (rank < 0 || rank >= kMaxRanks || elements < 1 || steps < 1 ||
      (stress && steps != 3))
    return cudaErrorInvalidValue;
  int device, resident;
  cudaDeviceProp prop;
  cudaError_t status = cudaGetDevice(&device);
  if (status != cudaSuccess) return status;
  status = cudaGetDeviceProperties(&prop, device);
  if (status != cudaSuccess) return status;
  if (!prop.cooperativeLaunch) return cudaErrorNotSupported;
  status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &resident, peer_physical, kThreads, 0);
  if (status != cudaSuccess) return status;
  if (resident * prop.multiProcessorCount < 2)
    return cudaErrorCooperativeLaunchTooLarge;
  PhysicalViews views{};
  views.peers.ranks = kMaxRanks;
  views.peers.elements = elements;
  views.peers.tiles = 1;
  size_t metadata =
      (size_t(2) * elements * sizeof(__nv_bfloat16) + 7) & ~size_t(7);
  for (int peer = 0; peer < kMaxRanks; ++peer) {
    auto* flags =
        reinterpret_cast<uint64_t*>(static_cast<char*>(bases[peer]) + metadata);
    views.peers.payload[peer] = static_cast<__nv_bfloat16*>(bases[peer]);
    views.peers.ready[peer] = flags;
    views.peers.consumed[peer] = flags + 2;
    views.armed[peer] = flags + 3;
    views.published[peer] = flags + 4;
    views.error[peer] = reinterpret_cast<int*>(flags + 5);
  }
  bool stress_mode = stress;
  void* args[] = {&views,        &rank,  &input,       &output,
                  &epochs,       &steps, &stress_mode, &suppress_ack_rank,
                  &timeout_ticks};
  return cudaLaunchCooperativeKernel(reinterpret_cast<void*>(peer_physical), 2,
                                     kThreads, args, 0,
                                     static_cast<cudaStream_t>(stream));
}
