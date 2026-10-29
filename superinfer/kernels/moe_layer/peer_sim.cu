// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include "peer_protocol.cuh"

#include <cuda_runtime.h>

using superinfer::moe::PeerViews;
using namespace superinfer::moe;

namespace {
constexpr int kThreads = 256;

// One CTA is one simulated rank. Cooperative launch guarantees all rank CTAs
// can progress; this is not a multi-GPU memory-visibility test.
__device__ bool wait_for_peers(const PeerViews& peers, uint64_t epoch, int tile,
                               int* error, uint64_t timeout_ticks) {
  __shared__ int ok;
  if (threadIdx.x == 0) {
    uint64_t start = clock64();
    ok = 1;
    while (!(tile < 0 ? can_reuse_slot(peers, epoch)
                      : tile_ready(peers, epoch, tile))) {
      if (atomicAdd(error, 0) != 0 || clock64() - start > timeout_ticks) {
        atomicCAS(error, 0, tile < 0 ? 1 : 2);
        ok = 0;
        break;
      }
      __nanosleep(128);
    }
  }
  __syncthreads();
  return ok;
}

__global__ void peer_sim(PeerViews peers, const __nv_bfloat16* inputs,
                         __nv_bfloat16* outputs, uint64_t* epochs, int* error,
                         int steps, uint64_t delay_ticks,
                         uint64_t timeout_ticks, int suppress_ack_rank) {
  const int rank = blockIdx.x;
  __shared__ uint64_t epoch;
  if (threadIdx.x == 0) epoch = epochs[rank];
  __syncthreads();
  for (int step = 0; step < steps; ++step) {
    if (threadIdx.x == 0) ++epoch;
    __syncthreads();
    if (!wait_for_peers(peers, epoch, -1, error, timeout_ticks)) return;
    if (threadIdx.x == 0 && rank == step % peers.ranks) {
      uint64_t start = clock64();
      while (clock64() - start < delay_ticks) __nanosleep(128);
    }
    __syncthreads();
    const size_t base = (size_t(step) * peers.ranks + rank) * peers.elements;
    for (int tile = 0; tile < peers.tiles; ++tile) {
      int element = tile * kThreads + threadIdx.x;
      if (element < peers.elements) {
        peers.payload[rank][(epoch & 1) * peers.elements + element] =
            inputs[base + element];
      }
      publish_tile(peers, rank, epoch, tile);
      if (!wait_for_peers(peers, epoch, tile, error, timeout_ticks)) return;
      if (element < peers.elements) {
        outputs[base + element] = reduce_element(peers, epoch, element);
      }
      __syncthreads();
    }
    // This simulator has exactly one CTA per rank; the real wrapper needs a
    // cooperative grid barrier here before its designated publisher runs.
    if (threadIdx.x == 0) {
      if (rank != suppress_ack_rank) publish_consumed(peers, rank, epoch);
      epochs[rank] = epoch;
    }
    __syncthreads();
  }
}
}  // namespace

extern "C" int launch_peer_sim(void* input, void* output, void* payload,
                               void* ready, void* consumed, void* epochs,
                               void* error, int ranks, int elements, int steps,
                               uint64_t delay_ticks, uint64_t timeout_ticks,
                               int suppress_ack_rank, void* stream) {
  if (ranks < 2 || ranks > kMaxRanks || elements < 1 || steps < 1)
    return cudaErrorInvalidValue;
  int device;
  cudaError_t status = cudaGetDevice(&device);
  if (status != cudaSuccess) return status;
  cudaDeviceProp prop;
  status = cudaGetDeviceProperties(&prop, device);
  if (status != cudaSuccess) return status;
  if (!prop.cooperativeLaunch) return cudaErrorNotSupported;
  int resident;
  status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, peer_sim,
                                                         kThreads, 0);
  if (status != cudaSuccess) return status;
  if (ranks > resident * prop.multiProcessorCount)
    return cudaErrorCooperativeLaunchTooLarge;
  PeerViews peers{};
  peers.ranks = ranks;
  peers.elements = elements;
  peers.tiles = (elements + kThreads - 1) / kThreads;
  for (int rank = 0; rank < ranks; ++rank) {
    peers.payload[rank] =
        static_cast<__nv_bfloat16*>(payload) + size_t(rank) * 2 * elements;
    peers.ready[rank] = static_cast<uint64_t*>(ready) + rank * 2 * peers.tiles;
    peers.consumed[rank] = static_cast<uint64_t*>(consumed) + rank;
  }
  void* arguments[] = {&peers,       &input,         &output,
                       &epochs,      &error,         &steps,
                       &delay_ticks, &timeout_ticks, &suppress_ack_rank};
  return cudaLaunchCooperativeKernel(reinterpret_cast<void*>(peer_sim), ranks,
                                     kThreads, arguments, 0,
                                     static_cast<cudaStream_t>(stream));
}
