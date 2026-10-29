// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include "peer_protocol.cuh"

#include <cooperative_groups.h>
#include <cuda_runtime.h>

using namespace superinfer::moe;

namespace {
constexpr int kThreads = 256;
// Per block and epoch: clock64 at start, after the wait, after copy/reduce,
// after publish/ack, then the wait's poll count. Null disables stamping.
constexpr int kStamps = 5;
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
                         Wait kind, uint64_t timeout_ticks,
                         uint64_t* polls = nullptr) {
  __shared__ int ok;
  if (threadIdx.x == 0) {
    uint64_t start = clock64();
    uint64_t count = 0;
    ok = 1;
    while (true) {
      ++count;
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
    if (polls) *polls = count;
  }
  __syncthreads();
  return ok;
}

__device__ inline uint64_t* stamp_row(uint64_t* stamps, int steps, int step) {
  return stamps ? stamps + (size_t(blockIdx.x) * steps + step) * kStamps
                : nullptr;
}

__device__ inline void stamp(uint64_t* row, int slot) {
  if (row && threadIdx.x == 0) row[slot] = clock64();
}

__device__ inline uint64_t globaltimer() {
  uint64_t t;
  asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t));
  return t;
}

// One producer CTA can run ahead while the consumer CTA still reads the old
// parity slot. Only the consumer owns payload reads and consumption
// publication.
__global__ void peer_physical(PhysicalViews views, int rank,
                              const __nv_bfloat16* input, __nv_bfloat16* output,
                              uint64_t* epochs, int steps, bool stress,
                              int suppress_ack_rank, uint64_t timeout_ticks,
                              uint64_t* stamps) {
  auto grid = cooperative_groups::this_grid();
  uint64_t initial = *epochs;
  // Tail per block: clock64 and globaltimer at start and end, for calibration.
  uint64_t* tail =
      stamps ? stamps + size_t(2) * steps * kStamps + blockIdx.x * 4 : nullptr;
  grid.sync();
  if (tail && threadIdx.x == 0) {
    tail[0] = clock64();
    tail[1] = globaltimer();
  }
  bool ok = true;
  if (blockIdx.x == 0) {
    for (int step = 0; step < steps && ok; ++step) {
      uint64_t epoch = initial + step + 1;
      uint64_t* row = stamp_row(stamps, steps, step);
      stamp(row, 0);
      ok = wait_for(views, rank, epoch, Wait::Reuse, timeout_ticks,
                    row ? row + 4 : nullptr);
      stamp(row, 1);
      if (!ok) break;
      for (int i = threadIdx.x; i < views.peers.elements; i += blockDim.x) {
        views.peers.payload[rank][(epoch & 1) * views.peers.elements + i] =
            input[size_t(step) * views.peers.elements + i];
      }
      if (stamps) __syncthreads();
      stamp(row, 2);
      publish_tile(views.peers, rank, epoch, 0);
      if (threadIdx.x == 0) release_epoch(views.published[rank], epoch);
      stamp(row, 3);
      if (stress && step == 0)
        ok = wait_for(views, rank, epoch, Wait::Armed, timeout_ticks);
    }
  } else {
    const int reads = stress ? 1 : steps;
    for (int step = 0; step < reads && ok; ++step) {
      uint64_t epoch = initial + step + 1;
      uint64_t* row = stamp_row(stamps, steps, step);
      stamp(row, 0);
      ok = wait_for(views, rank, epoch, Wait::Ready, timeout_ticks,
                    row ? row + 4 : nullptr);
      stamp(row, 1);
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
      stamp(row, 2);
      if (threadIdx.x == 0 && rank != suppress_ack_rank)
        publish_consumed(views.peers, rank, epoch);
      __syncthreads();
      stamp(row, 3);
    }
  }
  if (tail && threadIdx.x == 0) {
    tail[2] = clock64();
    tail[3] = globaltimer();
  }
  grid.sync();
  if (blockIdx.x == 0 && threadIdx.x == 0) *epochs = initial + steps;
}
// One thread times `iters` dependent 2-byte strong loads, acquire 64-bit loads
// and system fences against one arena: out = {ticks x3, sink, globaltimer
// ns over all three, clock64 ticks over all three}.
__global__ void peer_probe(const uint16_t* payload, uint64_t* flag, int iters,
                           uint64_t* out) {
  uint64_t sink = 0;
  uint64_t g0 = globaltimer();
  uint64_t t0 = clock64();
  for (int i = 0; i < iters; ++i) {
    const volatile uint16_t* p = payload + (sink & 1);
    sink += *p;
  }
  uint64_t t1 = clock64();
  for (int i = 0; i < iters; ++i) sink += acquire_epoch(flag);
  uint64_t t2 = clock64();
  for (int i = 0; i < iters; ++i) __threadfence_system();
  uint64_t t3 = clock64();
  uint64_t g1 = globaltimer();
  out[0] = t1 - t0;
  out[1] = t2 - t1;
  out[2] = t3 - t2;
  out[3] = sink;
  out[4] = g1 - g0;
  out[5] = t3 - t0;
}
}  // namespace

extern "C" int launch_peer_probe(void* base, int elements, int iters, void* out,
                                 void* stream) {
  size_t metadata =
      (size_t(2) * elements * sizeof(__nv_bfloat16) + 7) & ~size_t(7);
  auto* flags =
      reinterpret_cast<uint64_t*>(static_cast<char*>(base) + metadata);
  peer_probe<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(base), flags + 2, iters,
      static_cast<uint64_t*>(out));
  return cudaGetLastError();
}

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
                                    uint64_t timeout_ticks, void* stamps,
                                    void* stream) {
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
  void* args[] = {&views,         &rank,  &input,       &output,
                  &epochs,        &steps, &stress_mode, &suppress_ack_rank,
                  &timeout_ticks, &stamps};
  return cudaLaunchCooperativeKernel(reinterpret_cast<void*>(peer_physical), 2,
                                     kThreads, args, 0,
                                     static_cast<cudaStream_t>(stream));
}
