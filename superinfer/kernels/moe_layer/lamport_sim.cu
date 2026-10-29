// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Single-GPU simulation of the push / data-as-flag cross-GPU sum (FlashInfer
// MNNVL one-shot style) with several epochs per launch. Each simulated rank is
// its own cooperative launch; one unicast store per rank stands in for the
// multicast store.
#include <cooperative_groups.h>
#include <cuda/atomic>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
constexpr int kRanks = 4;
constexpr int kBuffers = 3;
constexpr int kPollers = 2;  // CTAs that push and poll; one more clears.
constexpr int kCtas = kPollers + 1;
constexpr int kThreads = 512;
constexpr int kMaxPending = 32;
constexpr uint32_t kSentinel = 0x8000;  // BF16 -0.0.

struct Views {
  uint4* lamport[kRanks];  // Each rank: [3 buffers][4 sources][capacity].
  int capacity;            // 16-byte chunks (8 BF16) per source slot.
};

__device__ uint4* slot(const Views& v, int owner, uint64_t epoch, int source) {
  return v.lamport[owner] +
         ((epoch % kBuffers) * kRanks + source) * size_t(v.capacity);
}

__device__ bool has_sentinel(uint32_t w) {
  return (w & 0xffff) == kSentinel || (w >> 16) == kSentinel;
}

// -0.0 becomes +0.0. The FP32 sum starts at +0.0, so this cannot change it.
__device__ uint4 sanitize(uint4 x) {
  uint32_t* w = reinterpret_cast<uint32_t*>(&x);
  for (int i = 0; i < 4; ++i) {
    if ((w[i] & 0xffff) == kSentinel) w[i] &= 0xffff0000u;
    if ((w[i] >> 16) == kSentinel) w[i] &= 0x0000ffffu;
  }
  return x;
}

__device__ uint4 load_volatile(const uint4* p) {
  uint4 x;
  asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w)
               : "l"(p));
  return x;
}

__device__ bool dirty(uint4 x) {
  return has_sentinel(x.x) || has_sentinel(x.y) || has_sentinel(x.z) ||
         has_sentinel(x.w);
}

__device__ float lane(uint32_t w, int half) {
  return __bfloat162float(__ushort_as_bfloat16(half ? w >> 16 : w & 0xffff));
}

// FP32 sum from +0.0 in rank order 0..3, rounded once to BF16.
__device__ uint4 reduce(const uint4 (&values)[kRanks]) {
  uint4 out;
  uint32_t* o = reinterpret_cast<uint32_t*>(&out);
  for (int i = 0; i < 4; ++i) {
    float lo = 0.0f, hi = 0.0f;
    for (int r = 0; r < kRanks; ++r) {
      uint32_t w = reinterpret_cast<const uint32_t*>(&values[r])[i];
      lo = __fadd_rn(lo, lane(w, 0));
      hi = __fadd_rn(hi, lane(w, 1));
    }
    o[i] = __bfloat16_as_ushort(__float2bfloat16_rn(lo)) |
           uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(hi))) << 16;
  }
  return out;
}

__device__ void spin(uint64_t ticks) {
  uint64_t start = clock64();
  while (clock64() - start < ticks) __nanosleep(128);
}

// Every clear of buffer e-1 on this rank must be performed before any of this
// rank's epoch e+1 pushes: a peer reaches e+2, which reuses that buffer, only
// after seeing those pushes. Across launches the kernel boundary does this.
__device__ void reuse_guard(cooperative_groups::grid_group& grid) {
  __threadfence_system();
  grid.sync();
}

// CTA b < 2 pushes and polls chunks c with c % 2 == b; the last CTA clears, so
// clear and poll ownership differ as with FlashInfer's grid-stride clear.
// Stress (4 epochs): every rank's clearing CTA stalls in epoch 2, so it can
// only clear late, and other ranks hold their epoch-4 pushes until rank 0 has
// polled once. Epoch 4 reuses epoch 1's buffer.
__global__ void lamport_sim(Views v, int rank, const uint4* input,
                            uint4* output, const int* lengths, uint64_t* state,
                            int steps, bool stress, uint64_t timeout_ticks,
                            int* error, uint64_t* gate) {
  auto grid = cooperative_groups::this_grid();
  const uint64_t initial = state[0];
  int previous = static_cast<int>(state[1]);
  grid.sync();
  const int b = blockIdx.x;
  const uint4 cleared = make_uint4(kSentinel * 0x10001u, kSentinel * 0x10001u,
                                   kSentinel * 0x10001u, kSentinel * 0x10001u);
  cuda::atomic_ref<uint64_t, cuda::thread_scope_system> gate_ref(*gate);
  for (int step = 0; step < steps; ++step) {
    const uint64_t epoch = initial + step + 1;
    const int length = lengths[step];
    const uint4* in = input + size_t(step) * v.capacity;
    const bool last = stress && step == steps - 1 && b == 0;
    const bool poller = b < kPollers;
    if (last && rank != 0) {
      if (threadIdx.x == 0) {
        uint64_t start = clock64();
        while (gate_ref.load(cuda::memory_order_acquire) < epoch &&
               clock64() - start < timeout_ticks)
          __nanosleep(128);
      }
      __syncthreads();
    }
    for (int c = 2 * threadIdx.x + b; poller && c < length;
         c += 2 * blockDim.x) {
      uint4 x = sanitize(in[c]);
      for (int r = 0; r < kRanks; ++r) slot(v, r, epoch, rank)[c] = x;
    }
    if (!poller) {
      if (stress && step == 1) {
        if (threadIdx.x == 0) spin(timeout_ticks / 10);
        __syncthreads();
      }
      for (int c = threadIdx.x; c < previous; c += blockDim.x) {
        for (int r = 0; r < kRanks; ++r)
          slot(v, rank, epoch - 1, r)[c] = cleared;
      }
    }
    uint32_t pending = 0;
    for (int k = 0, c = 2 * threadIdx.x + b; poller && c < length;
         ++k, c += 2 * blockDim.x)
      pending |= 1u << k;
    auto pass = [&] {
      for (int k = 0, c = 2 * threadIdx.x + b; c < length;
           ++k, c += 2 * blockDim.x) {
        if (!(pending >> k & 1)) continue;
        uint4 values[kRanks];
        bool ready = true;
        for (int r = 0; r < kRanks; ++r) {
          values[r] = r == rank ? sanitize(in[c])
                                : load_volatile(slot(v, rank, epoch, r) + c);
          ready &= !dirty(values[r]);
        }
        if (!ready) continue;
        output[size_t(step) * v.capacity + c] = reduce(values);
        pending &= ~(1u << k);
      }
    };
    pass();
    if (last && rank == 0) {
      __syncthreads();
      if (threadIdx.x == 0) gate_ref.store(epoch, cuda::memory_order_release);
    }
    uint64_t start = clock64();
    while (pending) {
      if (clock64() - start > timeout_ticks) {
        atomicOr(error, 1);
        break;
      }
      pass();
    }
    previous = length;
    reuse_guard(grid);
  }
  if (b == 0 && threadIdx.x == 0) {
    state[0] = initial + steps;
    state[1] = previous;
  }
}
}  // namespace

extern "C" int launch_lamport_sim(void* input, void* output, void* lengths,
                                  void** bases, void* state, void* error,
                                  void* gate, int rank, int capacity, int steps,
                                  int stress, uint64_t timeout_ticks,
                                  void* stream) {
  if (rank < 0 || rank >= kRanks || capacity < 1 ||
      capacity > kPollers * kThreads * kMaxPending || steps < 1 ||
      (stress && steps != 4))
    return cudaErrorInvalidValue;
  int device, resident;
  cudaDeviceProp prop;
  cudaError_t status = cudaGetDevice(&device);
  if (status != cudaSuccess) return status;
  status = cudaGetDeviceProperties(&prop, device);
  if (status != cudaSuccess) return status;
  if (!prop.cooperativeLaunch) return cudaErrorNotSupported;
  status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, lamport_sim,
                                                         kThreads, 0);
  if (status != cudaSuccess) return status;
  if (resident * prop.multiProcessorCount < kCtas)
    return cudaErrorCooperativeLaunchTooLarge;
  Views views{};
  views.capacity = capacity;
  for (int r = 0; r < kRanks; ++r)
    views.lamport[r] = static_cast<uint4*>(bases[r]);
  bool stress_mode = stress;
  void* args[] = {&views,         &rank,  &input, &output,
                  &lengths,       &state, &steps, &stress_mode,
                  &timeout_ticks, &error, &gate};
  return cudaLaunchCooperativeKernel(reinterpret_cast<void*>(lamport_sim),
                                     kCtas, kThreads, args, 0,
                                     static_cast<cudaStream_t>(stream));
}
