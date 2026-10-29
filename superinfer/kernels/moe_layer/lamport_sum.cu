// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Push / data-as-flag TP4 sum (FlashInfer MNNVL one-shot design). Pushes go
// through the multicast mapping; without one (single-GPU simulation) one
// unicast store per rank stands in. Across launches the kernel boundary is the
// reuse guard; between epochs of one launch, a fence plus grid barrier is.
#include <cooperative_groups.h>
#include <cuda/atomic>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
constexpr int kRanks = 4;
constexpr int kBuffers = 3;
constexpr int kThreads = 512;
constexpr int kMaxPending = 32;
constexpr uint32_t kSentinel = 0x8000;  // BF16 -0.0.

struct Views {
  uint4* local;          // This rank's [3 buffers][4 sources][capacity].
  uint4* mcast;          // Multicast mapping of the same layout, or null.
  uint4* peers[kRanks];  // Unicast copies, used only without multicast.
  int capacity;          // 16-byte chunks (8 BF16) per source slot.
  int pollers;           // CTAs that push and poll; one more CTA only clears.
};

__device__ size_t slot(const Views& v, uint64_t epoch, int source) {
  return ((epoch % kBuffers) * kRanks + source) * size_t(v.capacity);
}

__device__ void push(const Views& v, size_t index, uint4 x) {
  if (v.mcast) {
    v.mcast[index] = x;
    return;
  }
  for (int r = 0; r < kRanks; ++r) v.peers[r][index] = x;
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

// CTA b < pollers pushes and polls chunks c with c % pollers == b. Every CTA
// clears a grid-stride share, so clear and poll ownership differ as in
// FlashInfer. Stress (4 epochs): only the last CTA clears and it stalls in
// epoch 2, so it can only clear late; other ranks hold their epoch-4 pushes
// until rank 0 has polled once. Epoch 4 reuses epoch 1's buffer.
// state = {epoch, previous chunk count, CTA arrival count}.
__global__ void lamport_sum(Views v, int rank, const uint4* input,
                            uint4* output, const int* lengths, uint64_t* state,
                            int steps, bool stress, uint64_t timeout_ticks,
                            int* error, uint64_t* gate) {
  auto grid = cooperative_groups::this_grid();
  const uint64_t initial = state[0];
  int previous = static_cast<int>(state[1]);
  const int b = blockIdx.x;
  const bool poller = b < v.pollers;
  const int clear_first = stress ? v.pollers : 0;
  const int clear_ctas = gridDim.x - clear_first;
  const int stride = v.pollers * blockDim.x;
  const uint4 cleared = make_uint4(kSentinel * 0x10001u, kSentinel * 0x10001u,
                                   kSentinel * 0x10001u, kSentinel * 0x10001u);
  cuda::atomic_ref<uint64_t, cuda::thread_scope_system> gate_ref(*gate);
  for (int step = 0; step < steps; ++step) {
    const uint64_t epoch = initial + step + 1;
    const int length = lengths[step];
    const uint4* in = input + size_t(step) * v.capacity;
    const bool last = stress && step == steps - 1 && b == 0;
    if (last && rank != 0) {
      if (threadIdx.x == 0) {
        uint64_t start = clock64();
        while (gate_ref.load(cuda::memory_order_acquire) < epoch &&
               clock64() - start < timeout_ticks)
          __nanosleep(128);
      }
      __syncthreads();
    }
    const int first = b + v.pollers * threadIdx.x;
    for (int c = first; poller && c < length; c += stride)
      push(v, slot(v, epoch, rank) + c, sanitize(in[c]));
    if (b >= clear_first) {
      if (stress && step == 1) {
        if (threadIdx.x == 0) spin(timeout_ticks / 10);
        __syncthreads();
      }
      for (int c = (b - clear_first) * blockDim.x + threadIdx.x; c < previous;
           c += clear_ctas * blockDim.x) {
        for (int r = 0; r < kRanks; ++r)
          v.local[slot(v, epoch - 1, r) + c] = cleared;
      }
    }
    uint32_t pending = 0;
    for (int k = 0, c = first; poller && c < length; ++k, c += stride)
      pending |= 1u << k;
    auto pass = [&] {
      for (int k = 0, c = first; c < length; ++k, c += stride) {
        if (!(pending >> k & 1)) continue;
        uint4 values[kRanks];
        bool ready = true;
        for (int r = 0; r < kRanks; ++r) {
          values[r] = r == rank
                          ? sanitize(in[c])
                          : load_volatile(v.local + slot(v, epoch, r) + c);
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
    if (step + 1 < steps) reuse_guard(grid);
  }
  // The last CTA to finish advances the state for the next launch.
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    auto* arrived = reinterpret_cast<unsigned long long*>(state + 2);
    if (atomicAdd(arrived, 1ull) == gridDim.x - 1) {
      state[0] = initial + steps;
      state[1] = previous;
      state[2] = 0;
    }
  }
}
}  // namespace

// local/mcast/peers: see Views; peers is used only when mcast is null.
extern "C" int launch_lamport_sum(void* input, void* output, void* lengths,
                                  void* local, void* mcast, void** peers,
                                  void* state, void* error, void* gate,
                                  int rank, int capacity, int pollers,
                                  int steps, int stress, uint64_t timeout_ticks,
                                  void* stream) {
  if (rank < 0 || rank >= kRanks || capacity < 1 || pollers < 1 ||
      capacity > pollers * kThreads * kMaxPending || steps < 1 ||
      (stress && steps != 4) || (!mcast && !peers))
    return cudaErrorInvalidValue;
  int device, resident;
  cudaDeviceProp prop;
  cudaError_t status = cudaGetDevice(&device);
  if (status != cudaSuccess) return status;
  status = cudaGetDeviceProperties(&prop, device);
  if (status != cudaSuccess) return status;
  if (!prop.cooperativeLaunch) return cudaErrorNotSupported;
  status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, lamport_sum,
                                                         kThreads, 0);
  if (status != cudaSuccess) return status;
  const int ctas = pollers + 1;
  if (resident * prop.multiProcessorCount < ctas)
    return cudaErrorCooperativeLaunchTooLarge;
  Views views{};
  views.local = static_cast<uint4*>(local);
  views.mcast = static_cast<uint4*>(mcast);
  for (int r = 0; peers && r < kRanks; ++r)
    views.peers[r] = static_cast<uint4*>(peers[r]);
  views.capacity = capacity;
  views.pollers = pollers;
  bool stress_mode = stress;
  void* args[] = {&views,         &rank,  &input, &output,
                  &lengths,       &state, &steps, &stress_mode,
                  &timeout_ticks, &error, &gate};
  return cudaLaunchCooperativeKernel(reinterpret_cast<void*>(lamport_sum), ctas,
                                     kThreads, args, 0,
                                     static_cast<cudaStream_t>(stream));
}
