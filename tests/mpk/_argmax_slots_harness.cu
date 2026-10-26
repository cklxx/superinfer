// Standalone launcher for the V4.1 slotted argmax tasks (tests/mpk/test_argmax_slots_device.py): one block each,
// rank r's pack instantiated per rank as the megakernel instantiates it (RANK and VOCAB_LO are template arguments).
#include "v41_argmax_slots_hopper.cuh"

#include <cuda_runtime.h>

using kernel::bfloat16;

#define FINISH() return (int)cudaDeviceSynchronize() | (int)cudaGetLastError()

constexpr int WORLD = 8, TASKS = 2, BATCH = 2, VOCAB_PER_RANK = 16160;

template <int RANK>
__global__ void pack_kernel(void const *value, void const *index, void *slots) {
  kernel::v41_argmax_slot_pack_hopper_impl<bfloat16, BATCH, TASKS, WORLD, RANK, RANK * VOCAB_PER_RANK>(value, index,
                                                                                                      slots);
}

__global__ void unpack_kernel(void const *slots, void *value, void *index) {
  kernel::v41_argmax_slot_unpack_hopper_impl<bfloat16, BATCH, TASKS, WORLD>(slots, value, index);
}

template <int RANK>
static int pack(void const *value, void const *index, void *slots, int threads) {
  pack_kernel<RANK><<<1, threads>>>(value, index, slots);
  FINISH();
}

extern "C" int launch_pack(int rank, void const *value, void const *index, void *slots, int threads) {
  switch (rank) {
  case 0: return pack<0>(value, index, slots, threads);
  case 1: return pack<1>(value, index, slots, threads);
  case 2: return pack<2>(value, index, slots, threads);
  case 3: return pack<3>(value, index, slots, threads);
  case 4: return pack<4>(value, index, slots, threads);
  case 5: return pack<5>(value, index, slots, threads);
  case 6: return pack<6>(value, index, slots, threads);
  case 7: return pack<7>(value, index, slots, threads);
  default: return -1;
  }
}

extern "C" int launch_unpack(void const *slots, void *value, void *index, int threads) {
  unpack_kernel<<<1, threads>>>(slots, value, index);
  FINISH();
}
