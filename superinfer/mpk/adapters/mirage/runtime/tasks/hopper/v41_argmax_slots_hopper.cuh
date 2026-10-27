// SuperInfer task for the copied Mirage runtime (Apache-2.0); see NOTICE.
#pragma once
#include "../common/utils.cuh"
#include <stdint.h>

// ============ DeepSeek-V4.1 slotted argmax across tensor-parallel ranks ============
//
// Under the (N, N, N) cut (docs/reports/8card-design.md, superinfer/mpk/builders/tp_shard.py) each rank holds
// vocab rows [VOCAB_LO, VOCAB_LO + V/N) of lm_head, so argmax_partial_sm100 finds each rank's best (value, index)
// over its own logits. The ranks' candidates must reach every rank before argmax_reduce, and the collectives the
// runtime has (nvshmem_tile_allreduce, nvshmem_allgather_strided_put) move bf16 only: an int64 index does not
// survive bf16, nor does a value's position among equal bf16 maxima once ranks are compared.
//
// So each candidate is written as 8 bf16 lanes, each holding one byte (0..255, exact in bf16): lanes 0-3 the
// value's fp32 bits (a bf16 value widens to fp32 exactly), lanes 4-7 its rank-local index, little-endian. The
// index stays rank-local because argmax_reduce_kernel (ampere/argmax.cuh) returns winning_chunk * CHUNK_SIZE +
// index, and with one task per rank chunk r is slot r and CHUNK_SIZE the rank's V/N rows: VOCAB_LO is added there.
// (Adding it here too sent rank r's winner to 2 r V/N + index: rank 1 a wrong id, ranks 2-3 ids past the vocab, and
// the next step's embedding row read out of bounds, the 2026-10-27 world-4 illegal memory access.) Rank r
// writes its TASKS candidates in slot r of WORLD and +0 in every other slot, so the bf16 allreduce (a sum in which
// every other rank adds +0) hands every rank all WORLD * TASKS candidates exactly; unpack turns them back into the
// (value, index) pairs argmax_reduce reads, slot r's first, so ties go to the lowest rank and so the lowest index.
//
// pack    value T [BATCH, TASKS], index int64 [BATCH, TASKS] (rank-local)  ->  slots T [BATCH, WORLD*TASKS*8]
// unpack  slots T [BATCH, WORLD*TASKS*8]  ->  value T [BATCH, WORLD*TASKS], index int64 [BATCH, WORLD*TASKS]
// One task, any blockDim.x. No shared memory.

namespace kernel {

constexpr int V41_ARGMAX_SLOT_LANES = 8;

template <typename T, int BATCH, int TASKS, int WORLD, int RANK, int VOCAB_LO>
__device__ __forceinline__ void v41_argmax_slot_pack_hopper_impl(void const *value_ptr,
                                                                 void const *index_ptr,
                                                                 void *slots_ptr) {
  static_assert(0 <= RANK && RANK < WORLD, "rank outside the world");
  static_assert(VOCAB_LO >= 0, "VOCAB_LO is argmax_reduce's chunk offset, not added here");
  T const *value = static_cast<T const *>(value_ptr);
  long long const *index = static_cast<long long const *>(index_ptr);
  T *slots = static_cast<T *>(slots_ptr);
  constexpr int ROW = WORLD * TASKS * V41_ARGMAX_SLOT_LANES;
  for (int i = threadIdx.x; i < BATCH * ROW; i += blockDim.x) {
    int const b = i / ROW, lane = i % V41_ARGMAX_SLOT_LANES;
    int const candidate = (i % ROW) / V41_ARGMAX_SLOT_LANES; // slot * TASKS + task
    uint32_t byte = 0;
    if (candidate / TASKS == RANK) {
      int const t = candidate % TASKS;
      uint32_t const word =
          lane < 4 ? __float_as_uint(static_cast<float>(value[b * TASKS + t]))
                   : static_cast<uint32_t>(index[b * TASKS + t]);  // rank-local: see above
      byte = (word >> (8 * (lane % 4))) & 0xFF;
    }
    slots[i] = T(static_cast<float>(byte));
  }
}

template <typename T, int BATCH, int TASKS, int WORLD>
__device__ __forceinline__ void v41_argmax_slot_unpack_hopper_impl(void const *slots_ptr,
                                                                   void *value_ptr,
                                                                   void *index_ptr) {
  T const *slots = static_cast<T const *>(slots_ptr);
  T *value = static_cast<T *>(value_ptr);
  long long *index = static_cast<long long *>(index_ptr);
  constexpr int CANDIDATES = WORLD * TASKS;
  for (int i = threadIdx.x; i < BATCH * CANDIDATES; i += blockDim.x) {
    T const *lanes = slots + static_cast<size_t>(i) * V41_ARGMAX_SLOT_LANES;
    uint32_t bits = 0, id = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      bits |= static_cast<uint32_t>(static_cast<float>(lanes[j])) << (8 * j);
      id |= static_cast<uint32_t>(static_cast<float>(lanes[4 + j])) << (8 * j);
    }
    value[i] = T(__uint_as_float(bits));
    index[i] = static_cast<long long>(id);
  }
}

} // namespace kernel
