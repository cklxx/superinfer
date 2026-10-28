// SuperInfer task for the copied Mirage runtime (Apache-2.0); see NOTICE.
#pragma once
#include "../common/worker_config.h" // inf: argmax_partial's floor
#include <stdint.h>

// ============ patch 0054: the target lm_head's argmax in its own swapAB tasks ============
//
// linear_swapAB_kernel_hopper<..., Argmax = true> stages each 64-column output atom as bf16 in shared memory
// before its TMA store, the same bits argmax_partial_sm100 would read back from the logits. Its consumer
// warpgroup (128 threads) keeps a running argmax per row over the task's atoms (v41_tile_argmax_scan) and at
// the end writes the task's candidate as argmax_pack's 8 byte lanes (lanes 0-3 the value's fp32 bits, 4-7 its
// column in the task, little-endian) into the first 8 columns of atom 0's tile, which is then stored once
// (v41_tile_argmax_lanes). nvshmem_oneshot_argmax_lanes_step gathers them from the logits rows.
//
// argmax_partial's rules, so the token is the unfused one bit for bit: a strict > from float(T(-inf)) (a value
// at or below it never wins, column -1, 0xFFFFFFFF in the lanes), each thread visiting its columns in
// increasing order, the lowest column on an exact tie when threads combine. Thread t takes rows t / 16 and
// t / 16 + 8, columns t % 16 + 16 j of every atom. No NVSHMEM, no wgmma: a one-card harness can check both.

namespace kernel {

template <typename T, int BATCH, typename Tile>
__device__ __forceinline__ void v41_tile_argmax_scan(Tile &tile, int t, int base, int cols, float (&best)[2],
                                                     int (&at)[2]) {
  static_assert(BATCH <= 16, "swapAB's rows");
#pragma unroll
  for (int r = 0; r < 2; r++) {
    int const b = t / 16 + 8 * r;
    if (b < BATCH) {
#pragma unroll
      for (int j = 0; j < 4; j++) {
        int const f = t % 16 + 16 * j;
        if (f < cols) {
          float const x = float(tile.at(b, f));
          if (x > best[r]) {
            best[r] = x;
            at[r] = base + f;
          }
        }
      }
    }
  }
}

// every thread of the warpgroup calls it (full-warp shuffles); rows past BATCH carry the floor and are not written
template <typename T, int BATCH, typename Tile>
__device__ __forceinline__ void v41_tile_argmax_lanes(Tile &tile, int t, float (&best)[2], int (&at)[2]) {
#pragma unroll
  for (int r = 0; r < 2; r++) {
#pragma unroll
    for (int o = 8; o > 0; o /= 2) { // within the row's 16 threads
      float const ov = __shfl_xor_sync(0xffffffff, best[r], o);
      int const oi = __shfl_xor_sync(0xffffffff, at[r], o);
      if (ov > best[r] || (ov == best[r] && oi < at[r])) {
        best[r] = ov;
        at[r] = oi;
      }
    }
    int const b = t / 16 + 8 * r, lane = t % 16;
    if (b < BATCH && lane < 8) {
      uint32_t const word = lane < 4 ? __float_as_uint(float(T(best[r]))) : static_cast<uint32_t>(at[r]);
      tile.at(b, lane) = T(static_cast<float>((word >> (8 * (lane % 4))) & 0xFF));
    }
  }
}

} // namespace kernel
