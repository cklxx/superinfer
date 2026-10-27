// SuperInfer task for the copied Mirage runtime (Apache-2.0); see NOTICE.
#pragma once
#include "../common/utils.cuh"
#include <stdint.h>

// ============ DeepSeek-V4.1 DSpark heads (docs/reports/dspark-heads-sm90.md) ============
//
// Three tasks; main_proj, main_norm and the Markov head run on the existing packed linear, rmsnorm, embedding,
// linear-with-residual and argmax tasks.
//
// features    a, b, c bf16 [BATCH, HIDDEN]: the residual stream entering each dspark_target_layer_ids layer  ->
//             bf16 [BATCH, 3 * HIDDEN] = [a | b | c], main_proj's input (dspark_executor.py DSparkCPU.propose).
// confidence  hidden bf16 [BATCH, HIDDEN] (the last draft layer's output, before its norm), e bf16 [BATCH, RANK]
//             (the row's Markov embedding), w bf16 [1, HIDDEN + RANK]  ->  fp32 [BATCH, 1] =
//             sigmoid([hidden | e] . w), fp32 throughout, as DSparkCPU.propose.
// golden      accepted int32 [1] (accepted drafts + 1, mtp_verify_strict's count), verified int64 [TOKENS]  ->
//             int64 [1, 1] = verified[accepted - 1], the bonus token: the next step's golden token, which the
//             Markov head embeds first (patch 0010).
// One task each, any blockDim.x that is a multiple of 32. None uses shared memory.

namespace kernel {

template <typename T, int BATCH, int HIDDEN>
__device__ __forceinline__ void v41_dspark_features_hopper_impl(void const *a_ptr,
                                                                void const *b_ptr,
                                                                void const *c_ptr,
                                                                void *out_ptr) {
  static_assert(HIDDEN % 8 == 0, "rows are copied 16 bytes at a time");
  constexpr int CHUNKS = HIDDEN / 8;  // uint4 per input row
  void const *const inputs[3] = {a_ptr, b_ptr, c_ptr};
  uint4 *out = static_cast<uint4 *>(out_ptr);
#pragma unroll
  for (int part = 0; part < 3; part++) {
    uint4 const *in = static_cast<uint4 const *>(inputs[part]);
    for (int i = threadIdx.x; i < BATCH * CHUNKS; i += blockDim.x) {
      int const b = i / CHUNKS, j = i % CHUNKS;
      out[static_cast<size_t>(b) * 3 * CHUNKS + part * CHUNKS + j] = in[i];
    }
  }
}

template <typename T, int BATCH, int HIDDEN, int RANK>
__device__ __forceinline__ void v41_dspark_confidence_hopper_impl(void const *hidden_ptr,
                                                                  void const *e_ptr,
                                                                  void const *w_ptr,
                                                                  void *out_ptr) {
  T const *hidden = static_cast<T const *>(hidden_ptr);
  T const *e = static_cast<T const *>(e_ptr);
  T const *w = static_cast<T const *>(w_ptr);
  float *out = static_cast<float *>(out_ptr);
  int const warp = threadIdx.x / 32, lane = threadIdx.x % 32, warps = blockDim.x / 32;
  for (int b = warp; b < BATCH; b += warps) {  // one warp per row
    float z = 0.0f;
    for (int i = lane; i < HIDDEN; i += 32) {
      z = fmaf(static_cast<float>(hidden[b * HIDDEN + i]), static_cast<float>(w[i]), z);
    }
    for (int i = lane; i < RANK; i += 32) {
      z = fmaf(static_cast<float>(e[b * RANK + i]), static_cast<float>(w[HIDDEN + i]), z);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      z += __shfl_xor_sync(0xffffffff, z, o);
    }
    if (lane == 0) {
      out[b] = 1.0f / (1.0f + expf(-z));
    }
  }
}

template <int TOKENS>
__device__ __forceinline__ void v41_dspark_golden_hopper_impl(void const *accepted_ptr,
                                                              void const *verified_ptr,
                                                              void *golden_ptr) {
  if (threadIdx.x == 0) {
    int const accepted = static_cast<int const *>(accepted_ptr)[0];
    int const last = accepted < 1 ? 0 : (accepted > TOKENS ? TOKENS - 1 : accepted - 1);
    static_cast<long long *>(golden_ptr)[0] = static_cast<long long const *>(verified_ptr)[last];
  }
}

} // namespace kernel
