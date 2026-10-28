// SuperInfer helper for the copied Mirage runtime (Apache-2.0); see NOTICE.
#pragma once

namespace kernel {

// The token rows a task over a BATCH_SIZE-row plan covers in this pass. A plan as wide as the kernel's batched
// tokens (MPK_MAX_NUM_BATCHED_TOKENS) covers the pass's tokens, as many as the runtime fed (qo_indptr); a narrower
// plan in the same kernel is a fixed-row module of the DSpark step graph (builders/dspark_graph.py: the k-row draft
// block, the heads' one-row Markov chain), every row of which runs whatever the pass's token count, so a task of it
// covers its BATCH_SIZE rows, never the pass's k + 1 tokens (which overran its buffers: a one-shot allreduce's slot
// into the next rank's slot and the tile signal, run 3's DSpark hang).
template <int BATCH_SIZE>
__device__ __forceinline__ int plan_rows(int pass_tokens) {
#ifdef MPK_MAX_NUM_BATCHED_TOKENS
  if constexpr (BATCH_SIZE < MPK_MAX_NUM_BATCHED_TOKENS) {
    return BATCH_SIZE;
  }
#endif
  return pass_tokens < BATCH_SIZE ? pass_tokens : BATCH_SIZE;
}

// Whether a BATCH_SIZE-row plan covers the pass's tokens (plan_rows' wide case) rather than its own rows. Without
// MPK_MAX_NUM_BATCHED_TOKENS (a standalone build: nvshmem-selftest.cu, nvshmem-alpha.cu, a device harness) every plan is wide, as
// plan_rows reads it.
template <int BATCH_SIZE>
__device__ __forceinline__ constexpr bool plan_takes_pass_rows() {
#ifdef MPK_MAX_NUM_BATCHED_TOKENS
  return !(BATCH_SIZE < MPK_MAX_NUM_BATCHED_TOKENS);
#else
  return true;
#endif
}

// The same for a plan whose rows are a runtime argument (v41_router_topk's num_rows).
__device__ __forceinline__ bool plan_takes_pass_rows(int rows) {
#ifdef MPK_MAX_NUM_BATCHED_TOKENS
  return !(rows < MPK_MAX_NUM_BATCHED_TOKENS);
#else
  return true;
#endif
}

} // namespace kernel
