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
// accept      the previous step's drafts int64 [K], the verify pass's argmax ids int64 [K + 1]  ->  accepted
//             int32 [1] (accepted drafts + 1, mtp_verify_strict's rule; in a prefill pass, every one of the pass's
//             rows), golden int64 [1, 1] = ids[accepted - 1], the draft block's position int32 [1] = step + accepted:
//             mtp_verify_strict, mtp_accept_commit's position and golden in one task (patch 0040). The step graph
//             runs in every pass, so a prefill chunk takes all its rows: the draft window stores them, and the last
//             chunk's golden (its last row's argmax) sits at prompt_length, where eagle3_commit puts it.
// collect     golden int64 [1, 1], the K Markov tokens int64 [1, 1] each  ->  chain int64 [K, 1] = golden,
//             t_0 .. t_{K-2} (the Markov embeddings' inputs), drafts int64 [1, K] = t_0 .. t_{K-1} (patch 0040).
// One task each, any blockDim.x that is a multiple of 32. None uses shared memory.

namespace kernel {

#ifdef MPK_CAPTURE_ACCEPT_WINDOW
__device__ int *v41_accept_window = nullptr;
#endif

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

template <int K>
__device__ __forceinline__ void v41_dspark_accept_hopper_impl(void const *drafts_ptr,
                                                              void const *ids_ptr,
                                                              void *accepted_ptr,
                                                              void *golden_ptr,
                                                              void *position_ptr,
                                                              int const *step,
                                                              int const *prompt_length,
                                                              int const *request_ids,
                                                              int const *qo_indptr) {
  if (threadIdx.x == 0) {
    long long const *drafts = static_cast<long long const *>(drafts_ptr);
    long long const *ids = static_cast<long long const *>(ids_ptr);
    int const request = request_ids[0], s = step[request];
    int const rows = qo_indptr[1] - qo_indptr[0];
    int accepted = K + 1;
    if (s < prompt_length[request]) {
      accepted = rows; // a prefill chunk: its rows are the prompt's
    } else {
      // the cap (patch 0051) verifies `rows` tokens, so only the first rows - 1 drafts were checked; a draft at
      // or past that has no verified id. With no cap, rows == K + 1 and the bound is K, as before.
      for (int i = 0; i < min(K, rows - 1); ++i) {
        if (drafts[i] != ids[i]) {
          accepted = i + 1;
          break;
        }
      }
    }
    // a decode pass's count is at most K + 1 already; a prefill chunk's is its rows, up to the plan's (8 under
    // MPK_PREFILL_ROWS, more than K + 1)
    accepted = max(1, min(accepted, rows));
#ifdef MPK_CAPTURE_ACCEPT_WINDOW
    // One writer per pass, unique decode offset; host reads only after launch completion.
    int const offset = s - prompt_length[request];
    if (offset >= 0 && offset < 256) {
      v41_accept_window[offset] = accepted;
    }
#endif
    static_cast<int *>(accepted_ptr)[0] = accepted;
    static_cast<long long *>(golden_ptr)[0] = ids[accepted - 1];
    static_cast<int *>(position_ptr)[0] = s + accepted;
  }
}

template <int K>
__device__ __forceinline__ void v41_dspark_collect_hopper_impl(void const *golden_ptr,
                                                               void const *const *token_ptrs,
                                                               void *chain_ptr,
                                                               void *drafts_ptr) {
  int const i = threadIdx.x;
  if (i < K) {
    long long const t = static_cast<long long const *>(token_ptrs[i])[0];
    static_cast<long long *>(drafts_ptr)[i] = t;
    if (i + 1 < K) {
      static_cast<long long *>(chain_ptr)[i + 1] = t;
    }
  } else if (i == K) {
    static_cast<long long *>(chain_ptr)[0] = static_cast<long long const *>(golden_ptr)[0];
  }
}

// The confidence cap (patch 0051, MPK_CONF_CAP). The draft pass writes one confidence score per draft row; this task
// keeps the longest prefix whose score stays at or above the threshold and publishes the kept count into
// the count tensor, which the next launch's verify pass reads as its live row count. Every rank computes its
// own count and writes it into its own slot, but every rank publishes rank 0's: the confidence head reads the draft
// hidden and the Markov embedding, which are identical across ranks only while both are post-allreduce, and a rank
// that published a different count would bound the oneshot tail differently and deadlock it (run 3's iteration-1
// hang). threshold is the logit cut; the stored scores are sigmoids, so the compare is against sigmoid(threshold).
//
// The buffer is one int per rank and then one signal word, the oneshot layout (tasks/hopper/allreduce.cuh): rank r
// puts its slot to every peer and adds 1 to the signal, and every rank waits for WORLD - 1, resets the signal, then
// reads slot 0. The signal word sits at slots + WORLD, never at slots + K: K is the draft count, and a signal that
// moved with it would land inside a peer's slot. This task does not touch nvshmem_oneshot_exchange; the Markov
// steps' exchange (0048) keeps its own n. At a world of 1 there is no peer and no NVSHMEM: the count is this rank's.
template <int K, int WORLD, int RANK>
__device__ __forceinline__ void v41_dspark_conf_cap_hopper_impl(void const *scores_ptr,
                                                               void *buffer_ptr,
                                                               void *count_ptr,
                                                               float threshold) {
  static_assert(WORLD >= 1 && 0 <= RANK && RANK < WORLD, "rank outside the world");
  float const *scores = static_cast<float const *>(scores_ptr);
  float const cut = 1.0f / (1.0f + expf(-threshold)); // sigmoid of the logit threshold
  int kept = K;
  for (int i = 0; i < K; ++i) {
    if (scores[i] < cut) { kept = i; break; }
  }
  int *slots = static_cast<int *>(buffer_ptr);
  unsigned long long *signal = reinterpret_cast<unsigned long long *>(slots + WORLD);
  int *mine = slots + RANK;
  if (threadIdx.x == 0) {
    *mine = kept;
  }
  __syncthreads();
#ifdef USE_NVSHMEM
  if constexpr (WORLD > 1) {
    for (int j = threadIdx.x / 32; j < WORLD - 1; j += blockDim.x / 32) {
      nvshmemx_putmem_signal_nbi_warp(mine, mine, sizeof(int),
                                      reinterpret_cast<uint64_t *>(signal), 1, NVSHMEM_SIGNAL_ADD,
                                      j < RANK ? j : j + 1);
    }
    if (threadIdx.x == 0) {
      while (oneshot_ld_acquire_sys_u64(signal) < WORLD - 1) { __nanosleep(10); }
      *signal = 0;
      __threadfence();
    }
  }
#else
  static_assert(WORLD == 1, "a world of 2 or more exchanges the count over NVSHMEM");
  (void)signal;
#endif
  if (threadIdx.x == 0) {
    // the verify rows: the bonus row plus rank 0's kept drafts. The count tensor is what the next launch reads:
    // the kernel takes RuntimeConfig by value, so a write to a field of it would die with this launch.
    static_cast<int *>(count_ptr)[0] = slots[0] + 1;
  }
}

} // namespace kernel
