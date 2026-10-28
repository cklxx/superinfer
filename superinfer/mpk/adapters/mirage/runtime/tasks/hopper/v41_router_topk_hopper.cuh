// SuperInfer task for the copied Mirage runtime (Apache-2.0); see NOTICE.
#pragma once
#include "../common/utils.cuh"
#include "../common/plan_rows.cuh"
#include <math.h>

// ================= DeepSeek-V4.1 MoE router (sqrtsoftplus, noaux_tc) ========
//
// Reference: superinfer/mpk/builders/v41_moe.py `route_tokens`, with
// scoring_func sqrtsoftplus and topk_method noaux_tc:
//   score  = sqrt(softplus(logit))                  // [rows, NUM_EXPERTS]
//   choice = score + correction_bias                // selection only
//   topk   = top-TOPK(choice), ties to the lower expert id
//   w      = score[topk]                            // UNBIASED scores
//   w      = w / sum(w) (0 if the sum is 0)         // norm_topk_prob
//   w     *= routed_scaling_factor
//
// Layout (same ABI as topk_sigmoid_sm100 / glm_moe_router_sm100, which the
// moe_w13_linear_sm90 / moe_w2_linear_sm90 / moe_mul_sum_add tasks read):
//   logits   bf16  [num_rows, LOGITS_STRIDE]   (only the first NUM_EXPERTS read)
//   bias     fp32  [NUM_EXPERTS]
//   weights  fp32  [num_rows, TOPK]
//   indices  int32 [NUM_EXPERTS, num_rows], slot + 1 if selected, else 0
//   active   int32 [NUM_EXPERTS + 1], active expert ids ascending, count last;
//            entries past the count are 0
// Unlike the GLM router the logits are left unchanged (the V4.1 gate linear is
// not split-k) and the active list is in ascending id order, as route_tokens
// and the v41_permute helper write it. One task (grid 1,1,1); any blockDim.x
// that is a multiple of 32; one warp per row (rows past the warps wrap), each
// row's scores in its lanes' registers. Shared memory: one bit per expert,
// (NUM_EXPERTS + 31) / 32 words, the experts any row picked.

namespace kernel {

__device__ __forceinline__ float v41_sqrt_softplus(float x) {
  // log(1 + e^x) without overflow: max(x, 0) + log1p(e^-|x|)
  return sqrtf(fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x))));
}

template <typename T, int NUM_EXPERTS, int TOPK, int LOGITS_STRIDE>
__device__ __forceinline__ void
    v41_router_topk_hopper_impl(void const *logits_ptr,
                                void const *bias_ptr,
                                void *weights_ptr,
                                void *indices_ptr,
                                void *active_ptr,
                                int num_rows,
                                float routed_scaling_factor,
                                int const *cap_rows = nullptr,
                                int const *qo_indptr = nullptr) {
  // num_rows: the plan's rows, the routing map's stride. cap_rows (patch 0051): the confidence cap's verify count,
  // written by the cap task the previous launch; 0 means not set yet. Only a wide plan honours it (a narrow plan is
  // the draft block, whose rows are its own), and then routes min(cap, the pass's tokens) rows: a pass clamped near
  // max_seq_length feeds fewer tokens than the cap kept. The other rows route to nothing.
  static_assert(TOPK >= 1 && TOPK <= NUM_EXPERTS && TOPK <= 32, "lane slot holds pick slot");
  static_assert(LOGITS_STRIDE >= NUM_EXPERTS, "");
  constexpr int PER_LANE = (NUM_EXPERTS + 31) / 32; // expert e = lane + 32 * j

  T const *logits = static_cast<T const *>(logits_ptr);
  float const *bias = static_cast<float const *>(bias_ptr);
  float *weights = static_cast<float *>(weights_ptr);
  int *indices = static_cast<int *>(indices_ptr);
  int *active = static_cast<int *>(active_ptr);
  int const capped = cap_rows != nullptr ? cap_rows[0] : 0;
  int const live = (capped > 0 && plan_takes_pass_rows(num_rows))
                       ? min(min(capped, num_rows), qo_indptr[1] - qo_indptr[0])
                       : num_rows;
  int const warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  int const num_warps = blockDim.x / 32;
  // the experts any row picked, a bit each, in shared memory: the active list without re-reading indices
  constexpr int WORDS = (NUM_EXPERTS + 31) / 32;
  extern __shared__ char smem[];
  unsigned *used_bits = reinterpret_cast<unsigned *>(smem);
  for (int i = threadIdx.x; i < WORDS; i += blockDim.x) {
    used_bits[i] = 0u;
  }

  for (int i = threadIdx.x; i < NUM_EXPERTS * num_rows; i += blockDim.x) {
    indices[i] = 0;
  }
  for (int i = threadIdx.x; i <= NUM_EXPERTS; i += blockDim.x) {
    active[i] = 0;
  }
  __syncthreads();

  // one warp per row, the row's scores in registers: no block barrier between rows or picks
  for (int row = warp; row < live; row += num_warps) {
    T const *lrow = logits + row * LOGITS_STRIDE;
    float score[PER_LANE], choice[PER_LANE];
#pragma unroll
    for (int j = 0; j < PER_LANE; ++j) {
      int const e = lane + 32 * j;
      score[j] = e < NUM_EXPERTS ? v41_sqrt_softplus(static_cast<float>(lrow[e])) : 0.0f;
      choice[j] = e < NUM_EXPERTS ? score[j] + bias[e] : -INFINITY;
    }
    float denominator = 0.0f;
    float my_pick = 0.0f; // lane slot's pick (its unbiased score and expert): registers, not a local array the
    int my_id = 0;        // rolled slot loop would index (48 bytes of the worker's stack, on every task)
#pragma unroll 1
    for (int slot = 0; slot < TOPK; ++slot) {
      // warp argmax of choice[], ties to the lower expert id
      float best = -INFINITY;
      int best_id = NUM_EXPERTS;
#pragma unroll
      for (int j = 0; j < PER_LANE; ++j) {
        if (choice[j] > best) { // ascending e: strict > keeps the lowest id
          best = choice[j];
          best_id = lane + 32 * j;
        }
      }
#pragma unroll
      for (int offset = 16; offset > 0; offset /= 2) {
        float v = __shfl_xor_sync(0xffffffff, best, offset);
        int id = __shfl_xor_sync(0xffffffff, best_id, offset);
        if (v > best || (v == best && id < best_id)) {
          best = v;
          best_id = id;
        }
      }
      // the pick's unbiased score from the lane holding it, which then drops it from choice[]
      float mine = 0.0f;
#pragma unroll
      for (int j = 0; j < PER_LANE; ++j) {
        if (lane + 32 * j == best_id) {
          mine = score[j];
          choice[j] = -INFINITY;
        }
      }
      float const pick = __shfl_sync(0xffffffff, mine, best_id % 32);
      if (lane == slot) {
        my_pick = pick;
        my_id = best_id;
      }
      denominator += pick;
    }
    if (lane < TOPK) { // lane slot: pick slot's bit, weight and index (off the picks' dependency chain)
      atomicOr(&used_bits[my_id / 32], 1u << (my_id % 32));
      // divide first: scale / denominator can overflow for tiny scores
      float w = denominator > 0.0f ? my_pick / denominator : 0.0f;
      weights[row * TOPK + lane] = w * routed_scaling_factor;
      indices[my_id * num_rows + row] = lane + 1;
    }
  }
  __syncthreads();

  // active expert ids, ascending: one warp scans the picked bits in order (re-reading the routing map from global
  // memory was num_rows dependent round trips per 32 experts)
  if (warp == 0) {
    int count = 0;
    for (int base = 0; base < NUM_EXPERTS; base += 32) {
      int const e = base + lane;
      unsigned const mask = used_bits[base / 32];
      bool const used = (mask >> lane) & 1u;
      if (used) {
        active[count + __popc(mask & ((1u << lane) - 1))] = e;
      }
      count += __popc(mask);
    }
    if (lane == 0) {
      active[NUM_EXPERTS] = count;
    }
  }
}

} // namespace kernel
