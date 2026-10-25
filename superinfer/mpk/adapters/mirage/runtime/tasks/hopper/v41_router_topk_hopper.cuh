// SuperInfer task for the copied Mirage runtime (Apache-2.0); see NOTICE.
#pragma once
#include "../common/utils.cuh"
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
// that is a multiple of 32, at most 256. Shared memory: NUM_EXPERTS * 8 + 64
// bytes.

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
                                float routed_scaling_factor) {
  static_assert(TOPK >= 1 && TOPK <= NUM_EXPERTS, "");
  static_assert(LOGITS_STRIDE >= NUM_EXPERTS, "");
  extern __shared__ char smem[];
  float *score = reinterpret_cast<float *>(smem);  // [NUM_EXPERTS]
  float *choice = score + NUM_EXPERTS;             // [NUM_EXPERTS]
  float *red_val = choice + NUM_EXPERTS;           // [8] one per warp
  int *red_idx = reinterpret_cast<int *>(red_val + 8); // [8]

  T const *logits = static_cast<T const *>(logits_ptr);
  float const *bias = static_cast<float const *>(bias_ptr);
  float *weights = static_cast<float *>(weights_ptr);
  int *indices = static_cast<int *>(indices_ptr);
  int *active = static_cast<int *>(active_ptr);
  int const warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  int const num_warps = blockDim.x / 32;

  for (int i = threadIdx.x; i < NUM_EXPERTS * num_rows; i += blockDim.x) {
    indices[i] = 0;
  }
  for (int i = threadIdx.x; i <= NUM_EXPERTS; i += blockDim.x) {
    active[i] = 0;
  }
  __syncthreads();

  for (int row = 0; row < num_rows; ++row) {
    T const *lrow = logits + row * LOGITS_STRIDE;
    for (int e = threadIdx.x; e < NUM_EXPERTS; e += blockDim.x) {
      score[e] = v41_sqrt_softplus(static_cast<float>(lrow[e]));
      choice[e] = score[e] + bias[e];
    }
    __syncthreads();
    float denominator = 0.0f;
    float picked[TOPK];
    int picked_id[TOPK];
#pragma unroll 1
    for (int slot = 0; slot < TOPK; ++slot) {
      // block argmax of choice[], ties to the lower expert id
      float best = -INFINITY;
      int best_id = NUM_EXPERTS;
      for (int e = threadIdx.x; e < NUM_EXPERTS; e += blockDim.x) {
        if (choice[e] > best) { // ascending e: strict > keeps the lowest id
          best = choice[e];
          best_id = e;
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
      if (lane == 0) {
        red_val[warp] = best;
        red_idx[warp] = best_id;
      }
      __syncthreads();
      best = red_val[0];
      best_id = red_idx[0];
      for (int w = 1; w < num_warps; ++w) {
        if (red_val[w] > best || (red_val[w] == best && red_idx[w] < best_id)) {
          best = red_val[w];
          best_id = red_idx[w];
        }
      }
      picked_id[slot] = best_id;
      picked[slot] = score[best_id];
      denominator += picked[slot];
      __syncthreads(); // everyone read red_* and choice[best_id]
      if (threadIdx.x == 0) {
        choice[best_id] = -INFINITY;
      }
      __syncthreads();
    }
    if (threadIdx.x == 0) {
#pragma unroll
      for (int slot = 0; slot < TOPK; ++slot) {
        // divide first: scale / denominator can overflow for tiny scores
        float w = denominator > 0.0f ? picked[slot] / denominator : 0.0f;
        weights[row * TOPK + slot] = w * routed_scaling_factor;
        indices[picked_id[slot] * num_rows + row] = slot + 1;
      }
    }
    __syncthreads();
  }

  // active expert ids, ascending: one warp scans the routing map in order
  if (warp == 0) {
    int count = 0;
    for (int base = 0; base < NUM_EXPERTS; base += 32) {
      int e = base + lane;
      bool used = false;
      if (e < NUM_EXPERTS) {
        for (int row = 0; row < num_rows; ++row) {
          used = used || indices[e * num_rows + row] != 0;
        }
      }
      unsigned mask = __ballot_sync(0xffffffff, used);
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
