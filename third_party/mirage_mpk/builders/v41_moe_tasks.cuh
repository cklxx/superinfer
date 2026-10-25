#pragma once

#include <math.h>

// Source bindings for the V4.1 MoE schedule. These helpers have not been
// compiled or validated on CUDA hardware. Native MPK task registration and
// device validation are separate from the CPU plan/reference acceptance.
//
// Each helper operates on the pointers for one scheduled task. Gate/top-k
// receive a single token row; permutation receives an entire token chunk.
// Dimensions, finite inputs, and 0 < k <= experts are validated by the caller.
// Task dependencies must make completed outputs visible before consumers run.
namespace kernel {

template <typename T>
__device__ __forceinline__ void v41_gate(T const *logits,
                                        float *scores,
                                        int experts,
                                        int scoring) {
  if (threadIdx.x != 0 || threadIdx.y != 0 || threadIdx.z != 0) {
    return;
  }
  // scoring: 0 = sigmoid, 1 = softmax, 2 = sqrt(softplus).
  if (scoring == 1) {
    float maximum = -INFINITY;
    for (int expert = 0; expert < experts; ++expert) {
      maximum = fmaxf(maximum, static_cast<float>(logits[expert]));
    }
    float denominator = 0.0f;
    for (int expert = 0; expert < experts; ++expert) {
      scores[expert] = expf(static_cast<float>(logits[expert]) - maximum);
      denominator += scores[expert];
    }
    for (int expert = 0; expert < experts; ++expert) {
      scores[expert] /= denominator;
    }
    return;
  }
  for (int expert = 0; expert < experts; ++expert) {
    float value = static_cast<float>(logits[expert]);
    if (scoring == 0) {
      float magnitude_exp = expf(-fabsf(value));
      scores[expert] = value >= 0.0f ? 1.0f / (1.0f + magnitude_exp)
                                    : magnitude_exp / (1.0f + magnitude_exp);
    } else {
      scores[expert] =
          sqrtf(fmaxf(value, 0.0f) + log1pf(expf(-fabsf(value))));
    }
  }
}

__device__ __forceinline__ void v41_topk(float const *scores,
                                        float const *bias,
                                        int *indices,
                                        float *weights,
                                        int experts,
                                        int k,
                                        bool normalize,
                                        float scale) {
  if (threadIdx.x != 0 || threadIdx.y != 0 || threadIdx.z != 0) {
    return;
  }
  // noaux_tc correction bias affects selection, never the combine weights.
  // Ascending expert traversal and strict comparison break ties by low ID.
  float denominator = 0.0f;
  for (int slot = 0; slot < k; ++slot) {
    int best_expert = -1;
    float best_score = -INFINITY;
    for (int expert = 0; expert < experts; ++expert) {
      bool selected = false;
      for (int previous = 0; previous < slot; ++previous) {
        selected = selected || indices[previous] == expert;
      }
      float selection_score = scores[expert] + (bias ? bias[expert] : 0.0f);
      if (!selected && (best_expert < 0 || selection_score > best_score)) {
        best_expert = expert;
        best_score = selection_score;
      }
    }
    indices[slot] = best_expert;
    weights[slot] = scores[best_expert];
    denominator += weights[slot];
  }
  // Float underflow may make every selected sigmoid/softplus score zero.
  // Preserve finite zero weights in that case.
  for (int slot = 0; slot < k; ++slot) {
    // Divide first: scale / denominator can overflow for subnormal scores.
    weights[slot] = (normalize ? (denominator > 0.0f ? weights[slot] / denominator : 0.0f)
                               : weights[slot]) * scale;
  }
}

__device__ __forceinline__ void v41_permute(int const *indices,
                                           int *routing_indices,
                                           int *expert_mask,
                                           int *rows_per_expert,
                                           int tokens,
                                           int experts,
                                           int k) {
  if (threadIdx.x != 0 || threadIdx.y != 0 || threadIdx.z != 0) {
    return;
  }
  // Match the vendored grouped GEMM's expert-major [experts, tokens] map:
  // zero means inactive, slot + 1 identifies that token's selected expert slot.
  // This is a logical permutation; the grouped kernel gathers the token rows.
  for (int expert = 0; expert < experts; ++expert) {
    expert_mask[expert] = 0;
    rows_per_expert[expert] = 0;
    for (int token = 0; token < tokens; ++token) {
      routing_indices[expert * tokens + token] = 0;
    }
  }
  for (int token = 0; token < tokens; ++token) {
    for (int slot = 0; slot < k; ++slot) {
      int expert = indices[token * k + slot];
      routing_indices[expert * tokens + token] = slot + 1;
      ++rows_per_expert[expert];
    }
  }
  // The grouped Hopper kernel iterates this compact list and reads its length
  // from the final element. A bitmap would select incorrect expert weights.
  int active_count = 0;
  for (int expert = 0; expert < experts; ++expert) {
    if (rows_per_expert[expert] != 0) {
      expert_mask[active_count++] = expert;
    }
  }
  expert_mask[experts] = active_count;
}

template <typename T>
__device__ __forceinline__ void v41_swiglu(T const *gate_up,
                                          T *output,
                                          int rows,
                                          int intermediate,
                                          float limit) {
  // Native V4.1 semantics: silu(min(gate, limit)) * clip(up, -limit, limit).
  // Evidence: tests/server/kernels/numerics/test_moe_dsv4.py:117-119.
  // The vendored clamped-alpha SwiGLU adds 1 to up and is a different operator.
  // gate_up is [rows, 2 * intermediate], with gate then up in each row.
  int thread = threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z);
  int stride = blockDim.x * blockDim.y * blockDim.z;
  for (int index = thread; index < rows * intermediate; index += stride) {
    int row = index / intermediate;
    int column = index % intermediate;
    float gate = static_cast<float>(gate_up[row * 2 * intermediate + column]);
    float up = static_cast<float>(gate_up[row * 2 * intermediate + intermediate + column]);
    if (limit > 0.0f) {
      gate = fminf(gate, limit);
      up = fminf(fmaxf(up, -limit), limit);
    }
    float magnitude_exp = expf(-fabsf(gate));
    float sigmoid = gate >= 0.0f ? 1.0f / (1.0f + magnitude_exp)
                                 : magnitude_exp / (1.0f + magnitude_exp);
    output[index] = static_cast<T>((gate * sigmoid) * up);
  }
}

} // namespace kernel
