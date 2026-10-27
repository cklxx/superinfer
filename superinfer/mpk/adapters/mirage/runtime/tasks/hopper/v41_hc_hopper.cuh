// SuperInfer task for the copied Mirage runtime (Apache-2.0); see NOTICE.
#pragma once
#include "../common/utils.cuh"

// ============ DeepSeek-V4.1 hyper-connections, shifted form (builders/deepseek_v4_1.py _hc_site, _hc_post) ============
//
// The trunk is bf16 [BATCH, HC * HIDDEN]: HC residual streams. The mixes are fp32, as adapters/cpu/runtime.py keeps
// them between ops; each impl is that file's op of the same name, fp32 arithmetic, bf16 rounding on a bf16 store.
//
// expand     x [BATCH, HIDDEN]  ->  trunk (x on every stream), pre mix [BATCH, HC] one-hot on stream 0
// pre_apply  trunk, pre mix  ->  x [BATCH, HIDDEN] = sum_s pre[s] * trunk[s]
// pre_apply_norm  trunk, pre mix, weight bf16 [HIDDEN]  ->  rmsnorm(x): the sub-layer's attn_norm / ffn_norm as
//            pre_apply's epilogue (patch 0021; wire.py fuses an rmsnorm that is x's only reader)
// prenorm    trunk, fn fp32 [MIXES, HC * HIDDEN]  ->  mixes fp32 [BATCH, MIXES] = trunk @ fn^T * rsqrt(mean(trunk^2)
//            + eps); MIXES = (2 + HC) * HC
// prenorm_partial / split_partial  prenorm over G tasks, each a K slice: partial dots and squares, reduced by the
//            split (patch 0023; wire.py, MPK_HC_PRENORM_SPLIT)
// split      mixes, scale fp32 [3], base fp32 [MIXES]  ->  pre = sigmoid(m * scale0 + base) + pre_eps, post =
//            sigmoid(m * scale1 + base) * post_mult [BATCH, HC], comb = m * scale2 + base [BATCH, HC * HC]
// sinkhorn   comb  ->  comb: row softmax + eps, column normalise, then ITERS - 1 rounds of row and column
//            normalisation (sum + eps); one warp per batch row
// post       x, trunk, post mix, comb  ->  trunk' [BATCH, HC * HIDDEN], trunk'[o] = post[o] * x + sum_i comb[i][o] *
//            trunk[i]. trunk' must not alias trunk.
// post_pre_apply  post, then the next site's pre_apply (NORM: with its rmsnorm, as pre_apply_norm) on trunk', in one
//            task (patch 0022; wire.py fuses an hc_post the plan follows with that pre_apply): x' from the T-rounded
//            trunk' as a separate pre_apply would read it
// One task each, grid (1, 1, 1), any blockDim.x that is a multiple of 32; no shared memory.
// rows (default BATCH): the rows this step holds. A plan of BATCH > 1 rows (chunked prefill, DSpark verify) passes
// the step's tokens (patch 0019: min(BATCH, qo_indptr[1] - qo_indptr[0])), so a 1-token step computes one row; rows
// past it are left as they are, as their readers are bounded the same way.

namespace kernel {

template <typename T, int BATCH, int HC, int HIDDEN>
__device__ __forceinline__ void v41_hc_expand_hopper_impl(void const *x_ptr, void *trunk_ptr, void *pre_ptr,
                                                          int rows = BATCH) {
  T const *x = static_cast<T const *>(x_ptr);
  T *trunk = static_cast<T *>(trunk_ptr);
  float *pre = static_cast<float *>(pre_ptr);
  for (int i = threadIdx.x; i < rows * HC * HIDDEN; i += blockDim.x) {
    trunk[i] = x[(i / (HC * HIDDEN)) * HIDDEN + i % HIDDEN];
  }
  for (int i = threadIdx.x; i < rows * HC; i += blockDim.x) {
    pre[i] = i % HC == 0 ? 1.0f : 0.0f;
  }
}

template <typename T, int BATCH, int HC, int HIDDEN>
__device__ __forceinline__ void v41_hc_pre_apply_hopper_impl(void const *trunk_ptr, void const *pre_ptr,
                                                             void *x_ptr, int rows = BATCH) {
  T const *trunk = static_cast<T const *>(trunk_ptr);
  float const *pre = static_cast<float const *>(pre_ptr);
  T *x = static_cast<T *>(x_ptr);
  for (int i = threadIdx.x; i < rows * HIDDEN; i += blockDim.x) {
    int const b = i / HIDDEN, j = i % HIDDEN;
    float acc = 0.0f;
#pragma unroll
    for (int s = 0; s < HC; s++) {
      acc += pre[b * HC + s] * static_cast<float>(trunk[(b * HC + s) * HIDDEN + j]);
    }
    x[i] = T(acc);
  }
}

__device__ __forceinline__ float v41_hc_warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    v += __shfl_xor_sync(0xffffffff, v, o);
  }
  return v;
}

// x rounded to T as pre_apply stores it, then T(x * (rsqrt(mean(x^2) + eps) * w)) as rms_norm_hopper_impl: x goes to
// `out` first, every warp sums its squares there itself (no shared memory), then each thread scales the values it
// wrote.
template <typename T, int BATCH, int HC, int HIDDEN>
__device__ __forceinline__ void v41_hc_pre_apply_norm_hopper_impl(void const *trunk_ptr, void const *pre_ptr,
                                                                  void const *weight_ptr, void *out_ptr, float eps,
                                                                  int rows = BATCH) {
  T const *trunk = static_cast<T const *>(trunk_ptr);
  float const *pre = static_cast<float const *>(pre_ptr);
  T const *weight = static_cast<T const *>(weight_ptr);
  T *out = static_cast<T *>(out_ptr);
  int const lane = threadIdx.x % 32;
  for (int b = 0; b < rows; b++) {
    T *x = out + static_cast<size_t>(b) * HIDDEN;
    for (int j = threadIdx.x; j < HIDDEN; j += blockDim.x) {
      float acc = 0.0f;
#pragma unroll
      for (int s = 0; s < HC; s++) {
        acc += pre[b * HC + s] * static_cast<float>(trunk[(b * HC + s) * HIDDEN + j]);
      }
      x[j] = T(acc);
    }
    __syncthreads();
    float ss = 0.0f;
    for (int j = lane; j < HIDDEN; j += 32) {
      float const v = static_cast<float>(x[j]);
      ss += v * v;
    }
    float const rms = rsqrtf(v41_hc_warp_sum(ss) / float(HIDDEN) + eps);
    __syncthreads();  // every warp has read x before any thread overwrites it
    for (int j = threadIdx.x; j < HIDDEN; j += blockDim.x) {
      x[j] = T(static_cast<float>(x[j]) * (rms * static_cast<float>(weight[j])));
    }
  }
}

// One warp per mix; every warp also sums the squares itself, so the task needs no shared memory.
template <typename T, int BATCH, int HC, int HIDDEN, int MIXES>
__device__ __forceinline__ void v41_hc_prenorm_hopper_impl(void const *trunk_ptr, void const *fn_ptr,
                                                           void *mixes_ptr, float eps, int rows = BATCH) {
  constexpr int K = HC * HIDDEN;
  T const *trunk = static_cast<T const *>(trunk_ptr);
  float const *fn = static_cast<float const *>(fn_ptr);
  float *mixes = static_cast<float *>(mixes_ptr);
  int const warp = threadIdx.x / 32, lane = threadIdx.x % 32, warps = blockDim.x / 32;
  for (int b = 0; b < rows; b++) {
    T const *t = trunk + static_cast<size_t>(b) * K;
    float ss = 0.0f;
    for (int k = lane; k < K; k += 32) {
      float const v = static_cast<float>(t[k]);
      ss += v * v;
    }
    float const rms = rsqrtf(v41_hc_warp_sum(ss) / K + eps);
    for (int m = warp; m < MIXES; m += warps) {
      float const *f = fn + static_cast<size_t>(m) * K;
      float acc = 0.0f;
      for (int k = lane; k < K; k += 32) {
        acc += static_cast<float>(t[k]) * f[k];
      }
      acc = v41_hc_warp_sum(acc);
      if (lane == 0) {
        mixes[b * MIXES + m] = acc * rms;
      }
    }
  }
}

template <int BATCH, int HC>
__device__ __forceinline__ void v41_hc_split_mixes_hopper_impl(void const *mixes_ptr, void const *scale_ptr,
                                                               void const *base_ptr, void *pre_ptr, void *post_ptr,
                                                               void *comb_ptr, float pre_eps, float post_mult,
                                                               int rows = BATCH) {
  constexpr int MIXES = (2 + HC) * HC;
  float const *mixes = static_cast<float const *>(mixes_ptr);
  float const *scale = static_cast<float const *>(scale_ptr);
  float const *base = static_cast<float const *>(base_ptr);
  float *pre = static_cast<float *>(pre_ptr);
  float *post = static_cast<float *>(post_ptr);
  float *comb = static_cast<float *>(comb_ptr);
  for (int i = threadIdx.x; i < rows * MIXES; i += blockDim.x) {
    int const b = i / MIXES, m = i % MIXES;
    float const v = mixes[i];
    if (m < HC) {
      pre[b * HC + m] = 1.0f / (1.0f + expf(-(v * scale[0] + base[m]))) + pre_eps;
    } else if (m < 2 * HC) {
      post[b * HC + m - HC] = 1.0f / (1.0f + expf(-(v * scale[1] + base[m]))) * post_mult;
    } else {
      comb[b * HC * HC + m - 2 * HC] = v * scale[2] + base[m];
    }
  }
}

// prenorm, wide (patch 0023): G tasks, each a CHUNK = HC * HIDDEN / G slice of the trunk's K columns, write per row
// the slice's MIXES partial dots with fn and its partial sum of squares: partial [BATCH, G * (MIXES + 1)], task g's
// MIXES + 1 at column g * (MIXES + 1); the pointers come offset to the task's slice (MPK's (1, -1, -1) maps), the row
// strides are the full widths. One warp per mix, 16-byte fn loads; every warp sums the squares itself.
template <typename T, int BATCH, int HC, int HIDDEN, int MIXES, int G>
__device__ __forceinline__ void v41_hc_prenorm_partial_hopper_impl(void const *trunk_ptr, void const *fn_ptr,
                                                                   void *partial_ptr, int rows = BATCH) {
  constexpr int K = HC * HIDDEN, CHUNK = K / G, STRIDE = G * (MIXES + 1);
  static_assert(K % G == 0 && CHUNK % 4 == 0, "a slice is whole 16-byte fn loads");
  T const *trunk = static_cast<T const *>(trunk_ptr);
  float const *fn = static_cast<float const *>(fn_ptr);
  float *partial = static_cast<float *>(partial_ptr);
  int const warp = threadIdx.x / 32, lane = threadIdx.x % 32, warps = blockDim.x / 32;
  for (int b = 0; b < rows; b++) {
    T const *t = trunk + static_cast<size_t>(b) * K;
    float ss = 0.0f;
    for (int k = lane; k < CHUNK; k += 32) {
      float const v = static_cast<float>(t[k]);
      ss += v * v;
    }
    ss = v41_hc_warp_sum(ss);
    for (int m = warp; m < MIXES; m += warps) {
      float const *f = fn + static_cast<size_t>(m) * K;
      float acc = 0.0f;
      for (int k = 4 * lane; k < CHUNK; k += 128) {
        float4 const w = *reinterpret_cast<float4 const *>(f + k);
        acc += static_cast<float>(t[k]) * w.x + static_cast<float>(t[k + 1]) * w.y +
               static_cast<float>(t[k + 2]) * w.z + static_cast<float>(t[k + 3]) * w.w;
      }
      acc = v41_hc_warp_sum(acc);
      if (lane == 0) {
        partial[b * STRIDE + m] = acc;
      }
    }
    if (threadIdx.x == 0) {
      partial[b * STRIDE + MIXES] = ss;
    }
  }
}

// split, from prenorm's G partials (patch 0023): mixes[m] = sum_g dot[g][m] * rsqrt(sum_g ss[g] / K + eps), then
// split_mixes_impl's formulas. One warp per mix; every warp reduces the squares itself.
template <int BATCH, int HC, int HIDDEN, int G>
__device__ __forceinline__ void v41_hc_split_partial_hopper_impl(void const *partial_ptr, void const *scale_ptr,
                                                                 void const *base_ptr, void *pre_ptr, void *post_ptr,
                                                                 void *comb_ptr, float eps, float pre_eps,
                                                                 float post_mult, int rows = BATCH) {
  constexpr int K = HC * HIDDEN, MIXES = (2 + HC) * HC, STRIDE = G * (MIXES + 1);
  float const *partial = static_cast<float const *>(partial_ptr);
  float const *scale = static_cast<float const *>(scale_ptr);
  float const *base = static_cast<float const *>(base_ptr);
  float *pre = static_cast<float *>(pre_ptr);
  float *post = static_cast<float *>(post_ptr);
  float *comb = static_cast<float *>(comb_ptr);
  int const warp = threadIdx.x / 32, lane = threadIdx.x % 32, warps = blockDim.x / 32;
  for (int b = 0; b < rows; b++) {
    float const *p = partial + b * STRIDE;
    float ss = 0.0f;
    for (int g = lane; g < G; g += 32) {
      ss += p[g * (MIXES + 1) + MIXES];
    }
    float const rms = rsqrtf(v41_hc_warp_sum(ss) / K + eps);
    for (int m = warp; m < MIXES; m += warps) {
      float acc = 0.0f;
      for (int g = lane; g < G; g += 32) {
        acc += p[g * (MIXES + 1) + m];
      }
      acc = v41_hc_warp_sum(acc);
      if (lane == 0) {
        float const v = acc * rms;
        if (m < HC) {
          pre[b * HC + m] = 1.0f / (1.0f + expf(-(v * scale[0] + base[m]))) + pre_eps;
        } else if (m < 2 * HC) {
          post[b * HC + m - HC] = 1.0f / (1.0f + expf(-(v * scale[1] + base[m]))) * post_mult;
        } else {
          comb[b * HC * HC + m - 2 * HC] = v * scale[2] + base[m];
        }
      }
    }
  }
}

// comb[i][o] at i * HC + o: row i is input stream i (tile_kernels mhc/sinkhorn_cuda.py:34-52). One warp per batch
// row, lane i * HC + o holding comb[i][o]: a row's sums are shuffles within HC lanes, a column's across lanes HC
// apart, so an iteration is a few shuffles and two divisions instead of a thread's serial HC x HC: 16.4 -> 3.2 us,
// about a launch, for 20 iterations on a 4070 Ti (hc_device_check --time). Each lane reads its value before it
// writes, so out may alias in.
template <int BATCH, int HC, int ITERS>
__device__ __forceinline__ void v41_hc_sinkhorn_hopper_impl(void const *in_ptr, void *out_ptr, float eps,
                                                            int rows = BATCH) {
  static_assert(ITERS >= 1, "Sinkhorn needs an iteration");
  static_assert((HC & (HC - 1)) == 0 && HC * HC <= 32, "a power-of-two HC whose HC x HC fits a warp");
  float const *in = static_cast<float const *>(in_ptr);
  float *out = static_cast<float *>(out_ptr);
  int const warp = threadIdx.x / 32, lane = threadIdx.x % 32, warps = blockDim.x / 32;
  bool const mine = lane < HC * HC;
  for (int b = warp; b < rows; b += warps) {
    float c = mine ? in[b * HC * HC + lane] : 0.0f;
    float mx = c;
#pragma unroll
    for (int d = 1; d < HC; d <<= 1) {
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, d));
    }
    c = expf(c - mx);
    float sum = c;
#pragma unroll
    for (int d = 1; d < HC; d <<= 1) {
      sum += __shfl_xor_sync(0xffffffff, sum, d);
    }
    c = c / sum + eps;
    for (int it = 0; it < ITERS; it++) {
      if (it > 0) {
        sum = c;
#pragma unroll
        for (int d = 1; d < HC; d <<= 1) {
          sum += __shfl_xor_sync(0xffffffff, sum, d);
        }
        c = c / (sum + eps);
      }
      sum = c;
#pragma unroll
      for (int d = HC; d < HC * HC; d <<= 1) {
        sum += __shfl_xor_sync(0xffffffff, sum, d);
      }
      c = c / (sum + eps);
    }
    if (mine) {
      out[b * HC * HC + lane] = c;
    }
  }
}

template <typename T, int BATCH, int HC, int HIDDEN>
__device__ __forceinline__ void v41_hc_post_hopper_impl(void const *x_ptr, void const *trunk_ptr,
                                                        void const *post_ptr, void const *comb_ptr, void *out_ptr,
                                                        int rows = BATCH) {
  T const *x = static_cast<T const *>(x_ptr);
  T const *trunk = static_cast<T const *>(trunk_ptr);
  float const *post = static_cast<float const *>(post_ptr);
  float const *comb = static_cast<float const *>(comb_ptr);
  T *out = static_cast<T *>(out_ptr);
  for (int i = threadIdx.x; i < rows * HC * HIDDEN; i += blockDim.x) {
    int const b = i / (HC * HIDDEN), o = (i / HIDDEN) % HC, j = i % HIDDEN;
    float acc = post[b * HC + o] * static_cast<float>(x[b * HIDDEN + j]);
#pragma unroll
    for (int s = 0; s < HC; s++) {
      acc += comb[(b * HC + s) * HC + o] * static_cast<float>(trunk[(b * HC + s) * HIDDEN + j]);
    }
    out[i] = T(acc);
  }
}

template <typename T, int BATCH, int HC, int HIDDEN, bool NORM>
__device__ __forceinline__ void v41_hc_post_pre_apply_hopper_impl(void const *x_ptr, void const *trunk_ptr,
                                                                  void const *post_ptr, void const *comb_ptr,
                                                                  void const *pre_ptr, void const *weight_ptr,
                                                                  void *trunk_out_ptr, void *x_out_ptr, float eps,
                                                                  int rows = BATCH) {
  T const *x = static_cast<T const *>(x_ptr);
  T const *trunk = static_cast<T const *>(trunk_ptr);
  float const *post = static_cast<float const *>(post_ptr);
  float const *comb = static_cast<float const *>(comb_ptr);
  float const *pre = static_cast<float const *>(pre_ptr);
  T *trunk_out = static_cast<T *>(trunk_out_ptr);
  int const lane = threadIdx.x % 32;
  for (int b = 0; b < rows; b++) {
    T *y = static_cast<T *>(x_out_ptr) + static_cast<size_t>(b) * HIDDEN;
    for (int j = threadIdx.x; j < HIDDEN; j += blockDim.x) {
      float const xj = static_cast<float>(x[b * HIDDEN + j]);
      float acc = 0.0f;
#pragma unroll
      for (int o = 0; o < HC; o++) {
        float t = post[b * HC + o] * xj;
#pragma unroll
        for (int s = 0; s < HC; s++) {
          t += comb[(b * HC + s) * HC + o] * static_cast<float>(trunk[(b * HC + s) * HIDDEN + j]);
        }
        T const stored = T(t);
        trunk_out[(b * HC + o) * HIDDEN + j] = stored;
        acc += pre[b * HC + o] * static_cast<float>(stored);
      }
      y[j] = T(acc);
    }
    if constexpr (NORM) {
      T const *weight = static_cast<T const *>(weight_ptr);
      __syncthreads();
      float ss = 0.0f;
      for (int j = lane; j < HIDDEN; j += 32) {
        float const v = static_cast<float>(y[j]);
        ss += v * v;
      }
      float const rms = rsqrtf(v41_hc_warp_sum(ss) / float(HIDDEN) + eps);
      __syncthreads();  // every warp has read y before any thread overwrites it
      for (int j = threadIdx.x; j < HIDDEN; j += blockDim.x) {
        y[j] = T(static_cast<float>(y[j]) * (rms * static_cast<float>(weight[j])));
      }
    }
  }
}

} // namespace kernel
