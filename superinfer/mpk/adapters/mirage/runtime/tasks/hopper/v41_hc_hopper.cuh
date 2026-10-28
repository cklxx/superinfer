// SuperInfer task for the copied Mirage runtime (Apache-2.0); see NOTICE.
#pragma once
#include "../common/utils.cuh"
#include "v41_packed_linear_hopper.cuh"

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
// split_sinkhorn  split (or split_partial), then sinkhorn on its comb, one task (patch 0034)
// post       x, trunk, post mix, comb  ->  trunk' [BATCH, HC * HIDDEN], trunk'[o] = post[o] * x + sum_i comb[i][o] *
//            trunk[i]. trunk' must not alias trunk.
// post_pre_apply  post, then the next site's pre_apply (NORM: with its rmsnorm, as pre_apply_norm) on trunk', in one
//            task (patch 0022; wire.py fuses an hc_post the plan follows with that pre_apply): x' from the T-rounded
//            trunk' as a separate pre_apply would read it
// post_pre_apply_col / norm  post_pre_apply per column in the oneshot allreduce's tiles, then its rmsnorm as its own
//            task (patch 0044, wire.py MPK_HC_AR_POST): the same bits as post_pre_apply_norm
// One task each, grid (1, 1, 1), any blockDim.x that is a multiple of 32; no shared memory. The elementwise tasks
// (pre_apply, post and their fusions) take 8 lanes of hidden per thread in 16-byte loads and stores.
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

__device__ __forceinline__ float v41_hc_warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    v += __shfl_xor_sync(0xffffffff, v, o);
  }
  return v;
}

// 8 consecutive T (16 bytes) to and from fp32: the wide tasks' loads and stores
template <typename T>
__device__ __forceinline__ void v41_hc_load8(T const *p, float (&v)[8]) {
  static_assert(sizeof(T) == 2, "8 x T is one 16-byte load");
  uint4 const u = *reinterpret_cast<uint4 const *>(p);
  T const *t = reinterpret_cast<T const *>(&u);
#pragma unroll
  for (int e = 0; e < 8; e++) {
    v[e] = static_cast<float>(t[e]);
  }
}

template <typename T>
__device__ __forceinline__ void v41_hc_store8(T *p, float const (&v)[8]) {
  uint4 u;
  T *t = reinterpret_cast<T *>(&u);
#pragma unroll
  for (int e = 0; e < 8; e++) {
    t[e] = T(v[e]);
  }
  *reinterpret_cast<uint4 *>(p) = u;
}

// rmsnorm of the row y (HIDDEN values of T) into out, as rms_norm_hopper_impl: every warp sums the squares itself
// (no shared memory), then each thread scales its 8-lane vectors. out may be y (v41_hc_norm_row).
// XQ (patch 0047): also act_quant of the stored row into xq, an FP8 row (v41_fp8_row_bytes(HIDDEN)): a quad of
// lanes holds one 32-group, and a warp's 256 values are whole groups (HIDDEN % 256 == 0: its lanes go together).
template <typename T, int HIDDEN, int XQ = 0>
__device__ __forceinline__ void v41_hc_norm_row_to(T const *y, T *out, T const *weight, float eps,
                                                   uint8_t *xq = nullptr) {
  static_assert(!XQ || HIDDEN % 256 == 0, "xq: a warp's 8-value vectors cover whole 32-groups");
  int const lane = threadIdx.x % 32;
  __syncthreads();
  float ss = 0.0f;
  for (int j = 8 * lane; j < HIDDEN; j += 8 * 32) {
    float v[8];
    v41_hc_load8(y + j, v);
#pragma unroll
    for (int e = 0; e < 8; e++) {
      ss += v[e] * v[e];
    }
  }
  float const rms = rsqrtf(v41_hc_warp_sum(ss) / float(HIDDEN) + eps);
  __syncthreads();  // every warp has read y before any thread overwrites it
  for (int j = 8 * threadIdx.x; j < HIDDEN; j += 8 * blockDim.x) {
    float v[8], w[8];
    v41_hc_load8(y + j, v);
    v41_hc_load8(weight + j, w);
#pragma unroll
    for (int e = 0; e < 8; e++) {
      v[e] *= rms * w[e];
    }
    v41_hc_store8(out + j, v);
    if constexpr (XQ) { // the values as stored
#pragma unroll
      for (int e = 0; e < 8; e++) {
        v[e] = static_cast<float>(T(v[e]));
      }
      uint32_t scale;
      *reinterpret_cast<uint2 *>(xq + j) = v41_fp8_quant8(v, scale);
      if (lane % 4 == 0) {
        xq[HIDDEN + j / 32] = static_cast<uint8_t>(scale);
      }
    }
  }
}

// the row y, written by this block, normed in place
template <typename T, int HIDDEN>
__device__ __forceinline__ void v41_hc_norm_row(T *y, T const *weight, float eps) {
  v41_hc_norm_row_to<T, HIDDEN>(y, y, weight, eps);
}

// norm (patch 0044): the rmsnorm of the x an allreduce's tiles wrote (v41_hc_post_pre_apply_col), the same code as
// post_pre_apply's NORM epilogue, so its output has the same bits. y and out [BATCH, HIDDEN] T, weight [HIDDEN] T.
// XQ (patch 0047, MPK_MOE_MMA=fp8): xq uint8 [BATCH, v41_fp8_row_bytes(HIDDEN)], out's FP8 rows for the routed W13.
template <typename T, int BATCH, int HIDDEN, int XQ = 0>
__device__ __forceinline__ void v41_hc_norm_hopper_impl(void const *y_ptr, void const *weight_ptr, void *out_ptr,
                                                        float eps, int rows = BATCH, void *xq_ptr = nullptr) {
  static_assert(HIDDEN % 8 == 0, "whole 16-byte vectors");
  for (int b = 0; b < rows; b++) {
    v41_hc_norm_row_to<T, HIDDEN, XQ>(static_cast<T const *>(y_ptr) + static_cast<size_t>(b) * HIDDEN,
                                      static_cast<T *>(out_ptr) + static_cast<size_t>(b) * HIDDEN,
                                      static_cast<T const *>(weight_ptr), eps,
                                      XQ ? static_cast<uint8_t *>(xq_ptr) + static_cast<size_t>(b) *
                                                                                v41_fp8_row_bytes(HIDDEN)
                                         : nullptr);
  }
}

// pre_apply's sum over the streams for 8 lanes of hidden at j, rounded to T as stored
template <typename T, int HC, int HIDDEN>
__device__ __forceinline__ void v41_hc_pre_apply8(T const *trunk, float const *pre, int b, int j, float (&acc)[8]) {
  float t[8];
#pragma unroll
  for (int e = 0; e < 8; e++) {
    acc[e] = 0.0f;
  }
#pragma unroll
  for (int s = 0; s < HC; s++) {
    v41_hc_load8(trunk + (b * HC + s) * HIDDEN + j, t);
#pragma unroll
    for (int e = 0; e < 8; e++) {
      acc[e] += pre[b * HC + s] * t[e];
    }
  }
#pragma unroll
  for (int e = 0; e < 8; e++) {
    acc[e] = static_cast<float>(T(acc[e]));
  }
}

template <typename T, int BATCH, int HC, int HIDDEN>
__device__ __forceinline__ void v41_hc_pre_apply_hopper_impl(void const *trunk_ptr, void const *pre_ptr,
                                                             void *x_ptr, int rows = BATCH) {
  static_assert(HIDDEN % 8 == 0, "whole 16-byte vectors");
  T const *trunk = static_cast<T const *>(trunk_ptr);
  float const *pre = static_cast<float const *>(pre_ptr);
  T *x = static_cast<T *>(x_ptr);
  for (int b = 0; b < rows; b++) {
    for (int j = 8 * threadIdx.x; j < HIDDEN; j += 8 * blockDim.x) {
      float acc[8];
      v41_hc_pre_apply8<T, HC, HIDDEN>(trunk, pre, b, j, acc);
      v41_hc_store8(x + b * HIDDEN + j, acc);
    }
  }
}

// x rounded to T as pre_apply stores it goes to `out`, then v41_hc_norm_row: T(x * (rsqrt(mean(x^2) + eps) * w)).
template <typename T, int BATCH, int HC, int HIDDEN>
__device__ __forceinline__ void v41_hc_pre_apply_norm_hopper_impl(void const *trunk_ptr, void const *pre_ptr,
                                                                  void const *weight_ptr, void *out_ptr, float eps,
                                                                  int rows = BATCH) {
  static_assert(HIDDEN % 8 == 0, "whole 16-byte vectors");
  T const *trunk = static_cast<T const *>(trunk_ptr);
  float const *pre = static_cast<float const *>(pre_ptr);
  T *out = static_cast<T *>(out_ptr);
  for (int b = 0; b < rows; b++) {
    T *x = out + static_cast<size_t>(b) * HIDDEN;
    for (int j = 8 * threadIdx.x; j < HIDDEN; j += 8 * blockDim.x) {
      float acc[8];
      v41_hc_pre_apply8<T, HC, HIDDEN>(trunk, pre, b, j, acc);
      v41_hc_store8(x + j, acc);
    }
    v41_hc_norm_row<T, HIDDEN>(x, static_cast<T const *>(weight_ptr), eps);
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
// strides are the full widths. One warp per mix, 16-byte fn loads, each serving every row (fn is read once per task,
// not once per row); warp b % warps sums row b's squares.
template <typename T, int BATCH, int HC, int HIDDEN, int MIXES, int G>
__device__ __forceinline__ void v41_hc_prenorm_partial_hopper_impl(void const *trunk_ptr, void const *fn_ptr,
                                                                   void *partial_ptr, int rows = BATCH) {
  constexpr int K = HC * HIDDEN, CHUNK = K / G, STRIDE = G * (MIXES + 1);
  static_assert(K % G == 0 && CHUNK % 4 == 0, "a slice is whole 16-byte fn loads");
  T const *trunk = static_cast<T const *>(trunk_ptr);
  float const *fn = static_cast<float const *>(fn_ptr);
  float *partial = static_cast<float *>(partial_ptr);
  int const warp = threadIdx.x / 32, lane = threadIdx.x % 32, warps = blockDim.x / 32;
  for (int m = warp; m < MIXES; m += warps) {
    float const *f = fn + static_cast<size_t>(m) * K;
    float acc[BATCH];
#pragma unroll
    for (int b = 0; b < BATCH; b++) {
      acc[b] = 0.0f;
    }
    for (int k = 4 * lane; k < CHUNK; k += 128) {
      float4 const w = *reinterpret_cast<float4 const *>(f + k);
#pragma unroll
      for (int b = 0; b < BATCH; b++) {
        if (b < rows) {
          T x[4];
          *reinterpret_cast<uint2 *>(x) = *reinterpret_cast<uint2 const *>(trunk + static_cast<size_t>(b) * K + k);
          acc[b] += static_cast<float>(x[0]) * w.x + static_cast<float>(x[1]) * w.y +
                    static_cast<float>(x[2]) * w.z + static_cast<float>(x[3]) * w.w;
        }
      }
    }
#pragma unroll
    for (int b = 0; b < BATCH; b++) {
      if (b < rows) {
        float const dot = v41_hc_warp_sum(acc[b]);
        if (lane == 0) {
          partial[b * STRIDE + m] = dot;
        }
      }
    }
  }
  for (int b = warp; b < rows; b += warps) {
    T const *t = trunk + static_cast<size_t>(b) * K;
    float ss = 0.0f;
    for (int k = lane; k < CHUNK; k += 32) {
      float const v = static_cast<float>(t[k]);
      ss += v * v;
    }
    ss = v41_hc_warp_sum(ss);
    if (lane == 0) {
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

// split (from the mixes, or from the wide prenorm's partials), then Sinkhorn on its comb in place, in one task
// (patch 0034; wire.py fuses an hc_split_mixes the plan follows with hc_sinkhorn): the block synchronises between them
template <int BATCH, int HC, int ITERS>
__device__ __forceinline__ void v41_hc_split_sinkhorn_hopper_impl(void const *mixes_ptr, void const *scale_ptr,
                                                                  void const *base_ptr, void *pre_ptr, void *post_ptr,
                                                                  void *comb_ptr, float pre_eps, float post_mult,
                                                                  float sinkhorn_eps, int rows = BATCH) {
  v41_hc_split_mixes_hopper_impl<BATCH, HC>(mixes_ptr, scale_ptr, base_ptr, pre_ptr, post_ptr, comb_ptr, pre_eps,
                                            post_mult, rows);
  __syncthreads();
  v41_hc_sinkhorn_hopper_impl<BATCH, HC, ITERS>(comb_ptr, comb_ptr, sinkhorn_eps, rows);
}

template <int BATCH, int HC, int HIDDEN, int G, int ITERS>
__device__ __forceinline__ void v41_hc_split_partial_sinkhorn_hopper_impl(
    void const *partial_ptr, void const *scale_ptr, void const *base_ptr, void *pre_ptr, void *post_ptr,
    void *comb_ptr, float eps, float pre_eps, float post_mult, float sinkhorn_eps, int rows = BATCH) {
  v41_hc_split_partial_hopper_impl<BATCH, HC, HIDDEN, G>(partial_ptr, scale_ptr, base_ptr, pre_ptr, post_ptr,
                                                         comb_ptr, eps, pre_eps, post_mult, rows);
  __syncthreads();
  v41_hc_sinkhorn_hopper_impl<BATCH, HC, ITERS>(comb_ptr, comb_ptr, sinkhorn_eps, rows);
}

template <typename T, int BATCH, int HC, int HIDDEN>
__device__ __forceinline__ void v41_hc_post_hopper_impl(void const *x_ptr, void const *trunk_ptr,
                                                        void const *post_ptr, void const *comb_ptr, void *out_ptr,
                                                        int rows = BATCH) {
  static_assert(HIDDEN % 8 == 0, "whole 16-byte vectors");
  T const *x = static_cast<T const *>(x_ptr);
  T const *trunk = static_cast<T const *>(trunk_ptr);
  float const *post = static_cast<float const *>(post_ptr);
  float const *comb = static_cast<float const *>(comb_ptr);
  T *out = static_cast<T *>(out_ptr);
  for (int b = 0; b < rows; b++) {
    for (int j = 8 * threadIdx.x; j < HIDDEN; j += 8 * blockDim.x) {
      float xv[8], tv[HC][8];
      v41_hc_load8(x + b * HIDDEN + j, xv);
#pragma unroll
      for (int s = 0; s < HC; s++) {
        v41_hc_load8(trunk + (b * HC + s) * HIDDEN + j, tv[s]);
      }
#pragma unroll
      for (int o = 0; o < HC; o++) {
        float t[8];
#pragma unroll
        for (int e = 0; e < 8; e++) {
          t[e] = post[b * HC + o] * xv[e];
#pragma unroll
          for (int s = 0; s < HC; s++) {
            t[e] += comb[(b * HC + s) * HC + o] * tv[s][e];
          }
        }
        v41_hc_store8(out + (b * HC + o) * HIDDEN + j, t);
      }
    }
  }
}

// post_pre_apply of one column of row b from that column's x, trunk[s] at tv[s] (patch 0044: an allreduce tile runs
// it on each column it sums, nvshmem_oneshot_allreduce_hc_post): lane e's arithmetic in
// v41_hc_post_pre_apply_hopper_impl, so trunk' (trunk_out[o * stride]) and y (*y, before the norm) are the same bits.
template <typename T, int HC>
__device__ __forceinline__ void v41_hc_post_pre_apply_col(float xv, float const (&tv)[HC], float const *post,
                                                          float const *comb, float const *pre, int b, T *trunk_out,
                                                          size_t stride, T *y) {
  float acc = 0.0f;
#pragma unroll
  for (int o = 0; o < HC; o++) {
    float t = post[b * HC + o] * xv;
#pragma unroll
    for (int s = 0; s < HC; s++) {
      t += comb[(b * HC + s) * HC + o] * tv[s];
    }
    t = static_cast<float>(T(t));  // as stored: the pre_apply reads trunk'
    acc += pre[b * HC + o] * t;
    trunk_out[o * stride] = T(t);
  }
  *y = T(acc);
}

template <typename T, int BATCH, int HC, int HIDDEN, bool NORM>
__device__ __forceinline__ void v41_hc_post_pre_apply_hopper_impl(void const *x_ptr, void const *trunk_ptr,
                                                                  void const *post_ptr, void const *comb_ptr,
                                                                  void const *pre_ptr, void const *weight_ptr,
                                                                  void *trunk_out_ptr, void *x_out_ptr, float eps,
                                                                  int rows = BATCH) {
  static_assert(HIDDEN % 8 == 0, "whole 16-byte vectors");
  T const *x = static_cast<T const *>(x_ptr);
  T const *trunk = static_cast<T const *>(trunk_ptr);
  float const *post = static_cast<float const *>(post_ptr);
  float const *comb = static_cast<float const *>(comb_ptr);
  float const *pre = static_cast<float const *>(pre_ptr);
  T *trunk_out = static_cast<T *>(trunk_out_ptr);
  for (int b = 0; b < rows; b++) {
    T *y = static_cast<T *>(x_out_ptr) + static_cast<size_t>(b) * HIDDEN;
    for (int j = 8 * threadIdx.x; j < HIDDEN; j += 8 * blockDim.x) {
      float xv[8], tv[HC][8], acc[8];
      v41_hc_load8(x + b * HIDDEN + j, xv);
#pragma unroll
      for (int s = 0; s < HC; s++) {
        v41_hc_load8(trunk + (b * HC + s) * HIDDEN + j, tv[s]);
      }
#pragma unroll
      for (int e = 0; e < 8; e++) {
        acc[e] = 0.0f;
      }
#pragma unroll
      for (int o = 0; o < HC; o++) {
        float t[8];
#pragma unroll
        for (int e = 0; e < 8; e++) {
          t[e] = post[b * HC + o] * xv[e];
#pragma unroll
          for (int s = 0; s < HC; s++) {
            t[e] += comb[(b * HC + s) * HC + o] * tv[s][e];
          }
          t[e] = static_cast<float>(T(t[e]));  // as stored: the pre_apply reads trunk'
          acc[e] += pre[b * HC + o] * t[e];
        }
        v41_hc_store8(trunk_out + (b * HC + o) * HIDDEN + j, t);
      }
      v41_hc_store8(y + j, acc);
    }
    if constexpr (NORM) {
      v41_hc_norm_row<T, HIDDEN>(y, static_cast<T const *>(weight_ptr), eps);
    }
  }
}

} // namespace kernel
