// Standalone launcher for the hyper-connection tasks (hc_device_check.py): one block per task, as the MPK runtime
// runs them, on host buffers copied to and from the device. HC_BATCH, HC_MULT, HC_HIDDEN and HC_ITERS come
// from -D (prefixed: the task headers use BATCH and HIDDEN as template parameter names).
// The other V4.1 task headers first, as tasks/hopper/task_header.cuh includes them, so a helper name that clashes
// with theirs fails here and not only in the megakernel build.
#include "v41_packed_linear_hopper.cuh"
#include "v41_engram_hopper.cuh"
#include "v41_hc_hopper.cuh"

#include <cuda_runtime.h>

using kernel::bfloat16;

constexpr int BATCH_ = HC_BATCH, HC_ = HC_MULT, HIDDEN_ = HC_HIDDEN, ITERS_ = HC_ITERS;

constexpr int MIXES = (2 + HC_) * HC_;
constexpr size_t TRUNK = sizeof(bfloat16) * BATCH_ * HC_ * HIDDEN_, X = sizeof(bfloat16) * BATCH_ * HIDDEN_;
constexpr size_t MIX = sizeof(float) * BATCH_ * HC_, COMB = sizeof(float) * BATCH_ * HC_ * HC_;

__global__ void expand_kernel(void const *x, void *trunk, void *pre, int rows) {
  kernel::v41_hc_expand_hopper_impl<bfloat16, BATCH_, HC_, HIDDEN_>(x, trunk, pre, rows);
}
__global__ void pre_apply_kernel(void const *trunk, void const *pre, void *x, int rows) {
  kernel::v41_hc_pre_apply_hopper_impl<bfloat16, BATCH_, HC_, HIDDEN_>(trunk, pre, x, rows);
}
__global__ void pre_apply_norm_kernel(void const *trunk, void const *pre, void const *w, void *out, float eps,
                                      int rows) {
  kernel::v41_hc_pre_apply_norm_hopper_impl<bfloat16, BATCH_, HC_, HIDDEN_>(trunk, pre, w, out, eps, rows);
}
__global__ void prenorm_kernel(void const *trunk, void const *fn, void *mixes, float eps, int rows) {
  kernel::v41_hc_prenorm_hopper_impl<bfloat16, BATCH_, HC_, HIDDEN_, MIXES>(trunk, fn, mixes, eps, rows);
}
__global__ void split_kernel(void const *mixes, void const *scale, void const *base, void *pre, void *post,
                             void *comb, float pre_eps, float post_mult, int rows) {
  kernel::v41_hc_split_mixes_hopper_impl<BATCH_, HC_>(mixes, scale, base, pre, post, comb, pre_eps, post_mult, rows);
}
__global__ void sinkhorn_kernel(void const *in, void *out, float eps, int rows) {
  kernel::v41_hc_sinkhorn_hopper_impl<BATCH_, HC_, ITERS_>(in, out, eps, rows);
}
__global__ void post_kernel(void const *x, void const *trunk, void const *post, void const *comb, void *out,
                            int rows) {
  kernel::v41_hc_post_hopper_impl<bfloat16, BATCH_, HC_, HIDDEN_>(x, trunk, post, comb, out, rows);
}

template <bool NORM>
__global__ void post_pre_apply_kernel(void const *x, void const *trunk, void const *post, void const *comb,
                                      void const *pre, void const *w, void *out, void *y, float eps, int rows) {
  kernel::v41_hc_post_pre_apply_hopper_impl<bfloat16, BATCH_, HC_, HIDDEN_, NORM>(x, trunk, post, comb, pre, w, out,
                                                                                  y, eps, rows);
}

static void *up(void const *host, size_t bytes) {
  void *dev = nullptr;
  cudaMalloc(&dev, bytes);
  if (host != nullptr) {
    cudaMemcpy(dev, host, bytes, cudaMemcpyHostToDevice);
  }
  return dev;
}

static int down(void *host, void *dev, size_t bytes) {
  cudaMemcpy(host, dev, bytes, cudaMemcpyDeviceToHost);
  cudaFree(dev);
  return (int)cudaGetLastError();
}

extern "C" int hc_device_count() {
  int n = 0;
  return cudaGetDeviceCount(&n) == cudaSuccess ? n : 0;
}

extern "C" int hc_expand(void const *x, void *trunk, void *pre, int rows, int threads) {
  void *dx = up(x, X), *dt = up(trunk, TRUNK), *dp = up(pre, MIX);
  expand_kernel<<<1, threads>>>(dx, dt, dp, rows);
  cudaFree(dx);
  return down(trunk, dt, TRUNK) | down(pre, dp, MIX);
}

extern "C" int hc_pre_apply(void const *trunk, void const *pre, void *x, int rows, int threads) {
  void *dt = up(trunk, TRUNK), *dp = up(pre, MIX), *dx = up(x, X);
  pre_apply_kernel<<<1, threads>>>(dt, dp, dx, rows);
  cudaFree(dt);
  cudaFree(dp);
  return down(x, dx, X);
}

extern "C" int hc_pre_apply_norm(void const *trunk, void const *pre, void const *w, void *out, float eps, int rows,
                                 int threads) {
  void *dt = up(trunk, TRUNK), *dp = up(pre, MIX), *dw = up(w, sizeof(bfloat16) * HIDDEN_), *dout = up(out, X);
  pre_apply_norm_kernel<<<1, threads>>>(dt, dp, dw, dout, eps, rows);
  cudaFree(dt);
  cudaFree(dp);
  cudaFree(dw);
  return down(out, dout, X);
}

extern "C" int hc_prenorm(void const *trunk, void const *fn, void *mixes, float eps, int rows, int threads) {
  size_t const fn_bytes = sizeof(float) * MIXES * HC_ * HIDDEN_, out = sizeof(float) * BATCH_ * MIXES;
  void *dt = up(trunk, TRUNK), *df = up(fn, fn_bytes), *dm = up(mixes, out);
  prenorm_kernel<<<1, threads>>>(dt, df, dm, eps, rows);
  cudaFree(dt);
  cudaFree(df);
  return down(mixes, dm, out);
}

extern "C" int hc_split(void const *mixes, void const *scale, void const *base, void *pre, void *post, void *comb,
                        float pre_eps, float post_mult, int rows, int threads) {
  void *dm = up(mixes, sizeof(float) * BATCH_ * MIXES), *ds = up(scale, 3 * sizeof(float));
  void *db = up(base, sizeof(float) * MIXES);
  void *dpre = up(pre, MIX), *dpost = up(post, MIX), *dc = up(comb, COMB);
  split_kernel<<<1, threads>>>(dm, ds, db, dpre, dpost, dc, pre_eps, post_mult, rows);
  cudaFree(dm);
  cudaFree(ds);
  cudaFree(db);
  return down(pre, dpre, MIX) | down(post, dpost, MIX) | down(comb, dc, COMB);
}

// in place, as the plan's hc_sinkhorn reads and writes hc_comb
extern "C" int hc_sinkhorn(void *comb, float eps, int rows, int threads) {
  void *dc = up(comb, COMB);
  sinkhorn_kernel<<<1, threads>>>(dc, dc, eps, rows);
  return down(comb, dc, COMB);
}

// w null: post + pre_apply; else post + pre_apply + rmsnorm (patch 0022)
extern "C" int hc_post_pre_apply(void const *x, void const *trunk, void const *post, void const *comb,
                                 void const *pre, void const *w, void *out, void *y, float eps, int rows, int threads) {
  void *dx = up(x, X), *dt = up(trunk, TRUNK), *dp = up(post, MIX), *dc = up(comb, COMB), *dpre = up(pre, MIX);
  void *dw = w == nullptr ? nullptr : up(w, sizeof(bfloat16) * HIDDEN_), *dout = up(out, TRUNK), *dy = up(y, X);
  if (w == nullptr) {
    post_pre_apply_kernel<false><<<1, threads>>>(dx, dt, dp, dc, dpre, dw, dout, dy, eps, rows);
  } else {
    post_pre_apply_kernel<true><<<1, threads>>>(dx, dt, dp, dc, dpre, dw, dout, dy, eps, rows);
  }
  cudaFree(dx);
  cudaFree(dt);
  cudaFree(dp);
  cudaFree(dc);
  cudaFree(dpre);
  cudaFree(dw);
  return down(out, dout, TRUNK) | down(y, dy, X);
}

extern "C" int hc_post(void const *x, void const *trunk, void const *post, void const *comb, void *out, int rows,
                       int threads) {
  void *dx = up(x, X), *dt = up(trunk, TRUNK), *dp = up(post, MIX), *dc = up(comb, COMB), *dout = up(out, TRUNK);
  post_kernel<<<1, threads>>>(dx, dt, dp, dc, dout, rows);
  cudaFree(dx);
  cudaFree(dt);
  cudaFree(dp);
  cudaFree(dc);
  return down(out, dout, TRUNK);
}
