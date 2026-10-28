// Standalone launcher for the hyper-connection tasks (hc_device_check.py): one block per task, as the MPK runtime
// runs them, on host buffers copied to and from the device. HC_BATCH, HC_MULT, HC_HIDDEN and HC_ITERS come
// from -D (prefixed: the task headers use BATCH and HIDDEN as template parameter names).
// The other V4.1 task headers first, as tasks/hopper/task_header.cuh includes them, so a helper name that clashes
// with theirs fails here and not only in the megakernel build.
#include "v41_packed_linear_hopper.cuh"
#include "v41_engram_hopper.cuh"
#include "v41_hc_hopper.cuh"

#include "harness_launch.cuh"
#include <cuda_runtime.h>

using kernel::bfloat16;

constexpr int BATCH_ = HC_BATCH, HC_ = HC_MULT, HIDDEN_ = HC_HIDDEN, ITERS_ = HC_ITERS, SPLIT_ = HC_SPLIT;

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

// the wide prenorm: task g of SPLIT_ gets its K slice and its partial columns, as MPK's (1, -1, -1) maps hand them
constexpr int CHUNK = HC_ * HIDDEN_ / SPLIT_;
__global__ void prenorm_partial_kernel(void const *trunk, void const *fn, void *partial, int rows) {
  int const g = blockIdx.x;
  kernel::v41_hc_prenorm_partial_hopper_impl<bfloat16, BATCH_, HC_, HIDDEN_, MIXES, SPLIT_>(
      static_cast<bfloat16 const *>(trunk) + g * CHUNK, static_cast<float const *>(fn) + g * CHUNK,
      static_cast<float *>(partial) + g * (MIXES + 1), rows);
}
__global__ void split_partial_kernel(void const *partial, void const *scale, void const *base, void *pre, void *post,
                                     void *comb, float eps, float pre_eps, float post_mult, int rows) {
  kernel::v41_hc_split_partial_hopper_impl<BATCH_, HC_, HIDDEN_, SPLIT_>(partial, scale, base, pre, post, comb, eps,
                                                                         pre_eps, post_mult, rows);
}

__global__ void split_partial_sinkhorn_kernel(void const *partial, void const *scale, void const *base, void *pre,
                                              void *post, void *comb, float eps, float pre_eps, float post_mult,
                                              float sk_eps, int rows) {
  kernel::v41_hc_split_partial_sinkhorn_hopper_impl<BATCH_, HC_, HIDDEN_, SPLIT_, ITERS_>(
      partial, scale, base, pre, post, comb, eps, pre_eps, post_mult, sk_eps, rows);
}
__global__ void split_sinkhorn_kernel(void const *mixes, void const *scale, void const *base, void *pre, void *post,
                                      void *comb, float pre_eps, float post_mult, float sk_eps, int rows) {
  kernel::v41_hc_split_sinkhorn_hopper_impl<BATCH_, HC_, ITERS_>(mixes, scale, base, pre, post, comb, pre_eps,
                                                                 post_mult, sk_eps, rows);
}

// one task per row (patch 0035): block b runs row b with BATCH 1, its operands offset to row b as MPK's (-1, 0, -1)
// maps hand them, and returns at once past the active rows (the task's row bound is then 0)
static bool g_row_tasks = false;
extern "C" void hc_row_tasks(int on) {
  g_row_tasks = on != 0;
}
template <class P> __device__ P *row_of(P *p, size_t n) {
  return p == nullptr ? p : static_cast<P *>(p) + blockIdx.x * n;
}
__global__ void pre_apply_norm_rows_kernel(void const *trunk, void const *pre, void const *w, void *out, float eps,
                                           int rows) {
  kernel::v41_hc_pre_apply_norm_hopper_impl<bfloat16, 1, HC_, HIDDEN_>(
      row_of(static_cast<bfloat16 const *>(trunk), HC_ * HIDDEN_), row_of(static_cast<float const *>(pre), HC_), w,
      row_of(static_cast<bfloat16 *>(out), HIDDEN_), eps, blockIdx.x < rows ? 1 : 0);
}
template <bool NORM>
__global__ void post_pre_apply_rows_kernel(void const *x, void const *trunk, void const *post, void const *comb,
                                           void const *pre, void const *w, void *out, void *y, float eps, int rows) {
  kernel::v41_hc_post_pre_apply_hopper_impl<bfloat16, 1, HC_, HIDDEN_, NORM>(
      row_of(static_cast<bfloat16 const *>(x), HIDDEN_), row_of(static_cast<bfloat16 const *>(trunk), HC_ * HIDDEN_),
      row_of(static_cast<float const *>(post), HC_), row_of(static_cast<float const *>(comb), HC_ * HC_),
      row_of(static_cast<float const *>(pre), HC_), w, row_of(static_cast<bfloat16 *>(out), HC_ * HIDDEN_),
      row_of(static_cast<bfloat16 *>(y), HIDDEN_), eps, blockIdx.x < rows ? 1 : 0);
}
__global__ void split_partial_rows_kernel(void const *partial, void const *scale, void const *base, void *pre,
                                          void *post, void *comb, float eps, float pre_eps, float post_mult, int rows) {
  kernel::v41_hc_split_partial_hopper_impl<1, HC_, HIDDEN_, SPLIT_>(
      row_of(static_cast<float const *>(partial), SPLIT_ * (MIXES + 1)), scale, base,
      row_of(static_cast<float *>(pre), HC_), row_of(static_cast<float *>(post), HC_),
      row_of(static_cast<float *>(comb), HC_ * HC_), eps, pre_eps, post_mult, blockIdx.x < rows ? 1 : 0);
}
__global__ void split_partial_sinkhorn_rows_kernel(void const *partial, void const *scale, void const *base, void *pre,
                                                   void *post, void *comb, float eps, float pre_eps, float post_mult,
                                                   float sk_eps, int rows) {
  kernel::v41_hc_split_partial_sinkhorn_hopper_impl<1, HC_, HIDDEN_, SPLIT_, ITERS_>(
      row_of(static_cast<float const *>(partial), SPLIT_ * (MIXES + 1)), scale, base,
      row_of(static_cast<float *>(pre), HC_), row_of(static_cast<float *>(post), HC_),
      row_of(static_cast<float *>(comb), HC_ * HC_), eps, pre_eps, post_mult, sk_eps, blockIdx.x < rows ? 1 : 0);
}
__global__ void split_sinkhorn_rows_kernel(void const *mixes, void const *scale, void const *base, void *pre,
                                           void *post, void *comb, float pre_eps, float post_mult, float sk_eps,
                                           int rows) {
  kernel::v41_hc_split_sinkhorn_hopper_impl<1, HC_, ITERS_>(
      row_of(static_cast<float const *>(mixes), MIXES), scale, base, row_of(static_cast<float *>(pre), HC_),
      row_of(static_cast<float *>(post), HC_), row_of(static_cast<float *>(comb), HC_ * HC_), pre_eps, post_mult,
      sk_eps, blockIdx.x < rows ? 1 : 0);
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
  SI_CUDA_LAUNCH(expand_kernel<<<1, threads>>>(dx, dt, dp, rows));
  cudaFree(dx);
  return down(trunk, dt, TRUNK) | down(pre, dp, MIX);
}

extern "C" int hc_pre_apply(void const *trunk, void const *pre, void *x, int rows, int threads) {
  void *dt = up(trunk, TRUNK), *dp = up(pre, MIX), *dx = up(x, X);
  SI_CUDA_LAUNCH(pre_apply_kernel<<<1, threads>>>(dt, dp, dx, rows));
  cudaFree(dt);
  cudaFree(dp);
  return down(x, dx, X);
}

extern "C" int hc_pre_apply_norm(void const *trunk, void const *pre, void const *w, void *out, float eps, int rows,
                                 int threads) {
  void *dt = up(trunk, TRUNK), *dp = up(pre, MIX), *dw = up(w, sizeof(bfloat16) * HIDDEN_), *dout = up(out, X);
  if (g_row_tasks) {
    SI_CUDA_LAUNCH(pre_apply_norm_rows_kernel<<<BATCH_, threads>>>(dt, dp, dw, dout, eps, rows));
  } else {
    SI_CUDA_LAUNCH(pre_apply_norm_kernel<<<1, threads>>>(dt, dp, dw, dout, eps, rows));
  }
  cudaFree(dt);
  cudaFree(dp);
  cudaFree(dw);
  return down(out, dout, X);
}

extern "C" int hc_prenorm(void const *trunk, void const *fn, void *mixes, float eps, int rows, int threads) {
  size_t const fn_bytes = sizeof(float) * MIXES * HC_ * HIDDEN_, out = sizeof(float) * BATCH_ * MIXES;
  void *dt = up(trunk, TRUNK), *df = up(fn, fn_bytes), *dm = up(mixes, out);
  SI_CUDA_LAUNCH(prenorm_kernel<<<1, threads>>>(dt, df, dm, eps, rows));
  cudaFree(dt);
  cudaFree(df);
  return down(mixes, dm, out);
}

// prenorm over SPLIT_ tasks, then the split from their partials (patch 0023)
// sk_eps >= 0: the split also runs Sinkhorn on its comb (patch 0034), with that eps
extern "C" int hc_prenorm_wide(void const *trunk, void const *fn, void const *scale, void const *base, void *pre,
                               void *post, void *comb, float eps, float pre_eps, float post_mult, float sk_eps,
                               int rows, int threads) {
  size_t const fn_bytes = sizeof(float) * MIXES * HC_ * HIDDEN_;
  void *dt = up(trunk, TRUNK), *df = up(fn, fn_bytes), *ds = up(scale, 3 * sizeof(float));
  void *db = up(base, sizeof(float) * MIXES), *dpart = up(nullptr, sizeof(float) * BATCH_ * SPLIT_ * (MIXES + 1));
  void *dpre = up(pre, MIX), *dpost = up(post, MIX), *dc = up(comb, COMB);
  SI_CUDA_LAUNCH(prenorm_partial_kernel<<<SPLIT_, threads>>>(dt, df, dpart, rows));
  int const blocks = g_row_tasks ? BATCH_ : 1;
  if (sk_eps >= 0.0f && g_row_tasks) {
    SI_CUDA_LAUNCH(split_partial_sinkhorn_rows_kernel<<<blocks, threads>>>(dpart, ds, db, dpre, dpost, dc, eps, pre_eps, post_mult,
                                                            sk_eps, rows));
  } else if (sk_eps >= 0.0f) {
    SI_CUDA_LAUNCH(split_partial_sinkhorn_kernel<<<1, threads>>>(dpart, ds, db, dpre, dpost, dc, eps, pre_eps, post_mult, sk_eps,
                                                  rows));
  } else if (g_row_tasks) {
    SI_CUDA_LAUNCH(split_partial_rows_kernel<<<blocks, threads>>>(dpart, ds, db, dpre, dpost, dc, eps, pre_eps, post_mult, rows));
  } else {
    SI_CUDA_LAUNCH(split_partial_kernel<<<1, threads>>>(dpart, ds, db, dpre, dpost, dc, eps, pre_eps, post_mult, rows));
  }
  cudaFree(dt);
  cudaFree(df);
  cudaFree(ds);
  cudaFree(db);
  cudaFree(dpart);
  return down(pre, dpre, MIX) | down(post, dpost, MIX) | down(comb, dc, COMB);
}

extern "C" int hc_split_sinkhorn(void const *mixes, void const *scale, void const *base, void *pre, void *post,
                                 void *comb, float pre_eps, float post_mult, float sk_eps, int rows, int threads) {
  void *dm = up(mixes, sizeof(float) * BATCH_ * MIXES), *ds = up(scale, 3 * sizeof(float));
  void *db = up(base, sizeof(float) * MIXES);
  void *dpre = up(pre, MIX), *dpost = up(post, MIX), *dc = up(comb, COMB);
  if (g_row_tasks) {
    SI_CUDA_LAUNCH(split_sinkhorn_rows_kernel<<<BATCH_, threads>>>(dm, ds, db, dpre, dpost, dc, pre_eps, post_mult, sk_eps, rows));
  } else {
    SI_CUDA_LAUNCH(split_sinkhorn_kernel<<<1, threads>>>(dm, ds, db, dpre, dpost, dc, pre_eps, post_mult, sk_eps, rows));
  }
  cudaFree(dm);
  cudaFree(ds);
  cudaFree(db);
  return down(pre, dpre, MIX) | down(post, dpost, MIX) | down(comb, dc, COMB);
}

extern "C" int hc_split(void const *mixes, void const *scale, void const *base, void *pre, void *post, void *comb,
                        float pre_eps, float post_mult, int rows, int threads) {
  void *dm = up(mixes, sizeof(float) * BATCH_ * MIXES), *ds = up(scale, 3 * sizeof(float));
  void *db = up(base, sizeof(float) * MIXES);
  void *dpre = up(pre, MIX), *dpost = up(post, MIX), *dc = up(comb, COMB);
  SI_CUDA_LAUNCH(split_kernel<<<1, threads>>>(dm, ds, db, dpre, dpost, dc, pre_eps, post_mult, rows));
  cudaFree(dm);
  cudaFree(ds);
  cudaFree(db);
  return down(pre, dpre, MIX) | down(post, dpost, MIX) | down(comb, dc, COMB);
}

// in place, as the plan's hc_sinkhorn reads and writes hc_comb
extern "C" int hc_sinkhorn(void *comb, float eps, int rows, int threads) {
  void *dc = up(comb, COMB);
  SI_CUDA_LAUNCH(sinkhorn_kernel<<<1, threads>>>(dc, dc, eps, rows));
  return down(comb, dc, COMB);
}

// w null: post + pre_apply; else post + pre_apply + rmsnorm (patch 0022)
extern "C" int hc_post_pre_apply(void const *x, void const *trunk, void const *post, void const *comb,
                                 void const *pre, void const *w, void *out, void *y, float eps, int rows, int threads) {
  void *dx = up(x, X), *dt = up(trunk, TRUNK), *dp = up(post, MIX), *dc = up(comb, COMB), *dpre = up(pre, MIX);
  void *dw = w == nullptr ? nullptr : up(w, sizeof(bfloat16) * HIDDEN_), *dout = up(out, TRUNK), *dy = up(y, X);
  if (w == nullptr && g_row_tasks) {
    SI_CUDA_LAUNCH(post_pre_apply_rows_kernel<false><<<BATCH_, threads>>>(dx, dt, dp, dc, dpre, dw, dout, dy, eps, rows));
  } else if (w == nullptr) {
    SI_CUDA_LAUNCH(post_pre_apply_kernel<false><<<1, threads>>>(dx, dt, dp, dc, dpre, dw, dout, dy, eps, rows));
  } else if (g_row_tasks) {
    SI_CUDA_LAUNCH(post_pre_apply_rows_kernel<true><<<BATCH_, threads>>>(dx, dt, dp, dc, dpre, dw, dout, dy, eps, rows));
  } else {
    SI_CUDA_LAUNCH(post_pre_apply_kernel<true><<<1, threads>>>(dx, dt, dp, dc, dpre, dw, dout, dy, eps, rows));
  }
  cudaFree(dx);
  cudaFree(dt);
  cudaFree(dp);
  cudaFree(dc);
  cudaFree(dpre);
  cudaFree(dw);
  return down(out, dout, TRUNK) | down(y, dy, X);
}

// MPK_HC_AR_POST (patch 0044): nvshmem_oneshot_allreduce_hc_post's per-column work as its tiles run it, a block per
// tile of AR_TILE columns with the tile's operand pointers, x standing in for the sum of the ranks' partials (the
// exchange is the oneshot allreduce's, unchanged), then the rmsnorm as v41_hc_norm's task (one per row with
// hc_row_tasks). Must give post_pre_apply[_norm]'s bytes.
constexpr int AR_TILE = 128;
static_assert(HIDDEN_ % AR_TILE == 0, "whole allreduce tiles");
__global__ void ar_post_tile_kernel(void const *x, void const *trunk, void const *post, void const *comb,
                                    void const *pre, void *out, void *y, int rows) {
  bfloat16 const *xt = static_cast<bfloat16 const *>(x) + blockIdx.x * AR_TILE;
  bfloat16 const *tt = static_cast<bfloat16 const *>(trunk) + blockIdx.x * AR_TILE;
  bfloat16 *ot = static_cast<bfloat16 *>(out) + blockIdx.x * AR_TILE;
  bfloat16 *yt = static_cast<bfloat16 *>(y) + blockIdx.x * AR_TILE;
  for (int i = threadIdx.x; i < rows * AR_TILE; i += blockDim.x) {
    int const b = i / AR_TILE, c = i % AR_TILE;
    float const sum = static_cast<float>(xt[b * HIDDEN_ + c]);
    float tv[HC_];
    for (int s = 0; s < HC_; s++) {
      tv[s] = static_cast<float>(tt[(b * HC_ + s) * HIDDEN_ + c]);
    }
    kernel::v41_hc_post_pre_apply_col<bfloat16, HC_>(static_cast<float>(bfloat16(sum)), tv,
                                                      static_cast<float const *>(post),
                                                      static_cast<float const *>(comb),
                                                      static_cast<float const *>(pre), b, ot + (b * HC_) * HIDDEN_ + c,
                                                      HIDDEN_, yt + b * HIDDEN_ + c);
  }
}
__global__ void hc_norm_kernel(void const *y, void const *w, void *out, float eps, int rows) {
  kernel::v41_hc_norm_hopper_impl<bfloat16, BATCH_, HIDDEN_>(y, w, out, eps, rows);
}
__global__ void hc_norm_rows_kernel(void const *y, void const *w, void *out, float eps, int rows) {
  kernel::v41_hc_norm_hopper_impl<bfloat16, 1, HIDDEN_>(row_of(static_cast<bfloat16 const *>(y), HIDDEN_), w,
                                                        row_of(static_cast<bfloat16 *>(out), HIDDEN_), eps,
                                                        blockIdx.x < rows ? 1 : 0);
}

// the norm task with its xq output (patch 0047): y [R, HIDDEN] in, out the rmsnorm, xq its FP8 rows
constexpr size_t XQ_ROW = kernel::v41_fp8_row_bytes(HIDDEN_);
__global__ void hc_norm_xq_kernel(void const *y, void const *w, void *out, void *xq, float eps, int rows) {
  kernel::v41_hc_norm_hopper_impl<bfloat16, BATCH_, HIDDEN_, 1>(y, w, out, eps, rows, xq);
}
__global__ void hc_norm_xq_rows_kernel(void const *y, void const *w, void *out, void *xq, float eps, int rows) {
  kernel::v41_hc_norm_hopper_impl<bfloat16, 1, HIDDEN_, 1>(row_of(static_cast<bfloat16 const *>(y), HIDDEN_), w,
                                                           row_of(static_cast<bfloat16 *>(out), HIDDEN_), eps,
                                                           blockIdx.x < rows ? 1 : 0,
                                                           row_of(static_cast<uint8_t *>(xq), XQ_ROW));
}
extern "C" int hc_norm_xq(void const *y, void const *w, void *out, void *xq, float eps, int rows, int threads) {
  void *dx = up(y, X), *dw = up(w, sizeof(bfloat16) * HIDDEN_), *dout = up(out, X), *dq = up(xq, BATCH_ * XQ_ROW);
  if (g_row_tasks) {
    SI_CUDA_LAUNCH(hc_norm_xq_rows_kernel<<<BATCH_, threads>>>(dx, dw, dout, dq, eps, rows));
  } else {
    SI_CUDA_LAUNCH(hc_norm_xq_kernel<<<1, threads>>>(dx, dw, dout, dq, eps, rows));
  }
  cudaFree(dx);
  cudaFree(dw);
  return down(out, dout, X) | down(xq, dq, BATCH_ * XQ_ROW);
}

extern "C" int hc_ar_post(void const *x, void const *trunk, void const *post, void const *comb, void const *pre,
                          void const *w, void *out, void *y, float eps, int rows, int threads) {
  void *dx = up(x, X), *dt = up(trunk, TRUNK), *dp = up(post, MIX), *dc = up(comb, COMB), *dpre = up(pre, MIX);
  void *dw = w == nullptr ? nullptr : up(w, sizeof(bfloat16) * HIDDEN_), *dout = up(out, TRUNK), *dy = up(y, X);
  void *dx2 = w == nullptr ? dy : up(y, X);  // the tiles' x, the norm's input
  SI_CUDA_LAUNCH(ar_post_tile_kernel<<<HIDDEN_ / AR_TILE, threads>>>(dx, dt, dp, dc, dpre, dout, dx2, rows));
  if (w != nullptr && g_row_tasks) {
    SI_CUDA_LAUNCH(hc_norm_rows_kernel<<<BATCH_, threads>>>(dx2, dw, dy, eps, rows));
  } else if (w != nullptr) {
    SI_CUDA_LAUNCH(hc_norm_kernel<<<1, threads>>>(dx2, dw, dy, eps, rows));
  }
  for (void *p : {dx, dt, dp, dc, dpre, dw}) {
    cudaFree(p);
  }
  if (dx2 != dy) {
    cudaFree(dx2);
  }
  return down(out, dout, TRUNK) | down(y, dy, X);
}

extern "C" int hc_post(void const *x, void const *trunk, void const *post, void const *comb, void *out, int rows,
                       int threads) {
  void *dx = up(x, X), *dt = up(trunk, TRUNK), *dp = up(post, MIX), *dc = up(comb, COMB), *dout = up(out, TRUNK);
  SI_CUDA_LAUNCH(post_kernel<<<1, threads>>>(dx, dt, dp, dc, dout, rows));
  cudaFree(dx);
  cudaFree(dt);
  cudaFree(dp);
  cudaFree(dc);
  return down(out, dout, TRUNK);
}

// --time: kernel-only microseconds per launch of each task at `rows`, on device buffers (zeros; the tasks' time does
// not depend on the values), after a warm-up that brings the card out of its idle clocks (an idle card runs a 1-CTA
// kernel ~8x slower). us[] in the order of HC_TIME_TASKS in hc_device_check.py.
__global__ void spin_kernel(long long cycles) {
  long long const t = clock64();
  while (clock64() - t < cycles) {
  }
}

// --cold: every timed launch starts from a flushed L2 (a write of twice the card's L2 between launches, outside the
// timed span), as a task whose operands were last touched a layer ago finds them
static bool g_cold = false;
static void *g_flush = nullptr;
static size_t g_flush_bytes = 0;
extern "C" void hc_cold(int on) {
  g_cold = on != 0;
}

// the best of 5 runs of `reps` launches, each after ~20 ms of spinning, so the clocks have not dropped in between;
// cold, the mean of `reps` launches each timed alone after an L2 flush
template <class F> static float time_us(F launch, int reps) {
  cudaEvent_t a, b;
  cudaEventCreate(&a);
  cudaEventCreate(&b);
  float best = 1e30f;
  if (g_cold && g_flush == nullptr) {
    int dev = 0, l2 = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev);
    g_flush_bytes = 2 * (size_t)l2;
    cudaMalloc(&g_flush, g_flush_bytes);
  }
  for (int run = 0; run < 5; run++) {
    for (int i = 0; i < 10; i++) {
      SI_CUDA_LAUNCH(spin_kernel<<<1, 32>>>(5000000));
    }
    launch();
    cudaDeviceSynchronize();
    float ms = 0.0f;
    if (g_cold) {
      for (int i = 0; i < reps; i++) {
        cudaMemsetAsync(g_flush, i & 0xff, g_flush_bytes);
        cudaEventRecord(a);
        launch();
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float one = 0.0f;
        cudaEventElapsedTime(&one, a, b);
        ms += one;
      }
    } else {
      cudaEventRecord(a);
      for (int i = 0; i < reps; i++) {
        launch();
      }
      cudaEventRecord(b);
      cudaEventSynchronize(b);
      cudaEventElapsedTime(&ms, a, b);
    }
    best = fminf(best, 1e3f * ms / reps);
  }
  cudaEventDestroy(a);
  cudaEventDestroy(b);
  return best;
}

static void *zeros(size_t bytes) {
  void *p = nullptr;
  cudaMalloc(&p, bytes);
  cudaMemset(p, 0, bytes);
  return p;
}

extern "C" int hc_time(float *us, int rows, int threads, int reps) {
  void *t = zeros(TRUNK), *t2 = zeros(TRUNK), *x = zeros(X), *y = zeros(X), *w = zeros(sizeof(bfloat16) * HIDDEN_);
  void *pre = zeros(MIX), *post = zeros(MIX), *comb = zeros(COMB), *mixes = zeros(sizeof(float) * BATCH_ * MIXES);
  void *fn = zeros(sizeof(float) * MIXES * HC_ * HIDDEN_), *scale = zeros(3 * sizeof(float));
  void *base = zeros(sizeof(float) * MIXES), *part = zeros(sizeof(float) * BATCH_ * SPLIT_ * (MIXES + 1));
  for (int i = 0; i < 100; i++) {
    SI_CUDA_LAUNCH(spin_kernel<<<1, 32>>>(5000000));
  }
  cudaDeviceSynchronize();
  int n = 0;
  us[n++] = time_us([&] { SI_CUDA_LAUNCH(pre_apply_kernel<<<1, threads>>>(t, pre, x, rows)); }, reps);
  us[n++] = time_us([&] {
    if (g_row_tasks) {
      SI_CUDA_LAUNCH(pre_apply_norm_rows_kernel<<<BATCH_, threads>>>(t, pre, w, x, 1e-6f, rows));
    } else {
      SI_CUDA_LAUNCH(pre_apply_norm_kernel<<<1, threads>>>(t, pre, w, x, 1e-6f, rows));
    }
  }, reps);
  us[n++] = time_us([&] { SI_CUDA_LAUNCH(prenorm_kernel<<<1, threads>>>(t, fn, mixes, 1e-6f, rows)); }, reps);
  us[n++] = time_us([&] { SI_CUDA_LAUNCH(prenorm_partial_kernel<<<SPLIT_, threads>>>(t, fn, part, rows)); }, reps);
  us[n++] = time_us([&] { SI_CUDA_LAUNCH(split_kernel<<<1, threads>>>(mixes, scale, base, pre, post, comb, 0.0f, 2.0f, rows)); },
                    reps);
  us[n++] = time_us([&] {
    SI_CUDA_LAUNCH(split_partial_kernel<<<1, threads>>>(part, scale, base, pre, post, comb, 1e-6f, 0.0f, 2.0f, rows));
  }, reps);
  us[n++] = time_us([&] { SI_CUDA_LAUNCH(sinkhorn_kernel<<<1, threads>>>(comb, comb, 1e-6f, rows)); }, reps);
  us[n++] = time_us([&] {
    if (g_row_tasks) {
      SI_CUDA_LAUNCH(split_partial_sinkhorn_rows_kernel<<<BATCH_, threads>>>(part, scale, base, pre, post, comb, 1e-6f, 0.0f, 2.0f,
                                                              1e-6f, rows));
    } else {
      SI_CUDA_LAUNCH(split_partial_sinkhorn_kernel<<<1, threads>>>(part, scale, base, pre, post, comb, 1e-6f, 0.0f, 2.0f, 1e-6f,
                                                    rows));
    }
  }, reps);
  us[n++] = time_us([&] { SI_CUDA_LAUNCH(post_kernel<<<1, threads>>>(x, t, post, comb, t2, rows)); }, reps);
  us[n++] = time_us([&] {
    if (g_row_tasks) {
      SI_CUDA_LAUNCH(post_pre_apply_rows_kernel<true><<<BATCH_, threads>>>(x, t, post, comb, pre, w, t2, y, 1e-6f, rows));
    } else {
      SI_CUDA_LAUNCH(post_pre_apply_kernel<true><<<1, threads>>>(x, t, post, comb, pre, w, t2, y, 1e-6f, rows));
    }
  }, reps);
  for (void *p : {t, t2, x, y, w, pre, post, comb, mixes, fn, scale, base, part}) {
    cudaFree(p);
  }
  return (int)cudaGetLastError();
}
