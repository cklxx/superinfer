// Standalone launcher for the V4.1 packed operand tasks (moe_device_check.py): v41_moe_packed (routed experts, FP4,
// W13 and W2) and v41_linear_packed (FP8, with and without residual), one block per task on the grids wire.py gives
// them (the MoE (expert stride, column tasks), the linear (column tasks)), at BATCH = 1, 4 and 8, on host buffers
// copied to and from the device. The SwiGLU epilogue (ACT, patch 0027): the MoE's W13 on whole experts, a task's
// gate rows from its column task (grid.y), and the linear on rows interleaved per task [gate | up]. MOE_* and LIN_*
// come from -D; MOE_AQ=1 builds the routed W13 + SwiGLU and W2 + combine with act_quant (patch 0045).
#include "v41_packed_linear_hopper.cuh"

#include "harness_launch.cuh"
#include <cuda_runtime.h>
#include <chrono>

using kernel::bfloat16;

constexpr int HID = MOE_HIDDEN, INTER = MOE_INTER, EXPERTS = MOE_EXPERTS, TOPK = MOE_TOPK;
constexpr int LO = MOE_LO, LOCAL = MOE_LOCAL, ROWS = 64, LK = LIN_K, LN = LIN_N;
#ifndef MOE_AQ
#define MOE_AQ 0
#endif
#ifndef MOE_FP8
#define MOE_FP8 0  // 1: the SwiGLU W13 reads x as FP8 rows (v41_fp8_row_bytes), patch 0047
#endif
#ifndef MOE_SPLIT
#define MOE_SPLIT 0  // 1: also the SwiGLU W13 at MPK_MOE_SPLIT=active (patch 0049): moe_act_split_run, moe_split_cover
#endif
// the header's FP8 and SPLIT template arguments and FP8 row size, named only here, so --baseline builds older headers
#if MOE_FP8 || MOE_SPLIT
#define MOE_FP8_ARG(mode) , mode
#else
#define MOE_FP8_ARG(mode)
#endif
#if MOE_SPLIT
#define MOE_SPLIT_ARG(on) , on
#else
#define MOE_SPLIT_ARG(on)
#endif
#if MOE_FP8
#define MOE_ROW_BYTES(k) kernel::v41_fp8_row_bytes(k)
#else
#define MOE_ROW_BYTES(k) ((k) * 2)
#endif
constexpr size_t X_ROW_BYTES = MOE_ROW_BYTES(HID);  // the SwiGLU W13's x row

template <int B, bool W13>
__global__ void moe_kernel(bfloat16 const *x, uint8_t const *w, uint8_t const *s, int const *routing,
                           int const *mask, bfloat16 *out, int num_rows) {
  constexpr int K = W13 ? HID : INTER, N = W13 ? 2 * INTER : HID;
  constexpr int STRIDE = EXPERTS < B * TOPK ? EXPERTS : B * TOPK;  // wire._moe_packed's expert stride
  size_t const by = blockIdx.y;
  kernel::v41_moe_packed_hopper_impl<bfloat16, B, ROWS, K, kernel::V41_PACKED_FP4, N, EXPERTS, TOPK, STRIDE, W13, LO,
                                     LOCAL>(x, w + by * ROWS * (K / 2), s + by * ROWS * (K / 32), routing, mask,
                                            out + by * ROWS, blockIdx.x, num_rows);
}

constexpr int ACT_ROWS = 32;  // output columns a SwiGLU task writes

// the MoE's SwiGLU task at COLS output columns (wire's width: 32 at R 1, 144 at R 5, 192 at R 6 on a world-4 rank);
// FP8: the header's mode (2: actq out, 1: the FP8 mma with a bf16 act out, the check's reference for 2); SPLIT:
// the active split (COLS the most a task takes), out whole
template <int B, int COLS, int FP8 = MOE_FP8 ? 2 : 0, int SPLIT = 0>
__global__ void moe_act_kernel(bfloat16 const *x, uint8_t const *w, uint8_t const *s, int const *routing,
                               int const *mask, bfloat16 *out, int num_rows, float limit) {
  constexpr int STRIDE = EXPERTS < B * TOPK ? EXPERTS : B * TOPK;
  size_t const by = blockIdx.y;
  kernel::v41_moe_packed_hopper_impl<bfloat16, B, COLS, HID, kernel::V41_PACKED_FP4, 2 * INTER, EXPERTS, TOPK,
                                     STRIDE, true, LO, LOCAL, 1,
                                     MOE_AQ && !FP8 MOE_FP8_ARG(FP8) MOE_SPLIT_ARG(SPLIT)>(x, w, s, routing, mask,
                                                                 FP8 == 2 || SPLIT ? out : out + by * COLS,  // whole
                                                                 blockIdx.x, num_rows, blockIdx.y, limit);
}

template <int B>
__global__ void linear_act_kernel(bfloat16 const *x, uint8_t const *w, uint8_t const *s, bfloat16 *out,
                                  int num_rows, float limit) {
  size_t const bx = blockIdx.x;
  kernel::v41_linear_packed_hopper_impl<bfloat16, B, 2 * ACT_ROWS, LK, kernel::V41_PACKED_FP8, LK, LN / 2, LN, 1>(
      x, w + bx * 2 * ACT_ROWS * LK, s + bx * 2 * ACT_ROWS * (LK / 32), nullptr, out + bx * ACT_ROWS, num_rows,
      limit);
}

template <int B>
__global__ void linear_kernel(bfloat16 const *x, uint8_t const *w, uint8_t const *s, bfloat16 const *residual,
                              bfloat16 *out, int num_rows) {
  size_t const bx = blockIdx.x;
  kernel::v41_linear_packed_hopper_impl<bfloat16, B, ROWS, LK, kernel::V41_PACKED_FP8, LK, LN, LN>(
      x, w + bx * ROWS * LK, s + bx * ROWS * (LK / 32), residual ? residual + bx * ROWS : nullptr, out + bx * ROWS,
      num_rows);
}

static void *up(void const *host, size_t bytes) {
  void *dev = nullptr;
  cudaMalloc(&dev, bytes);
  cudaMemcpy(dev, host, bytes, cudaMemcpyHostToDevice);
  return dev;
}

// iters > 0: time that many launches after the checked one and as many untimed ones (an idle card clocks up over
// them); *ms is the mean.
template <typename Launch>
static int run(Launch launch, int iters, float *ms) {
  launch();
  int rc = cudaDeviceSynchronize();
  if (rc != 0 || iters <= 0) {
    return rc;
  }
  for (int i = 0; i < iters; i++) {
    launch();
  }
  cudaEvent_t a, b;
  cudaEventCreate(&a);
  cudaEventCreate(&b);
  cudaEventRecord(a);
  for (int i = 0; i < iters; i++) {
    launch();
  }
  cudaEventRecord(b);
  cudaEventSynchronize(b);
  cudaEventElapsedTime(ms, a, b);
  *ms /= iters;
  cudaEventDestroy(a);
  cudaEventDestroy(b);
  return cudaGetLastError();
}

template <int B, bool W13>
static int moe(void const *x, void const *w, void const *s, int const *routing, int const *mask, void *out,
               int num_rows, int threads, int iters, float *ms) {
  constexpr int K = W13 ? HID : INTER, N = W13 ? 2 * INTER : HID;
  constexpr int STRIDE = EXPERTS < B * TOPK ? EXPERTS : B * TOPK;
  size_t const xb = (W13 ? (size_t)B * K : (size_t)B * TOPK * K) * 2, ob = (size_t)B * TOPK * N * 2;
  size_t const wb = (size_t)LOCAL * N * (K / 2), sb = (size_t)LOCAL * N * (K / 32);
  void *dx = up(x, xb), *dw = up(w, wb), *ds = up(s, sb), *dr = up(routing, (size_t)EXPERTS * B * 4);
  void *dm = up(mask, (EXPERTS + 1) * 4), *dout = up(out, ob);
  int rc = run([&] {
    SI_CUDA_LAUNCH(moe_kernel<B, W13><<<dim3(STRIDE, N / ROWS), threads>>>((bfloat16 const *)dx, (uint8_t const *)dw,
                                                            (uint8_t const *)ds, (int const *)dr, (int const *)dm,
                                                            (bfloat16 *)dout, num_rows));
  }, iters, ms);
  cudaMemcpy(out, dout, ob, cudaMemcpyDeviceToHost);
  for (void *p : {dx, dw, ds, dr, dm, dout}) {
    cudaFree(p);
  }
  return rc;
}

template <int B>
static int linear(void const *x, void const *w, void const *s, void const *residual, void *out, int num_rows,
                  int threads, int iters, float *ms) {
  void *dx = up(x, (size_t)B * LK * 2), *dw = up(w, (size_t)LN * LK), *ds = up(s, (size_t)LN * (LK / 32));
  void *dres = residual ? up(residual, (size_t)B * LN * 2) : nullptr, *dout = up(out, (size_t)B * LN * 2);
  int rc = run([&] {
    SI_CUDA_LAUNCH(linear_kernel<B><<<LN / ROWS, threads, kernel::v41_linear_fp8_mma_smem<B, ROWS>(threads / 32)>>>(
        (bfloat16 const *)dx, (uint8_t const *)dw, (uint8_t const *)ds, (bfloat16 const *)dres, (bfloat16 *)dout,
        num_rows));
  }, iters, ms);
  cudaMemcpy(out, dout, (size_t)B * LN * 2, cudaMemcpyDeviceToHost);
  for (void *p : {dx, dw, ds, dres, dout}) {
    cudaFree(p);
  }
  return rc;
}

extern "C" int moe_run(int batch, int w13, void const *x, void const *w, void const *s, int const *routing,
                       int const *mask, void *out, int num_rows, int threads, int iters, float *ms) {
  switch (batch * 2 + (w13 != 0)) {
    case 3: return moe<1, true>(x, w, s, routing, mask, out, num_rows, threads, iters, ms);
    case 2: return moe<1, false>(x, w, s, routing, mask, out, num_rows, threads, iters, ms);
    case 9: return moe<4, true>(x, w, s, routing, mask, out, num_rows, threads, iters, ms);
    case 8: return moe<4, false>(x, w, s, routing, mask, out, num_rows, threads, iters, ms);
    case 17: return moe<8, true>(x, w, s, routing, mask, out, num_rows, threads, iters, ms);
    case 16: return moe<8, false>(x, w, s, routing, mask, out, num_rows, threads, iters, ms);
  }
  return -1;
}

extern "C" int linear_run(int batch, void const *x, void const *w, void const *s, void const *residual, void *out,
                          int num_rows, int threads, int iters, float *ms) {
  switch (batch) {
    case 1: return linear<1>(x, w, s, residual, out, num_rows, threads, iters, ms);
    case 4: return linear<4>(x, w, s, residual, out, num_rows, threads, iters, ms);
    case 8: return linear<8>(x, w, s, residual, out, num_rows, threads, iters, ms);
    case 5: return linear<5>(x, w, s, residual, out, num_rows, threads, iters, ms);
    case 6: return linear<6>(x, w, s, residual, out, num_rows, threads, iters, ms);
  }
  return -1;
}

template <int B, int COLS, int FP8 = MOE_FP8 ? 2 : 0, int SPLIT = 0>
static int moe_act(void const *x, void const *w, void const *s, int const *routing, int const *mask, void *out,
                   int num_rows, int threads, float limit, int grid_columns = 0, float *cold_us = nullptr) {
  constexpr int STRIDE = EXPERTS < B * TOPK ? EXPERTS : B * TOPK;
  size_t const xb = (size_t)B * X_ROW_BYTES;
  size_t const ob = (size_t)B * TOPK * (FP8 == 2 ? MOE_ROW_BYTES(INTER) : INTER * 2);  // actq rows
  size_t const wb = (size_t)LOCAL * 2 * INTER * (HID / 2), sb = (size_t)LOCAL * 2 * INTER * (HID / 32);
  void *dx = up(x, xb), *dw = up(w, wb), *ds = up(s, sb), *dr = up(routing, (size_t)EXPERTS * B * 4);
  void *dm = up(mask, (EXPERTS + 1) * 4);
  void *storage = nullptr;
  size_t const guard = grid_columns ? 64 : 0;
  auto cleanup = [&] {
    for (void *p : {dx, dw, ds, dr, dm, storage}) if (p) cudaFree(p);
  };
  int rc = cudaMalloc(&storage, ob + 2 * guard);
  if (rc != 0) { cleanup(); return rc; }
  void *dout = static_cast<unsigned char *>(storage) + guard;
  rc = cudaMemset(storage, 0xa5, ob + 2 * guard);
  if (rc == 0) rc = cudaMemcpy(dout, out, ob, cudaMemcpyHostToDevice);
  if (rc != 0) { cleanup(); return rc; }
  float ms = 0.0f;
  // the mma path's rings and sums (v41_moe_w13_act_mma_smem, 52 KB at 256 threads); a fixed size, so --baseline builds
  size_t const smem = 96 * 1024;
  rc = cudaFuncSetAttribute(moe_act_kernel<B, COLS, FP8, SPLIT>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  if (rc != 0) { cleanup(); return rc; }
  auto launch = [&] {
    SI_CUDA_LAUNCH(moe_act_kernel<B, COLS, FP8, SPLIT><<<dim3(STRIDE, grid_columns ? grid_columns : INTER / COLS), threads, smem>>>(
        (bfloat16 const *)dx, (uint8_t const *)dw, (uint8_t const *)ds, (int const *)dr, (int const *)dm,
        (bfloat16 *)dout, num_rows, limit));
  };
  launch();
  rc = cudaDeviceSynchronize();
  if (rc == 0 && cold_us) {
    void *flush = nullptr;
    cudaEvent_t begin = nullptr, end = nullptr;
    rc = cudaMalloc(&flush, 96ull << 20);
    if (rc == 0) rc = cudaEventCreate(&begin);
    if (rc == 0) rc = cudaEventCreate(&end);
    if (rc == 0) {
      auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
      do { launch(); rc = cudaDeviceSynchronize(); } while (rc == 0 && std::chrono::steady_clock::now() < until);
      for (int i = 0; i < 120 && rc == 0; ++i) {
        rc = cudaMemset(flush, i, 96ull << 20);
        if (rc == 0) rc = cudaEventRecord(begin);
        if (rc != 0) break;
        launch();
        rc = cudaEventRecord(end);
        if (rc == 0) rc = cudaEventSynchronize(end);
        if (rc == 0) rc = cudaEventElapsedTime(&ms, begin, end);
        if (rc == 0) cold_us[i] = ms * 1000.0f;
      }
    }
    if (begin) cudaEventDestroy(begin);
    if (end) cudaEventDestroy(end);
    if (flush) cudaFree(flush);
  }
  if (rc == 0) rc = cudaMemcpy(out, dout, ob, cudaMemcpyDeviceToHost);
  if (rc == 0 && guard) {
    unsigned char before[64], after[64];
    rc = cudaMemcpy(before, storage, guard, cudaMemcpyDeviceToHost);
    if (rc == 0) rc = cudaMemcpy(after, static_cast<unsigned char *>(dout) + ob, guard, cudaMemcpyDeviceToHost);
    if (rc == 0) for (int i = 0; i < 64; ++i) if (before[i] != 0xa5 || after[i] != 0xa5) rc = -2;
  }
  cleanup();
  return rc;
}

#if MOE_SPLIT
// 0058: same emitted TP R6 grid for corrected/old split ROWS and the plain unsplit path.
extern "C" int moe_split_emission_run(int cols, int split, void const *x, void const *w, void const *s,
                                       int const *routing, int const *mask, void *out,
                                       int num_rows, int threads, float limit, float *cold_us) {
  if (INTER != 576 || EXPERTS != 384 || TOPK != 6 || LO != 0 || LOCAL != 384 || MOE_AQ || MOE_FP8) return -1;
  if (cols == 192 && split == 0) return moe_act<6, 192, 0, 0>(x, w, s, routing, mask, out, num_rows, threads, limit, 3, cold_us);
  if (cols == 192 && split == 1) return moe_act<6, 192, 0, 1>(x, w, s, routing, mask, out, num_rows, threads, limit, 3, cold_us);
  if (cols == 576 && split == 1) return moe_act<6, 576, 0, 1>(x, w, s, routing, mask, out, num_rows, threads, limit, 3, cold_us);
  return -1;
}
#endif

template <int B>
static int linear_act(void const *x, void const *w, void const *s, void *out, int num_rows, int threads,
                      float limit) {
  void *dx = up(x, (size_t)B * LK * 2), *dw = up(w, (size_t)LN * LK), *ds = up(s, (size_t)LN * (LK / 32));
  void *dout = up(out, (size_t)B * (LN / 2) * 2);
  float ms = 0.0f;
  int rc = run([&] {
    SI_CUDA_LAUNCH(linear_act_kernel<B><<<LN / (2 * ACT_ROWS), threads,
                           kernel::v41_linear_fp8_mma_smem<B, 2 * ACT_ROWS>(threads / 32)>>>(
        (bfloat16 const *)dx, (uint8_t const *)dw, (uint8_t const *)ds, (bfloat16 *)dout, num_rows, limit));
  }, 0, &ms);
  cudaMemcpy(out, dout, (size_t)B * (LN / 2) * 2, cudaMemcpyDeviceToHost);
  for (void *p : {dx, dw, ds, dout}) {
    cudaFree(p);
  }
  return rc;
}

template <int FP8 = MOE_FP8 ? 2 : 0, int SPLIT = 0>
static int moe_act_cases(int batch, int cols, void const *x, void const *w, void const *s, int const *routing,
                         int const *mask, void *out, int num_rows, int threads, float limit) {
  if constexpr (SPLIT) {
    if (cols == INTER) {  // one column task a slot: T = the stride, so each expert's chunks are many groups wide
      switch (batch) {
        case 1: return moe_act<1, INTER, FP8, 1>(x, w, s, routing, mask, out, num_rows, threads, limit);
        case 4: return moe_act<4, INTER, FP8, 1>(x, w, s, routing, mask, out, num_rows, threads, limit);
        case 5: return moe_act<5, INTER, FP8, 1>(x, w, s, routing, mask, out, num_rows, threads, limit);
        case 6: return moe_act<6, INTER, FP8, 1>(x, w, s, routing, mask, out, num_rows, threads, limit);
        case 8: return moe_act<8, INTER, FP8, 1>(x, w, s, routing, mask, out, num_rows, threads, limit);
      }
      return -1;
    }
  }
  switch (batch * 1000 + cols) {
    case 1032: return moe_act<1, ACT_ROWS, FP8, SPLIT>(x, w, s, routing, mask, out, num_rows, threads, limit);
    case 4032: return moe_act<4, ACT_ROWS, FP8, SPLIT>(x, w, s, routing, mask, out, num_rows, threads, limit);
    case 8032: return moe_act<8, ACT_ROWS, FP8, SPLIT>(x, w, s, routing, mask, out, num_rows, threads, limit);
#if MOE_FP8 || MOE_SPLIT  // actq and SPLIT need whole 32-groups a task: R 5 at 192 columns
    case 5192: return moe_act<5, 192, FP8, SPLIT>(x, w, s, routing, mask, out, num_rows, threads, limit);
#endif
#if !MOE_FP8
    case 5144: return SPLIT ? -1 : moe_act<5, 144, FP8>(x, w, s, routing, mask, out, num_rows, threads, limit);
#endif
    case 6192: return moe_act<6, 192, FP8, SPLIT>(x, w, s, routing, mask, out, num_rows, threads, limit);
  }
  return -1;
}

extern "C" int moe_act_run(int batch, int cols, void const *x, void const *w, void const *s, int const *routing,
                           int const *mask, void *out, int num_rows, int threads, float limit) {
  return moe_act_cases(batch, cols, x, w, s, routing, mask, out, num_rows, threads, limit);
}

#if MOE_FP8
// the same task with a bf16 act out (the header's FP8 1): moe_act_run's actq must be its fp8_rows, byte for byte
extern "C" int moe_act_ref_run(int batch, int cols, void const *x, void const *w, void const *s, int const *routing,
                               int const *mask, void *out, int num_rows, int threads, float limit) {
  return moe_act_cases<1>(batch, cols, x, w, s, routing, mask, out, num_rows, threads, limit);
}
#endif

#if MOE_SPLIT
// the same task at MPK_MOE_SPLIT=active (FP8 builds: actq): every live, held slot's act as moe_act_run's, byte for
// byte; another rank's slots untouched
extern "C" int moe_act_split_run(int batch, int cols, void const *x, void const *w, void const *s,
                                 int const *routing, int const *mask, void *out, int num_rows, int threads,
                                 float limit) {
  return moe_act_cases<MOE_FP8 ? 2 : 0, 1>(batch, cols, x, w, s, routing, mask, out, num_rows, threads, limit);
}

// v41_moe_split_chunk over `tasks` tasks, n experts of `groups` groups: count [n * groups] the tasks that take each
// (expert, group); the largest chunk, in groups
extern "C" int moe_split_cover(int tasks, int groups, int n, int *count) {
  int most = 0;
  for (int i = 0; i < tasks; i++) {
    int k, g0, g1;
    if (kernel::v41_moe_split_chunk(i, n, tasks, groups, k, g0, g1)) {
      for (int g = g0; g < g1; g++) {
        count[k * groups + g]++;
      }
      most = g1 - g0 > most ? g1 - g0 : most;
    }
  }
  return most;
}
#endif

extern "C" int linear_act_run(int batch, void const *x, void const *w, void const *s, void *out, int num_rows,
                              int threads, float limit) {
  switch (batch) {
    case 1: return linear_act<1>(x, w, s, out, num_rows, threads, limit);
    case 4: return linear_act<4>(x, w, s, out, num_rows, threads, limit);
    case 8: return linear_act<8>(x, w, s, out, num_rows, threads, limit);
    case 5: return linear_act<5>(x, w, s, out, num_rows, threads, limit);
    case 6: return linear_act<6>(x, w, s, out, num_rows, threads, limit);
  }
  return -1;
}

constexpr int KS = MOE_SHARED_INTER, COMBINE_ROWS = 40;  // shared intermediate per rank; output columns a task

template <int B>
__global__ void combine_kernel(bfloat16 const *act, uint8_t const *w, uint8_t const *s, int const *routing,
                               float const *weight, bfloat16 const *sx, uint8_t const *sw, uint8_t const *ss,
                               bfloat16 *out, int num_rows) {
  size_t const bx = blockIdx.x;
  kernel::v41_moe_w2_combine_hopper_impl<bfloat16, B, COMBINE_ROWS, INTER, HID, KS, EXPERTS, TOPK, LO, LOCAL,
                                         MOE_AQ && !MOE_FP8 MOE_FP8_ARG(MOE_FP8)>(
      act, w + bx * COMBINE_ROWS * (INTER / 2), s + bx * COMBINE_ROWS * (INTER / 32), routing, weight, sx,
      sw + bx * COMBINE_ROWS * KS, ss + bx * COMBINE_ROWS * (KS / 32), out + bx * COMBINE_ROWS, num_rows);
}

template <int B>
static int combine(void const *act, void const *w, void const *s, int const *routing, float const *weight,
                   void const *sx, void const *sw, void const *ss, void *out, int num_rows, int threads) {
  size_t const act_row = MOE_ROW_BYTES(INTER);  // FP8: actq rows
  void *da = up(act, (size_t)B * TOPK * act_row), *dw = up(w, (size_t)LOCAL * HID * (INTER / 2));
  void *ds = up(s, (size_t)LOCAL * HID * (INTER / 32)), *dr = up(routing, (size_t)EXPERTS * B * 4);
  void *dwt = up(weight, (size_t)B * TOPK * 4), *dsx = up(sx, (size_t)B * KS * 2);
  void *dsw = up(sw, (size_t)HID * KS), *dss = up(ss, (size_t)HID * (KS / 32)), *dout = up(out, (size_t)B * HID * 2);
  float ms = 0.0f;
  // the mma path's lists, sums and rings (v41_moe_w2_combine_smem, 65 KB at BATCH 8); a fixed size, so --baseline builds
  size_t const smem = 96 * 1024;
  cudaFuncSetAttribute(combine_kernel<B>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  int rc = run([&] {
    SI_CUDA_LAUNCH(combine_kernel<B><<<HID / COMBINE_ROWS, threads, smem>>>(  // the mma path's lists, sums and rings
        (bfloat16 const *)da, (uint8_t const *)dw, (uint8_t const *)ds, (int const *)dr, (float const *)dwt,
        (bfloat16 const *)dsx, (uint8_t const *)dsw, (uint8_t const *)dss, (bfloat16 *)dout, num_rows));
  }, 0, &ms);
  cudaMemcpy(out, dout, (size_t)B * HID * 2, cudaMemcpyDeviceToHost);
  for (void *p : {da, dw, ds, dr, dwt, dsx, dsw, dss, dout}) {
    cudaFree(p);
  }
  return rc;
}

extern "C" int combine_run(int batch, void const *act, void const *w, void const *s, int const *routing,
                           float const *weight, void const *sx, void const *sw, void const *ss, void *out,
                           int num_rows, int threads) {
  switch (batch) {
    case 1: return combine<1>(act, w, s, routing, weight, sx, sw, ss, out, num_rows, threads);
    case 4: return combine<4>(act, w, s, routing, weight, sx, sw, ss, out, num_rows, threads);
    case 8: return combine<8>(act, w, s, routing, weight, sx, sw, ss, out, num_rows, threads);
    case 5: return combine<5>(act, w, s, routing, weight, sx, sw, ss, out, num_rows, threads);
    case 6: return combine<6>(act, w, s, routing, weight, sx, sw, ss, out, num_rows, threads);
  }
  return -1;
}
