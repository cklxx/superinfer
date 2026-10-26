// Standalone launcher for the V4.1 packed operand tasks (tests/mpk/test_packed_device.py).
// One block per task, each offsetting its pointers as the MPK runtime does along the task's input maps:
// linear  grid.x splits w, s (dim 0) and residual, out (dim 1);
// MoE     grid (EXPERT_STRIDE, column tasks): w, s split dim 1, out dim 2, expert_offset = blockIdx.x.
// SIMT only, so it also runs on SM80+ (E4M3 conversion needs SM89 for the hardware path; older parts emulate).
// The other V4.1 task headers first, as tasks/hopper/task_header.cuh includes them, so a helper name that clashes
// with theirs fails here and not only in the megakernel build.
#include "v41_index_hopper.cuh"
#include "v41_kv_common_hopper.cuh"
#include "v41_packed_linear_hopper.cuh"

#include <cuda_runtime.h>

using kernel::bfloat16;

#define FINISH() return (int)cudaDeviceSynchronize() | (int)cudaGetLastError()

template <int BATCH, int ROWS, int K, int FMT, int XS, int OS, int RS>
__global__ void linear_kernel(void const *x, uint8_t const *w, uint8_t const *s, bfloat16 const *res, bfloat16 *out) {
  constexpr int RB = FMT == kernel::V41_PACKED_FP8 ? K : K / 2;
  int const t = blockIdx.x;
  kernel::v41_linear_packed_hopper_impl<bfloat16, BATCH, ROWS, K, FMT, XS, OS, RS>(
      x, w + (size_t)t * ROWS * RB, s + (size_t)t * ROWS * (K / 32), res ? res + t * ROWS : nullptr,
      out + t * ROWS);
}

template <int BATCH, int ROWS, int K, int FMT, int XS, int OS, int RS>
static int run_linear(int n, void const *x, void const *w, void const *s, void const *res, void *out, int threads) {
  linear_kernel<BATCH, ROWS, K, FMT, XS, OS, RS><<<n / ROWS, threads>>>(
      x, (uint8_t const *)w, (uint8_t const *)s, (bfloat16 const *)res, (bfloat16 *)out);
  FINISH();
}

// variant: the V4.1 shapes the plan runs packed (rows per task, K, format, batch, strides)
extern "C" int launch_linear(int variant, int n, void const *x, void const *w, void const *s, void const *res,
                             void *out, int threads) {
  using kernel::V41_PACKED_FP4;
  using kernel::V41_PACKED_FP8;
  switch (variant) {
  case 0: return run_linear<1, 32, 5120, V41_PACKED_FP8, 5120, 1792, 0>(n, x, w, s, res, out, threads);   // q_a_kv
  case 1: return run_linear<1, 64, 1280, V41_PACKED_FP8, 1792, 32768, 0>(n, x, w, s, res, out, threads);  // q_b on the q_a view
  case 2: return run_linear<1, 40, 8192, V41_PACKED_FP8, 8192, 5120, 5120>(n, x, w, s, res, out, threads); // wo_b + residual
  case 3: return run_linear<4, 64, 2304, V41_PACKED_FP8, 2304, 5120, 5120>(n, x, w, s, res, out, threads); // shared w2, batch 4
  case 4: return run_linear<2, 24, 5120, V41_PACKED_FP4, 5120, 4608, 0>(n, x, w, s, res, out, threads);   // FP4 dense, batch 2
  default: return -1;
  }
}

template <int BATCH, int ROWS, int K, int FMT, int N, int E, int TOPK, int STRIDE, bool W13, int LO = 0,
          int LOCAL = E>
__global__ void moe_kernel(void const *x, uint8_t const *w, uint8_t const *s, int const *routing, int const *mask,
                           bfloat16 *out) {
  constexpr int RB = FMT == kernel::V41_PACKED_FP8 ? K : K / 2;
  int const by = blockIdx.y;
  kernel::v41_moe_packed_hopper_impl<bfloat16, BATCH, ROWS, K, FMT, N, E, TOPK, STRIDE, W13, LO, LOCAL>(
      x, w + (size_t)by * ROWS * RB, s + (size_t)by * ROWS * (K / 32), routing, mask, out + by * ROWS, blockIdx.x);
}

template <int BATCH, int ROWS, int K, int FMT, int N, int E, int TOPK, int STRIDE, bool W13, int LO = 0,
          int LOCAL = E>
static int run_moe(void const *x, void const *w, void const *s, void const *routing, void const *mask, void *out,
                   int threads) {
  moe_kernel<BATCH, ROWS, K, FMT, N, E, TOPK, STRIDE, W13, LO, LOCAL><<<dim3(STRIDE, N / ROWS), threads>>>(
      x, (uint8_t const *)w, (uint8_t const *)s, (int const *)routing, (int const *)mask, (bfloat16 *)out);
  FINISH();
}

// 16 experts (the release has 384; the per-expert arithmetic is the same), top-6, the release's expert shapes
extern "C" int launch_moe(int variant, void const *x, void const *w, void const *s, void const *routing,
                          void const *mask, void *out, int threads) {
  using kernel::V41_PACKED_FP4;
  switch (variant) {
  case 0: return run_moe<1, 64, 5120, V41_PACKED_FP4, 4608, 16, 6, 5, true>(x, w, s, routing, mask, out, threads);
  case 1: return run_moe<1, 64, 2304, V41_PACKED_FP4, 5120, 16, 6, 4, false>(x, w, s, routing, mask, out, threads);
  case 2: return run_moe<3, 64, 2304, V41_PACKED_FP4, 5120, 16, 6, 4, false>(x, w, s, routing, mask, out, threads);
  // expert parallelism: this rank holds experts [8, 12) of the 16 routed (EP_LO, EP_LOCAL in the test)
  case 3: return run_moe<1, 64, 5120, V41_PACKED_FP4, 4608, 16, 6, 6, true, 8, 4>(x, w, s, routing, mask, out, threads);
  case 4: return run_moe<2, 64, 2304, V41_PACKED_FP4, 5120, 16, 6, 6, false, 8, 4>(x, w, s, routing, mask, out, threads);
  default: return -1;
  }
}
