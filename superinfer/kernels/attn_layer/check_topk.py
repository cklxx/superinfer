# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-GPU check of the radix select in ``topk_select.cuh``.

Selects 6 rows together over n co-resident CTAs (n = 1, 8 and one a SM), each
CTA holding a contiguous range of positions: plain random logits, heavy ties
(across CTAs), a row of one value, a row with fewer valid positions than k,
an empty row, and a row with a larger k; and select_regs, one row a CTA
over 16384 keys in registers (n = 0 below). The output must equal, in order, a
CPU reference of the rule: the keys above the k-th largest in position
order, then the first keys equal to it. Each case runs 3 times on one
workspace, which the kernel must return to zero; ``--time`` adds CUDA-graph
replays of the launch, then checks the output again.

    python superinfer/kernels/attn_layer/check_topk.py [--include DIR]

``--include`` builds against another copy of the header (mutants). Prints
``TOPK-CHECK PASS`` / ``FAIL``; exits 0 on PASS.
"""

import argparse
import hashlib
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROWS, THREADS = 6, 256
K_MAX = [512, 512, 100, 512, 512, 2048]

SOURCE = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include "topk_select.cuh"

constexpr int kThreads = 256, kWarps = 8, kRows = 6;

__global__ void __launch_bounds__(kThreads)
grid_select(const float* logits, int L, int per, const int* kmax, int* out,
            int out_st, int* ws) {
  extern __shared__ uint32_t keys[];
  __shared__ topk::Smem<kRows> s;
  const int t = threadIdx.x, c = blockIdx.x, span = per * kThreads;
  for (int r = 0; r < kRows; ++r)
    for (int i = 0; i < per; ++i) {
      const int pos = c * span + t * per + i;
      const float v = pos < L ? logits[int64_t(r) * L + pos] : -INFINITY;
      keys[(r * per + i) * kThreads + t] =
          v != -INFINITY ? topk::order_key(v) : 0u;
    }
  int km[kRows];
  for (int r = 0; r < kRows; ++r) km[r] = kmax[r];
  topk::Grid g;
  g.n = gridDim.x;
  g.rank = c;
  g.hist = ws;
  g.bar = ws + topk::kPasses * kRows * 256;
  g.counts = g.bar + 2;
  __syncthreads();
  topk::select<kRows, kThreads, kWarps>(
      keys, per, km, g, s,
      [&](int r, int e, int at) { out[r * out_st + at] = c * span + e; });
}

// select_regs: one CTA a row, 64 keys a thread in registers.
__global__ void __launch_bounds__(kThreads)
reg_select(const float* logits, int L, const int* kmax, int* out, int out_st) {
  constexpr int kPer = 64;
  __shared__ topk::Smem<1> s;
  const int r = blockIdx.x, t = threadIdx.x;
  uint32_t key[kPer];
#pragma unroll
  for (int i = 0; i < kPer; ++i) {
    const int pos = t * kPer + i;
    const float v = pos < L ? logits[int64_t(r) * L + pos] : -INFINITY;
    key[i] = v != -INFINITY ? topk::order_key(v) : 0u;
  }
  topk::select_regs<kPer, kThreads, kWarps>(
      key, kmax[r], s, [&](int e, int at) { out[r * out_st + at] = e; });
}

void run(torch::Tensor logits, int64_t n, torch::Tensor kmax,
         torch::Tensor out, torch::Tensor ws) {
  const int L = logits.size(1);
  if (n == 0) {
    TORCH_CHECK(L <= 64 * kThreads);
    reg_select<<<kRows, kThreads, 0, c10::cuda::getCurrentCUDAStream()>>>(
        logits.data_ptr<float>(), L, kmax.data_ptr<int>(), out.data_ptr<int>(),
        out.stride(0));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return;
  }
  const int per = (L + n * kThreads - 1) / (n * kThreads);
  const int smem = kRows * per * kThreads * 4;
  TORCH_CHECK(ws.numel() >= int64_t(topk::grid_ints(n, kRows)));
  cudaFuncSetAttribute(grid_select,
                       cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  grid_select<<<n, kThreads, smem, c10::cuda::getCurrentCUDAStream()>>>(
      logits.data_ptr<float>(), L, per, kmax.data_ptr<int>(),
      out.data_ptr<int>(), out.stride(0), ws.data_ptr<int>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""


def _ext(include: Path):
    from torch.utils.cpp_extension import load_inline

    tag = hashlib.sha1(str(include.resolve()).encode()).hexdigest()[:8]
    build = (
        Path(
            os.environ.get("SUPERINFER_ATTN_BUILD")
            or Path(tempfile.gettempdir()) / "superinfer-attn-build"
        )
        / f"topk-{tag}"
    )
    build.mkdir(parents=True, exist_ok=True)
    return load_inline(
        name=f"attn_topk_check_{tag}",
        cpp_sources="void run(torch::Tensor logits, int64_t n, "
        "torch::Tensor kmax, torch::Tensor out, torch::Tensor ws);",
        cuda_sources=SOURCE,
        functions=["run"],
        build_directory=str(build),
        extra_include_paths=[str(include)],
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++17",
            "-gencode=arch=compute_90a,code=sm_90a",
            "-gencode=arch=compute_89,code=sm_89",
        ],
        verbose=os.environ.get("SUPERINFER_ATTN_VERBOSE") == "1",
    )


def make_rows(L: int, gen: torch.Generator) -> torch.Tensor:
    x = torch.empty(ROWS, L)
    x[0] = torch.randn(L, generator=gen)
    x[1] = torch.randint(0, 40, (L,), generator=gen).float() * 0.125
    x[2] = 0.5
    x[3] = -torch.inf
    valid = torch.randperm(L, generator=gen)[: min(300, L)]
    x[3, valid] = torch.randn(len(valid), generator=gen)
    x[4] = -torch.inf
    x[5] = -torch.randn(L, generator=gen).abs() * 1e3
    return x


def reference(x: torch.Tensor) -> np.ndarray:
    u = x.numpy().view(np.uint32)
    keys = np.where(u & 0x80000000, ~u, u | 0x80000000).astype(np.uint32)
    keys[np.isneginf(x.numpy())] = 0
    out = np.full((ROWS, max(K_MAX)), -1, dtype=np.int32)
    for r in range(ROWS):
        kr = keys[r]
        k = min(K_MAX[r], int((kr != 0).sum()))
        if k == 0:
            continue
        thr = np.sort(kr)[::-1][k - 1]
        gt = np.nonzero(kr > thr)[0]
        eq = np.nonzero(kr == thr)[0][: k - len(gt)]
        out[r, :k] = np.concatenate([gt, eq])
    return out


def time_select(ext, x, n, kmax, out, ws, reps=50) -> float:
    """Microseconds a launch (key fill included), from CUDA-graph replays of
    ``reps`` launches after the clocks are up."""
    a = torch.randn(4096, 4096, device=x.device)
    for _ in range(200):
        a @ a
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(reps):
            ext.run(x, n, kmax, out, ws)
    graph.replay()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / reps * 1e3


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--include", type=Path, default=Path(__file__).parent)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--time", action="store_true")
    args = p.parse_args()

    ext = _ext(args.include)
    device = torch.device("cuda", 0)
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    # The full-grid case keeps 9 keys a thread a row (55 KB) so one CTA fits
    # on every SM.
    # n = 0: select_regs, a CTA a row, 64 keys a thread.
    cases = [(2048, 1), (2048, 8), (9 * THREADS * sms - 1000, sms), (16384, 0)]
    gen = torch.Generator().manual_seed(args.seed)
    kmax = torch.tensor(K_MAX, dtype=torch.int32, device=device)
    ws = torch.zeros(
        ROWS * 4 * 256 + sms * ROWS * 2 + 2, dtype=torch.int32, device=device
    )
    ok = True
    for L, n in cases:
        x = make_rows(L, gen)
        want = reference(x)
        xd = x.to(device)
        for rep in range(3):
            out = torch.full((ROWS, max(K_MAX)), -1, dtype=torch.int32, device=device)
            ext.run(xd, n, kmax, out, ws)
            got = out.cpu().numpy()
            bad = [r for r in range(ROWS) if not (got[r] == want[r]).all()]
            ok &= not bad
            print(f"L {L} n {n} run {rep}: rows differing {bad}")
        if args.time:
            print(f"  {time_select(ext, xd, n, kmax, out, ws):.1f} us a select")
            ok &= bool((out.cpu().numpy() == want).all())
    print("TOPK-CHECK", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
