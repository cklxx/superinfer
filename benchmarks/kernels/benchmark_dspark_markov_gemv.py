# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark Markov bias chain: cuBLAS GEMM (with its captured memset node) vs the
memset-free GEMV (SUPERINFER_DSPARK_MARKOV_GEMV); plus a graph-launch probe.

One GPU, no model weights. ``chain``: the drafter's 5-position loop at V4.1
shapes (head ``[129280, 256]`` BF16, ``rows`` request rows), each position
the bias then a small dependent kernel standing in for ``_markov_sample_kernel``
(it reads the bias and writes the next position's embedding). Each arm is one
CUDA graph; its memset nodes are counted from the graph's debug dump; arms
alternate (5 rounds x 200 replays), medians per replay. ``--tune`` adds the
GEMV's (BLOCK_V, warps) grid. Run the cuBLAS arm again under
``CUBLASLT_WORKSPACE_SIZE=0`` (a separate process: cuBLASLt reads it at init)
to see whether the memset is the workspace semaphore.

``launch``: graph-launch probe. Graph A (k_a stamp kernels) then graph B (k_b),
back to back on one stream; each stamp kernel records %globaltimer at entry
and exit. Prints the median gap before each of B's first kernels: graph94's
8.3 us first-boundary idle in the run 57 trace, if it is a graph-launch
effect, shows up here at B's second kernel.

Usage:
    python benchmarks/kernels/benchmark_dspark_markov_gemv.py chain [--rows 1 5]
    CUBLASLT_WORKSPACE_SIZE=0 python ... chain --arms cublas
    python benchmarks/kernels/benchmark_dspark_markov_gemv.py launch
"""

import argparse
import os
import statistics
import tempfile

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.spec_decode.dspark.markov_bias_gemv import markov_bias_gemv

V, R, POSITIONS = 129280, 256, 5


@triton.jit
def _consume_kernel(bias_ptr, bias_stride, embed_ptr, embed_stride, R: tl.constexpr):
    row = tl.program_id(0)
    r = tl.arange(0, R)
    b = tl.load(bias_ptr + row * bias_stride + r)
    e = tl.load(embed_ptr + row * embed_stride + r)
    tl.store(
        embed_ptr + row * embed_stride + r,
        (e.to(tl.float32) * 0.5 + b * 1e-3).to(e.dtype),
    )


def chain_graph(arm, rows, head, embed, bv, nw):
    def step():
        for _ in range(POSITIONS):
            if arm == "cublas":
                bias = torch.nn.functional.linear(embed, head)
            else:
                bias = markov_bias_gemv(embed, head, bv, nw)
            _consume_kernel[(rows,)](bias, bias.stride(0), embed, embed.stride(0), R=R)

    step()
    torch.accelerator.synchronize()
    g = torch.cuda.CUDAGraph()
    g.enable_debug_mode()
    with torch.cuda.graph(g):
        step()
    with tempfile.TemporaryDirectory() as d:
        g.debug_dump(f"{d}/g.dot")
        with open(f"{d}/g.dot") as f:
            dot = f.read()
    memsets = dot.count("MEMSET")
    g.replay()
    torch.accelerator.synchronize()
    return g, memsets


def alternate(graphs, rounds=5, replays=200):
    per = {k: [] for k in graphs}
    names = list(graphs)
    for r in range(rounds):
        for name in names if r % 2 == 0 else names[::-1]:
            a, b = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            a.record()
            for _ in range(replays):
                graphs[name].replay()
            b.record()
            b.synchronize()
            per[name].append(a.elapsed_time(b) * 1e3 / replays)
    return {k: statistics.median(v[1:]) for k, v in per.items()}


def chain(args):
    g = torch.Generator(device="cuda").manual_seed(0)
    head = (torch.randn(V, R, generator=g, device="cuda") * 0.05).bfloat16()
    ws = os.environ.get("CUBLASLT_WORKSPACE_SIZE", "default")
    for rows in args.rows:
        embed = torch.randn(rows, R, generator=g, device="cuda").bfloat16()
        ref = torch.nn.functional.linear(embed, head)
        got = markov_bias_gemv(embed, head)
        ulp = (got.view(torch.int16).int() - ref.view(torch.int16).int()).abs()
        print(
            f"MG-BITS rows {rows}: GEMV vs cuBLAS bias, max {ulp.max().item()} ulp, "
            f"{(ulp > 0).float().mean().item():.2e} of elements differ"
        )
        cfgs = [(64, 4)] + (
            [(bv, nw) for bv in (32, 64, 128) for nw in (4, 8) if (bv, nw) != (64, 4)]
            if args.tune
            else []
        )
        graphs, memsets = {}, {}
        for arm in args.arms:
            for bv, nw in cfgs if arm == "gemv" else [(0, 0)]:
                name = arm if arm == "cublas" else f"gemv bv{bv} w{nw}"
                graphs[name], memsets[name] = chain_graph(
                    arm, rows, head, embed.clone(), bv, nw
                )
        t = alternate(graphs)
        for name, us in t.items():
            print(
                f"MG-CHAIN rows {rows} {name}: {us:.2f} us per 5-position chain, "
                f"{memsets[name]} memset nodes (CUBLASLT_WORKSPACE_SIZE={ws})"
            )
        if "cublas" in t and len(t) > 1:
            best = min((k for k in t if k != "cublas"), key=t.get)
            print(
                f"MG-DELTA rows {rows}: {best} {t[best] - t['cublas']:+.2f} us "
                "per chain vs cuBLAS"
            )


@triton.jit
def _stamp_kernel(buf_ptr, idx):
    t0 = tl.inline_asm_elementwise(
        "mov.u64 $0, %globaltimer;", "=l", [], dtype=tl.int64, is_pure=False, pack=1
    )
    t1 = tl.inline_asm_elementwise(
        "mov.u64 $0, %globaltimer;", "=l", [], dtype=tl.int64, is_pure=False, pack=1
    )
    tl.store(buf_ptr + 2 * idx, t0)
    tl.store(buf_ptr + 2 * idx + 1, t1)


def launch(args):
    gaps = {}
    for k_a, k_b in ((24, 94), (94, 24), (8, 94), (94, 766)):
        buf = torch.zeros(2 * (k_a + k_b), dtype=torch.int64, device="cuda")
        graphs = []
        for base, k in ((0, k_a), (k_a, k_b)):

            def run(base=base, k=k, buf=buf):
                for i in range(k):
                    _stamp_kernel[(1,)](buf, base + i)

            run()
            torch.accelerator.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                run()
            graphs.append(g)
        rows = []
        for _ in range(200):
            graphs[0].replay()
            graphs[1].replay()
            torch.accelerator.synchronize()
            rows.append(buf.view(-1, 2).cpu())
        b0 = k_a
        med = [
            statistics.median((r[b0 + i, 0] - r[b0 + i - 1, 1]).item() for r in rows)
            / 1e3
            for i in range(1, 6)
        ]
        inner = (
            statistics.median((r[b0 + 20, 0] - r[b0 + 19, 1]).item() for r in rows)
            / 1e3
            if k_b > 21
            else float("nan")
        )
        a_to_b = statistics.median((r[b0, 0] - r[b0 - 1, 1]).item() for r in rows) / 1e3
        gaps[(k_a, k_b)] = med
        print(
            f"MG-LAUNCH A{k_a} -> B{k_b}: A->B {a_to_b:.2f} us; B kernels 1..5 gaps "
            f"{' '.join(f'{x:.2f}' for x in med)} us; B kernel 20 gap {inner:.2f} us"
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=["chain", "launch"])
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 5])
    ap.add_argument("--arms", nargs="+", default=["cublas", "gemv"])
    ap.add_argument("--tune", action="store_true")
    a = ap.parse_args()
    print(f"MG-DEVICE {torch.cuda.get_device_name()}")
    chain(a) if a.mode == "chain" else launch(a)


if __name__ == "__main__":
    main()
