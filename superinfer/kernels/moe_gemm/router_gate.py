# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gate G2 of the fused MoE layer spec: router phase cost inside a
persistent cooperative grid (router_gate.cu), and whether a cooperative +
PDL launch captures into a CUDA graph.

    python superinfer/kernels/moe_gemm/router_gate.py [--tokens 6]

Modes: plain, coop (cooperative attribute), coop+pdl (after a 1-CTA kernel
that triggers its dependents at once and runs --busy-us), and coop+pdl
replayed from a CUDA graph. Per mode: us per launch (events over --iters
eager launches or graph replays) and, from the last launch's per-CTA stamps,
gate (wait release -> last CTA's partials), barrier (last partial -> last CTA
through), top-6 (last through -> last CTA done) and router total (wait release
-> last CTA done). For PDL modes, whether CTAs started before the busy kernel
ended. Checks: CTA 0's top-6 ids equal a torch fp32 reference and every CTA
counted the same distinct experts, and a no-barrier mutant (partials
zeroed first) must fail them. Prints ROUTER-GATE PASS / FAIL.
"""

import argparse
import os
import statistics
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
HIDDEN, EXPERTS, TOP_K, CHUNKS = 5120, 384, 6, 4


def load():
    from torch.utils.cpp_extension import load as load_ext

    return load_ext(
        name="superinfer_router_gate",
        sources=[os.path.join(HERE, "router_gate.cu")],
        extra_cuda_cflags=[
            "-O3",
            "-gencode=arch=compute_90a,code=sm_90a",
            "-gencode=arch=compute_89,code=sm_89",
        ],
    )


def reference_ids(x, w, bias):
    score = torch.nn.functional.softplus(x.float() @ w.float().T).sqrt()
    return (score + bias).topk(TOP_K, dim=-1).indices.sort(-1).values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=6)
    parser.add_argument(
        "--smem-kb",
        type=int,
        default=94,
        help="dynamic smem per CTA (fused kernel residency)",
    )
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--busy-us", type=float, default=20.0)
    args = parser.parse_args()
    ext = load()
    device = torch.device("cuda")
    torch.manual_seed(0)
    x = torch.randn(args.tokens, HIDDEN, device=device).bfloat16()
    w = (torch.randn(EXPERTS, HIDDEN, device=device) * 0.02).bfloat16()
    bias = torch.randn(EXPERTS, device=device) * 0.01
    smem = args.smem_kb * 1024
    per_sm = ext.occupancy(smem)
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    grid = sms * per_sm // CHUNKS * CHUNKS
    print(
        f"{torch.cuda.get_device_name()}: {per_sm} CTAs/SM at {args.smem_kb} KB, "
        f"grid {grid}"
    )
    part = torch.zeros(CHUNKS * 8 * EXPERTS, device=device)
    arrive = torch.zeros(1, dtype=torch.int32, device=device)
    ids = torch.zeros(args.tokens * TOP_K, dtype=torch.int32, device=device)
    distinct = torch.zeros(grid, dtype=torch.int32, device=device)
    stamps = torch.zeros(grid, 5, dtype=torch.int64, device=device)
    busy_end = torch.zeros(1, dtype=torch.int64, device=device)
    ref = reference_ids(x, w, bias)
    passed = True

    def launch(mode):
        ext.run(
            x,
            w,
            bias,
            part,
            arrive,
            ids,
            distinct,
            stamps,
            busy_end,
            grid,
            smem,
            mode,
            int(args.busy_us * 1e3),
        )

    def report(name, us):
        nonlocal passed
        s = stamps.cpu().double() / 1e3
        rel = s[:, 1].min()
        gate = s[:, 2].max() - rel
        barrier = s[:, 3].max() - s[:, 2].max()
        topk = s[:, 4].max() - s[:, 3].max()
        total = s[:, 4].max() - rel
        got = ids.view(args.tokens, TOP_K).sort(-1).values.cpu()
        ok_ids = torch.equal(got, ref.cpu().int())
        d = distinct.cpu()
        ok_d = bool((d == d[0]).all())
        line = (
            f"MEASURED {name}: {us:.2f} us/launch  gate {gate:.2f}  barrier "
            f"{barrier:.2f}  top6 {topk:.2f}  router total {total:.2f} us  "
            f"D={int(d[0])} ids {'ok' if ok_ids else 'MISMATCH'} "
            f"distinct {'same' if ok_d else 'DIFFER'}"
        )
        if name.startswith("coop+pdl"):
            early = s[:, 0].min() - busy_end.cpu().double()[0] / 1e3
            line += f"  first CTA start - busy end {early:+.2f} us"
        print(line)
        passed &= ok_ids and ok_d

    def timed(fn):
        start, end = (torch.Event(enable_timing=True) for _ in range(2))
        fn()
        torch.accelerator.synchronize()
        start.record()
        for _ in range(args.iters):
            fn()
        end.record()
        torch.accelerator.synchronize()
        return start.elapsed_time(end) * 1e3 / args.iters

    # Clocks idle low between bursts: warm up for ~1 s first.
    warm = time.monotonic() + 1.0
    while time.monotonic() < warm:
        for _ in range(50):
            launch(0)
        torch.accelerator.synchronize()
    for name, mode in (("plain", 0), ("coop", 1), ("pdl", 2), ("coop+pdl", 3)):
        try:
            us = timed(lambda m=mode: launch(m))
        except RuntimeError as e:
            print(f"{name}: launch failed: {e}")
            passed = False
            continue
        report(name, us)
    try:
        launch(3)
        torch.accelerator.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launch(3)
        samples = []
        for _ in range(5):
            samples.append(timed(graph.replay))
        report("coop+pdl graph", statistics.median(samples))
    except RuntimeError as e:
        print(f"coop+pdl graph: capture/replay failed: {e}")
        passed = False
    # Mutant: no barrier, partials zeroed first; the checks must fail.
    part.zero_()
    launch(5)
    torch.accelerator.synchronize()
    got = ids.view(args.tokens, TOP_K).sort(-1).values.cpu()
    d = distinct.cpu()
    caught = not torch.equal(got, ref.cpu().int()) or not bool((d == d[0]).all())
    print(f"mutant no-barrier: {'caught' if caught else 'NOT caught'}")
    passed &= caught
    print(f"ROUTER-GATE {'PASS' if passed else 'FAIL'}")


if __name__ == "__main__":
    main()
