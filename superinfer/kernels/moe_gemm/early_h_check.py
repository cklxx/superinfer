# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""stream.cu's routed chain with SI_MOE_EARLY_H=1 (w13_act_loop on at most one
CTA per SM) and =2 (plus per-slot ready counts in place of w2_ring's PDL wait)
against the chain as is (0): outputs must be bitwise equal, with the scratch
poisoned before each call; then all modes are timed as CUDA graph replays, L2
evicted before each sample by reading a 96 MiB buffer.

    python superinfer/kernels/moe_gemm/early_h_check.py

With SI_MOE_DIAG=SI_STAMPS it also prints each mode's per-warp timeline (us
from the first W13 warp): W13 / act / W2 start, streaming start (act: past
its wait on W13; W2: h ready) and end. With SI_MOE_DIAG=SI_EARLY_H_RACE
(w2_ring on a side stream, overlapping the act even without PDL) it checks
mode 2 eagerly only; adding SI_EARLY_H_NO_WAIT (mutant) must fail.
"""

import argparse
import functools
import importlib.util
import os
import statistics
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import moe_gemm  # noqa: E402

NUM_EXPERTS, INTER, LIMIT = 384, 576, 10.0
KERNELS = ("w13", "w2", "act")  # g_stamps order
# Two-sided 95% Student t quantiles by degrees of freedom (normal past 30).
T975 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    11: 2.201,
    12: 2.179,
    13: 2.160,
    14: 2.145,
    15: 2.131,
    19: 2.093,
    24: 2.064,
    29: 2.045,
}


def paired_interval(base, cand):
    """Mean saving base - cand over paired blocks and its 95% t interval."""
    diffs = [b - c for b, c in zip(base, cand)]
    n = len(diffs)
    mean = statistics.mean(diffs)
    if n < 2:
        return mean, float("-inf"), float("inf")
    df = n - 1
    q = T975[max(k for k in T975 if k <= df)] if df <= 30 else 1.96
    half = q * statistics.stdev(diffs) / n**0.5
    return mean, mean - half, mean + half


def saving_lines(label, per_mode):
    """One line per mode after the first: its paired saving vs the first."""
    modes = list(per_mode)
    lines = []
    for m in modes[1:]:
        mean, lo, hi = paired_interval(per_mode[modes[0]], per_mode[m])
        lines.append(
            f"SAVING {label} mode {m} vs {modes[0]}: {mean:+.2f} us, 95% CI "
            f"[{lo:+.2f}, {hi:+.2f}] (half-width {(hi - lo) / 2:.2f}, "
            f"{len(per_mode[m])} paired blocks)"
        )
    return lines


def evict_by_read(device):
    words = torch.zeros(96 << 20, dtype=torch.uint8, device=device).view(torch.int32)
    return lambda: words.amax()


def time_graphs(graphs, evict, samples):
    """Us per replay, round-robin over the graphs, evict() before each."""
    events = {
        name: [
            (torch.Event(enable_timing=True), torch.Event(enable_timing=True))
            for _ in range(samples)
        ]
        for name in graphs
    }
    for i in range(samples):
        for name, graph in graphs.items():
            start, end = events[name][i]
            evict()
            start.record()
            graph.replay()
            end.record()
    torch.accelerator.synchronize()
    return {
        name: [1e3 * s.elapsed_time(e) for s, e in pairs]
        for name, pairs in events.items()
    }


def poison_scratch(scratch):
    # Stale partials or h from the previous call would hide an early read.
    for t in scratch:
        t.fill_(float("nan"))


def set_mode(mode):
    os.environ["SI_MOE_EARLY_H"] = str(mode)


def quantile(v, p):
    return float(v.sort().values[int(p * (len(v) - 1))])


def timeline(ext):
    """Per kernel: start, streaming start and end quantiles over its warps."""
    stamps = torch.tensor(ext.take_stamps()).view(len(KERNELS), -1, 5)
    used = {k: stamps[i][stamps[i][:, 2] > 0] for i, k in enumerate(KERNELS)}
    t0 = int(used["w13"][:, 0].min())
    # Rows older than this call's W13 are left from another mode's calls.
    used = {k: s[s[:, 0] >= t0] for k, s in used.items()}
    parts = []
    for name, s in used.items():
        if not len(s):
            continue
        start, stream, end = ((s[:, i] - t0).double() / 1e3 for i in range(3))
        parts.append(
            f"{name} start {quantile(start, 0):.1f}..{quantile(start, 1):.1f} "
            f"stream p50 {quantile(stream, 0.5):.1f} max {quantile(stream, 1):.1f} "
            f"end p50 {quantile(end, 0.5):.1f} max {quantile(end, 1):.1f}"
        )
    return "; ".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cases", default="6:6,12:12,36:21,36:36")
    parser.add_argument("--modes", default="1,2")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument(
        "--blocks",
        type=int,
        default=10,
        help="consecutive groups of samples whose medians pair the modes "
        "for the saving's t interval",
    )
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location(
        "moe_gemm_bench", os.path.join(HERE, "../../bench/moe_gemm_bench.py")
    )
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    device = torch.device("cuda")
    race = "SI_EARLY_H_RACE" in moe_gemm.DIAG
    modes = [2] if race else [int(m) for m in args.modes.split(",")]
    raw = bench.make_random_weights(NUM_EXPERTS, bench.HIDDEN, INTER, 0, device)
    layer = moe_gemm._humming_layer(raw, bench.HIDDEN, INTER, NUM_EXPERTS, device)
    weights = (
        layer.w13_weight,
        layer.w13_weight_scale,
        layer.w2_weight,
        layer.w2_weight_scale,
    )
    part13, part2, hfrag, grid13, grid2 = moe_gemm.make_stream_scratch(
        bench.HIDDEN, INTER, NUM_EXPERTS, device
    )
    scratch = (part13, part2, hfrag)
    ext = moe_gemm.load_stream_extension()
    evict = evict_by_read(device)
    print(
        f"modes {modes} vs 0 on {torch.cuda.get_device_name()}, logical grids "
        f"({grid13}, {grid2}), flush read{', race build' if race else ''}"
    )
    ok = True
    for i, case in enumerate(args.cases.split(",")):
        rows, distinct = map(int, case.split(":"))
        tokens = rows // 6
        ids, topk_weights = bench.make_routing(
            tokens, distinct, NUM_EXPERTS, 7 + i, device
        )
        x = torch.randn(tokens, bench.HIDDEN, device=device).bfloat16()
        call = functools.partial(ext.forward, x, topk_weights, ids, *weights, *scratch)
        rest = (NUM_EXPERTS, INTER, LIMIT, grid13, grid2, moe_gemm.PDL)
        outs = {m: torch.empty_like(x) for m in [0, *modes]}

        def run(mode, out, outs=outs, call=call, rest=rest):
            set_mode(mode)
            poison_scratch(scratch)
            call(outs[mode] if out is None else out, *rest)

        same = True
        run(0, None)
        for mode in modes:
            for _ in range(3):
                check = torch.empty_like(x)
                run(mode, check)
                torch.accelerator.synchronize()
                same &= torch.equal(check, outs[0]) and not check.isnan().any()
        line = (
            f"{case}: modes {modes} {'bitwise equal' if same else 'DIFFER'} to mode 0"
        )
        if not race:
            graphs = {}
            for mode in [0, *modes]:
                set_mode(mode)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    call(outs[mode], *rest)
                graphs[mode] = graph
            for _ in range(2000):  # the idle SM clock needs work to ramp
                for graph in graphs.values():
                    graph.replay()
            torch.accelerator.synchronize()
            times = time_graphs(graphs, evict, args.samples)
            same &= all(torch.equal(outs[m], outs[0]) for m in modes)
            blocks = min(args.blocks, args.samples)
            size = args.samples // blocks
            per_block = {
                m: [
                    statistics.median(v[b * size : (b + 1) * size])
                    for b in range(blocks)
                ]
                for m, v in times.items()
            }
            line = (
                f"MEASURED {torch.cuda.get_device_name()} {case}: "
                + ", ".join(
                    f"mode {m} {statistics.median(v):.1f} us" for m, v in times.items()
                )
                + f"; outputs {'bitwise equal' if same else 'DIFFER'}"
            )
        ok &= same
        print(line)
        if not race:
            for saving in saving_lines(case, per_block):
                print(saving)
        if "SI_STAMPS" in moe_gemm.DIAG and not race:
            for mode in [0, *modes]:
                set_mode(mode)
                evict()
                call(outs[mode], *rest)
                torch.accelerator.synchronize()
                print(f"  mode {mode} timeline (us): {timeline(ext)}")
    set_mode(0)
    print(f"EARLY-H-CHECK {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
