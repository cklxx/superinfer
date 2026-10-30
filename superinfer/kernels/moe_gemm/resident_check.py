# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""stream.cu's routed chain as one resident launch (forward_resident, one CTA
per SM, phases split by grid barriers) against the four PDL-chained kernels
(forward): outputs must be bitwise equal, with the scratch poisoned before
each call; then both are timed as CUDA graph replays, L2 evicted before each
sample by reading a 96 MiB buffer (``--flush memset`` for the old memset +
sleep cold timer).

    python superinfer/kernels/moe_gemm/resident_check.py --gap 65536

``--gap`` reserves that many bytes after the ring area (the persistent
pipeline's mHC workspace); ``--min-smem`` allocates at least that much dynamic
shared memory (205984: the combined kernel's, so residency matches it).
With SI_MOE_DIAG=SI_STAMPS it also prints the per-CTA phase times (W13 done,
act done, W2 drained: the ring area is free); with
SI_MOE_DIAG=SI_RESIDENT_NO_SYNC (mutant) the check must fail.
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


def make_evict(mode, device):
    """Before each timed replay: ``read`` a 96 MiB buffer (L2 full of clean
    lines, as after the previous layer's weight reads) or ``memset`` it and
    sleep (the older cold timer)."""
    buf = torch.zeros(96 << 20, dtype=torch.uint8, device=device)
    if mode == "read":
        words = buf.view(torch.int32)
        return lambda: words.amax()

    def memset():
        buf.zero_()
        torch.cuda._sleep(20000)

    return memset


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
    # Stale partials from the previous call would hide a missing barrier.
    for t in scratch:
        t.fill_(float("nan"))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cases", default="6:6,12:12,36:21,36:36")
    parser.add_argument("--gap", type=int, default=0)
    parser.add_argument("--resident", type=int, default=0, help="0: one per SM")
    parser.add_argument("--min-smem", type=int, default=0)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--flush", choices=("read", "memset"), default="read")
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location(
        "moe_gemm_bench", os.path.join(HERE, "../../bench/moe_gemm_bench.py")
    )
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    device = torch.device("cuda")
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    resident = args.resident or sms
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
    ext = moe_gemm.load_stream_extension()
    ring, ring_bytes, xs, uni, total = ext.resident_smem(args.gap)
    print(
        f"resident layout: ring [{ring}, {ring + ring_bytes}), gap {args.gap}, "
        f"xs {xs}, union {uni}, layout {total} B, allocated "
        f"{max(total, args.min_smem)} B; {resident} CTAs; flush {args.flush}; "
        f"logical grids ({grid13}, {grid2})"
    )
    bar = torch.zeros(2, dtype=torch.int32, device=device)
    sizes = (NUM_EXPERTS, INTER, LIMIT, grid13, grid2)
    evict = make_evict(args.flush, device)
    ok = True
    for i, case in enumerate(args.cases.split(",")):
        rows, distinct = map(int, case.split(":"))
        tokens = rows // 6
        ids, topk_weights = bench.make_routing(
            tokens, distinct, NUM_EXPERTS, 7 + i, device
        )
        x = torch.randn(tokens, bench.HIDDEN, device=device).bfloat16()
        ref, res, res2 = (torch.empty_like(x) for _ in range(3))
        scratch = (part13, part2, hfrag)
        inputs = (x, topk_weights, ids, *weights, *scratch)
        four = functools.partial(ext.forward, *inputs)
        one = functools.partial(ext.forward_resident, *inputs)
        four_args = (*sizes, moe_gemm.PDL)
        one_args = (*sizes, resident, args.gap, args.min_smem, bar)
        poison = functools.partial(poison_scratch, scratch)

        poison()
        four(ref, *four_args)
        poison()
        one(res, *one_args)
        poison()
        one(res2, *one_args)
        torch.accelerator.synchronize()
        same = torch.equal(ref, res) and torch.equal(res, res2)
        graphs = {}
        for name, fn, out, rest in (
            ("four kernels", four, ref, four_args),
            ("resident", one, res, one_args),
        ):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                fn(out, *rest)
            graphs[name] = graph
        for _ in range(2000):  # the idle SM clock needs work to ramp
            for graph in graphs.values():
                graph.replay()
        torch.accelerator.synchronize()
        times = time_graphs(graphs, evict, args.samples)
        same = same and torch.equal(ref, res)
        ok &= same
        print(
            f"MEASURED {torch.cuda.get_device_name()} {case}: "
            + ", ".join(f"{k} {statistics.median(v):.1f} us" for k, v in times.items())
            + f"; outputs {'bitwise equal' if same else 'DIFFER'}"
        )
        if "SI_STAMPS" in moe_gemm.DIAG:
            one(res, *one_args)
            torch.accelerator.synchronize()
            ph = torch.tensor(ext.take_phases()).view(-1, 5)[:resident].double()
            ph = (ph - ph[:, 0].min()) / 1e3
            names = ("W13 done", "act done", "W2 drained", "exit")
            print(
                "  phases (us from first entry, median / max over CTAs): "
                + ", ".join(
                    f"{n} {ph[:, k + 1].median():.1f} / {ph[:, k + 1].max():.1f}"
                    for k, n in enumerate(names)
                )
            )
    print(f"RESIDENT-CHECK {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
