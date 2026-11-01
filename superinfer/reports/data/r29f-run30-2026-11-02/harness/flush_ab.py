# SPDX-License-Identifier: Apache-2.0
"""Run 29a D-sweep control miss: does the per-replay read flush add the offset?

Same 40-layer graph as d_sweep.py (run 29a moe-ring slice): E=64 cold weights
per layer, synthetic D=22 routes from a static [40, 6, 6] tensor written by two
small kernels per layer, the shared expert forked on a side stream and joined
by the add. Three arms per replay, interleaved in blocks:

- none: route copy, replay (route-replay r2's timing: no flush);
- flush: route copy, 256 MB read flush (torch.sum), replay (d_sweep's timing);
- flush_sync: as flush, then a host sync before the start event.

Events give graph us/layer. A profiled pass (torch.profiler, CUPTI) per arm
gives each replay's kernel span, the lead from the first graph kernel to the
first w13_ring, the per-layer period (w13_ring start to the next w13_ring
start) and the gap outside the MoE chain (join add end to the next w13_ring
start). Predeclared reading: the flush explains the miss if the flush arm
reproduces run 29a (78.36 +/- 2.5 us/layer) and none lands on the control
(72.6 +/- 2.5).

    python3 flush_ab.py --out flush_ab.json      (--dry-run: CPU, synthetic)
"""

import argparse
import json
import os
import statistics
import sys
import time

LAYERS, TOKENS, TOP_K, INTER, SWIGLU_LIMIT = 40, 6, 6, 576, 10.0
D, E = 22, 64
RUN29A_FLUSH_US, CONTROL_US, TOL = 78.36, 72.6, 2.5
FLUSH_BYTES = 256 << 20
ARMS = ("none", "flush", "flush_sync")


def replay_rows(kernels, layers):
    """One replay's graph kernels (name, start_ns, end_ns) -> timing row (us)."""
    ks = sorted(kernels, key=lambda k: k[1])
    w13 = [k for k in ks if "w13_ring" in k[0]]
    if len(w13) != layers:
        raise ValueError(f"{len(w13)} w13_ring kernels in one replay, want {layers}")
    adds = [k for k in ks if "add" in k[0] and "BFloat16" in k[0]]
    first, last = ks[0][1], max(k[2] for k in ks)
    periods = [(b[1] - a[1]) / 1e3 for a, b in zip(w13, w13[1:])]
    outside = []
    for a, b in zip(w13, w13[1:]):
        join = [k for k in adds if a[1] < k[1] < b[1]]
        if join:
            outside.append((b[1] - max(k[2] for k in join)) / 1e3)
    return {
        "span_us_per_layer": (last - first) / 1e3 / layers,
        "lead_us": (w13[0][1] - first) / 1e3,
        "period_p50_us": statistics.median(periods),
        "outside_chain_p50_us": statistics.median(outside) if outside else None,
    }


def split(events, layers):
    """Profiler kernels -> per-replay graph kernel lists.

    Spin kernels delimit; the profiled pass puts one right before each graph
    replay, so the copy and flush fall in segments without 40 w13_ring.
    """
    out, cur = [], []
    for name, start, end in sorted(events, key=lambda k: k[1]):
        if "spin" in name.lower():
            if cur:
                out.append(cur)
            cur = []
        else:
            cur.append((name, start, end))
    if cur:
        out.append(cur)
    return [r for r in out if sum("w13_ring" in k[0] for k in r) == layers]


def summarize(timed, profiled, layers):
    res = {}
    for arm in ARMS:
        rows = [replay_rows(r, layers) for r in profiled[arm]]
        res[arm] = {
            "events_us_per_layer": statistics.median(timed[arm]),
            "block_medians": timed[arm],
            **{k: statistics.median(r[k] for r in rows if r[k] is not None)
               for k in rows[0]},
        }
    diffs = [f - n for f, n in zip(timed["flush"], timed["none"])]
    res["flush_minus_none"] = {"median": statistics.median(diffs),
                               "min": min(diffs), "max": max(diffs)}
    f, n = res["flush"]["events_us_per_layer"], res["none"]["events_us_per_layer"]
    if abs(f - RUN29A_FLUSH_US) > TOL:
        res["verdict"] = (f"INVALID (flush arm {f:.2f} does not reproduce run 29a "
                          f"{RUN29A_FLUSH_US}+/-{TOL})")
    elif abs(n - CONTROL_US) <= TOL:
        res["verdict"] = f"EXPLAINED (no-flush {n:.2f} within {CONTROL_US}+/-{TOL})"
    else:
        res["verdict"] = f"NOT EXPLAINED (no-flush {n:.2f}, want {CONTROL_US}+/-{TOL})"
    return res


def report(res, device, wall):
    for arm in ARMS:
        r = res[arm]
        print(f"MEASURED {device} D={D} arm {arm}: events {r['events_us_per_layer']:.2f} "
              f"us/layer (median of {len(r['block_medians'])} block medians); profiled "
              f"span {r['span_us_per_layer']:.2f} us/layer, lead {r['lead_us']:.2f} us, "
              f"period p50 {r['period_p50_us']:.2f} us, "
              f"outside chain p50 {r['outside_chain_p50_us']:.2f} us")
    d = res["flush_minus_none"]
    print(f"MEASURED flush - none, paired blocks: median {d['median']:+.2f} us/layer "
          f"[{d['min']:+.2f}, {d['max']:+.2f}]")
    print(f"MEASURED wall {wall:.1f} s")
    print(f"R29F-FLUSH {res['verdict']}")


def dry_run():
    """CPU check of the parsing and verdict on a synthetic timeline."""
    def replay(t0, outside_ns):
        ks, t = [], t0
        for _ in range(LAYERS):
            ks += [("vectorized_elementwise_kernel", t, t + 1000),
                   ("w13_ring", t + 1500, t + 41500), ("w2_sum", t + 60000, t + 64000),
                   ("vectorized_elementwise_kernel<add BFloat16>", t + 64500, t + 66500)]
            t += 66500 + outside_ns
        return ks
    events = []
    for arm, extra in zip(ARMS, (2000, 7400, 7400)):
        for r in range(3):
            t0 = 10**9 * (len(events) + 1)
            events.append(("spin_kernel", t0 - 9000, t0 - 8500))
            events.append(("reduce_kernel_flush", t0 - 8000, t0 - 2000))
            events.append(("spin_kernel", t0 - 1000, t0 - 500))
            events += replay(t0, extra)
    profiled = {arm: [] for arm in ARMS}
    for i, rep in enumerate(split(events, LAYERS)):
        profiled[ARMS[i // 3]].append(rep)
    timed = {"none": [72.0] * 4, "flush": [78.3] * 4, "flush_sync": [78.0] * 4}
    res = summarize(timed, profiled, LAYERS)
    assert res["verdict"].startswith("EXPLAINED"), res["verdict"]
    assert abs(res["none"]["outside_chain_p50_us"] - 3.5) < 0.01, res["none"]
    timed["none"] = [77.0] * 4
    assert summarize(timed, profiled, LAYERS)["verdict"].startswith("NOT EXPLAINED")
    timed["flush"] = [70.0] * 4
    assert summarize(timed, profiled, LAYERS)["verdict"].startswith("INVALID")
    report(summarize({"none": [72.0] * 4, "flush": [78.3] * 4,
                      "flush_sync": [78.0] * 4}, profiled, LAYERS), "DRY", 0.0)
    print("DRY flush_ab: parser + verdict checks PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out")
    parser.add_argument("--layers", type=int, default=LAYERS)
    parser.add_argument("--blocks", type=int, default=10)
    parser.add_argument("--replays", type=int, default=20)
    parser.add_argument("--profiled", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        return dry_run()
    t_wall = time.monotonic()
    import importlib.util

    import torch

    here = os.environ["SI_MOE_GEMM_DIR"]
    sys.path.insert(0, here)
    import moe_gemm

    def module(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    bench = module("moe_gemm_bench", os.path.join(here, "../../bench/moe_gemm_bench.py"))
    dense = module("dense_gemm_bench", os.path.join(here, "../../bench/dense_gemm_bench.py"))
    from vllm.config import VllmConfig
    from vllm.forward_context import set_forward_context

    layers = args.layers
    device = torch.device("cuda")
    torch.manual_seed(0)
    fns, shared, scratch = [], [], None
    for i in range(layers):
        raw = bench.make_random_weights(E, bench.HIDDEN, INTER, i, device)
        _, layer = bench.build_humming(raw, E, bench.HIDDEN, INTER, device)
        del raw
        w13 = dense.make_weight(2 * INTER, bench.HIDDEN, 2 * i, device)
        w2 = dense.make_weight(bench.HIDDEN, INTER, 2 * i + 1, device)
        shared.append((dense.build_humming(*w13), dense.build_humming(*w2)))
        scratch = scratch or moe_gemm.make_stream_scratch(bench.HIDDEN, INTER, E, device)
        fns.append(moe_gemm.routed_stream(
            layer.w13_weight, layer.w13_weight_scale, layer.w2_weight,
            layer.w2_weight_scale, scratch, num_experts=E, intermediate=INTER,
            swiglu_limit=SWIGLU_LIMIT))
    routes = [bench.make_routing(TOKENS, D, E, 1000 + i, device) for i in range(layers)]
    staged = torch.stack([r[0] for r in routes])
    src_ids = staged.clone()
    src_weights = torch.stack([r[1] for r in routes])
    ids = torch.empty(TOKENS, TOP_K, dtype=torch.int32, device=device)
    weights = torch.empty(TOKENS, TOP_K, dtype=torch.float32, device=device)
    x = torch.randn(TOKENS, bench.HIDDEN, device=device).bfloat16()
    bufs = [torch.empty_like(x) for _ in range(layers)]
    side = torch.cuda.Stream()
    act = torch.empty(TOKENS, INTER, dtype=torch.bfloat16, device=device)
    flush = torch.empty(FLUSH_BYTES // 4, dtype=torch.float32, device=device).normal_()
    sink = torch.empty((), dtype=torch.float32, device=device)

    def run():
        cur = x
        main_stream = torch.cuda.current_stream()
        for i, fn in enumerate(fns):
            nxt = bufs[i]
            torch.add(src_ids[i], 0, out=ids)
            torch.add(src_weights[i], 0, out=weights)
            side.wait_stream(main_stream)
            with torch.cuda.stream(side):
                w13s, w2s = shared[i]
                torch.ops._C.silu_and_mul_with_clamp(act, w13s(cur), SWIGLU_LIMIT, 1.0, 0.0)
                shared_out = w2s(act)
            fn(cur, weights, ids, nxt)
            main_stream.wait_stream(side)
            nxt.add_(shared_out)
            cur = nxt

    with set_forward_context(None, VllmConfig(), num_tokens=TOKENS):
        run()
        torch.accelerator.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        start, end = (torch.Event(enable_timing=True) for _ in range(2))

        def replay(arm, timed):
            src_ids.copy_(staged)
            if arm != "none":
                torch.sum(flush, 0, out=sink)
            if arm == "flush_sync":
                torch.accelerator.synchronize()
            if not timed:
                torch.cuda._sleep(2000)  # delimiter: graph kernels follow
            if timed:
                start.record()
            graph.replay()
            if timed:
                end.record()
                torch.accelerator.synchronize()
                return start.elapsed_time(end) * 1e3 / layers
            return None

        for arm in ARMS:  # clocks, lazy loading
            for _ in range(3):
                replay(arm, True)
        timed = {arm: [] for arm in ARMS}
        for b in range(args.blocks):
            order = ARMS[b % 3:] + ARMS[:b % 3]
            if b % 2:
                order = order[::-1]
            for arm in order:
                timed[arm].append(statistics.median(
                    replay(arm, True) for _ in range(args.replays)))
        torch.accelerator.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            for arm in ARMS:
                for _ in range(args.profiled):
                    torch.cuda._sleep(20000)
                    replay(arm, False)
            torch.cuda._sleep(20000)
            torch.accelerator.synchronize()
        events = [(e.name(), e.start_ns(), e.end_ns()) for e in prof.profiler.kineto_results.events()
                  if e.device_type() == torch.autograd.DeviceType.CUDA and e.end_ns() > e.start_ns()]
    reps = split(events, layers)
    if len(reps) != len(ARMS) * args.profiled:
        raise SystemExit(f"R29F-FLUSH FAIL: {len(reps)} profiled replays parsed")
    profiled = {arm: reps[k * args.profiled:(k + 1) * args.profiled]
                for k, arm in enumerate(ARMS)}
    res = summarize(timed, profiled, layers)
    res["label"] = ("MEASURED single-GPU harness (events: graph; CUPTI via torch.profiler: "
                    "span, lead, period, outside chain)")
    res["device"] = torch.cuda.get_device_name()
    res["layers"], res["D"], res["E"] = layers, D, E
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)
    report(res, res["device"], time.monotonic() - t_wall)


if __name__ == "__main__":
    main()
