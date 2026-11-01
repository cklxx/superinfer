# SPDX-License-Identifier: Apache-2.0
"""Split w13_ring's fixed cost (run 29a fit intercept 21.53 us) with warp stamps.

One E=64 layer (d_sweep.py's layer 0 weights), stream.cu built with
SI_MOE_DIAG=SI_STAMPS. Cases: 6 tokens with top_k = D all routed to the same D
experts for D = 1, 2, 4 (top-6 routes need D >= 6), plus top-6 synthetic
routes at D = 6 and 22. Per case, 20 trials of: 256 MB read flush, one ring
call, stamps read back; plus 5 profiled trials for the w13_ring kernel
duration. Per w13 warp the stamps give start, streaming start (first batch in
flight, x staged) and end, so per case (medians over trials):

  launch wave = start max - start min      prologue = stream p50 - start p50
  streaming   = end p50 - stream p50       tail     = end max - end p50
  in-kernel span = end max - start min     edge     = CUPTI duration - span

and a linear fit of each part over D = 1, 2, 4 gives its D = 0 intercept.

v2 adds two arms beside the unchanged cold one (mode "cold"):
- "warm_in": after the flush, x / topk_ids / topk_weights are re-read by small
  copy kernels, so only the weights are cold (as in serving); D = 1, 2, 4;
- "shared": the shared expert's W13 Humming GEMM (2 x 576 by 5120) launched on
  a side stream just before the ring, as graph_proxy --shared; cold; D = 1, 22.
  Its edge and duration minus the cold arm's give the residency stall.

    SI_MOE_DIAG=SI_STAMPS python3 w13_stamps.py      (--dry-run: CPU, synthetic)
"""

import argparse
import json
import os
import statistics
import sys
import time

TOKENS, INTER, E, SWIGLU_LIMIT = 6, 576, 64, 10.0
FLUSH_BYTES = 256 << 20
CASES = ((1, 1, "cold"), (2, 2, "cold"), (4, 4, "cold"), (6, 6, "cold"), (22, 6, "cold"),
         (1, 1, "warm_in"), (2, 2, "warm_in"), (4, 4, "warm_in"),
         (1, 1, "shared"), (22, 6, "shared"))  # (D, top_k, mode)
PARTS = ("duration", "span", "edge", "wave", "prologue", "streaming", "tail")


def parts(rows):
    """w13 warp rows [(start, stream, end)] in ns -> timing parts in us."""
    start = sorted(r[0] for r in rows)
    stream = sorted(r[1] for r in rows)
    end = sorted(r[2] for r in rows)

    def p50(v):
        return v[len(v) // 2]

    return {
        "span": (end[-1] - start[0]) / 1e3,
        "wave": (start[-1] - start[0]) / 1e3,
        "prologue": (p50(stream) - p50(start)) / 1e3,
        "streaming": (p50(end) - p50(stream)) / 1e3,
        "tail": (end[-1] - p50(end)) / 1e3,
    }


def fit(xs, ys):
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return my - b * mx, b


def summarize(per_case):
    res = {"cases": per_case}
    for mode, key in (("cold", "fit_D124"), ("warm_in", "fit_D124_warm_in")):
        small = [c for c in per_case if c["D"] in (1, 2, 4) and c["mode"] == mode]
        if len(small) < 3:
            continue
        res[key] = {}
        for p in PARTS:
            a, b = fit([c["D"] for c in small], [c[p] for c in small])
            res[key][p] = {"intercept": a, "slope": b}
    res["shared_minus_cold"] = {}
    for c in per_case:
        if c["mode"] != "shared":
            continue
        ref = next(r for r in per_case if r["mode"] == "cold" and r["D"] == c["D"])
        res["shared_minus_cold"][str(c["D"])] = {p: c[p] - ref[p] for p in PARTS}
    return res


def report(res, device):
    for c in res["cases"]:
        print(f"MEASURED {device} w13_ring {c['mode']} D={c['D']} top_k={c['top_k']}: duration "
              f"{c['duration']:.2f} | span {c['span']:.2f} = wave {c['wave']:.2f}, "
              f"prologue {c['prologue']:.2f}, streaming {c['streaming']:.2f}, tail "
              f"{c['tail']:.2f} | edge {c['edge']:.2f} us (medians of {c['trials']} "
              f"stamped, {c['profiled']} profiled trials; read flush)")
    for key in ("fit_D124", "fit_D124_warm_in"):
        f = res.get(key)
        if f:
            print(f"MEASURED w13_ring {key.replace('fit_D124', 'cold').replace('cold_', '')} "
                  "fit over D=1,2,4, intercept / slope us: " + "; ".join(
                      f"{p} {f[p]['intercept']:.2f} / {f[p]['slope']:.3f}" for p in PARTS))
    for d, diff in res["shared_minus_cold"].items():
        print(f"MEASURED w13_ring shared - cold at D={d}, us: " + ", ".join(
            f"{p} {v:+.2f}" for p, v in diff.items()))
    print("R29F-STAMPS DONE (cold duration intercept vs si-moe CLAIMS S1 9.7-14, "
          "not run 29a 19.27 / 21.53: the cold arm has no shared expert)")


def dry_run():
    import random
    rnd = random.Random(0)
    per_case = []
    for d, k, mode in CASES:
        rows = []
        for _ in range(1024):
            s = rnd.uniform(0, 3000)
            stall = 9000 if mode == "shared" else 0
            rows.append((s + stall, s + stall + 6000,
                         s + stall + 6000 + 900 * d + rnd.uniform(0, 500)))
        c = parts(rows)
        c.update(D=d, top_k=k, mode=mode, duration=c["span"] + 2.0 + stall / 1e3,
                 trials=1, profiled=1)
        c["edge"] = c["duration"] - c["span"]
        per_case.append(c)
    res = summarize(per_case)
    assert abs(res["fit_D124"]["prologue"]["intercept"] - 6.0) < 0.3, res["fit_D124"]
    assert abs(res["fit_D124"]["edge"]["intercept"] - 2.0) < 1e-6
    assert abs(res["shared_minus_cold"]["1"]["edge"] - 9.0) < 1e-6, res["shared_minus_cold"]
    report(res, "DRY")
    print("DRY w13_stamps: parts + fit checks PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out")
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--profiled", type=int, default=5)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        return dry_run()
    import importlib.util

    import torch

    here = os.environ["SI_MOE_GEMM_DIR"]
    sys.path.insert(0, here)
    import moe_gemm

    if "SI_STAMPS" not in moe_gemm.DIAG:
        raise SystemExit("R29F-STAMPS FAIL: set SI_MOE_DIAG=SI_STAMPS")
    spec = importlib.util.spec_from_file_location(
        "moe_gemm_bench", os.path.join(here, "../../bench/moe_gemm_bench.py"))
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    spec = importlib.util.spec_from_file_location(
        "dense_gemm_bench", os.path.join(here, "../../bench/dense_gemm_bench.py"))
    dense = importlib.util.module_from_spec(spec)
    sys.modules["dense_gemm_bench"] = dense
    spec.loader.exec_module(dense)
    device = torch.device("cuda")
    torch.manual_seed(0)
    raw = bench.make_random_weights(E, bench.HIDDEN, INTER, 0, device)
    _, layer = bench.build_humming(raw, E, bench.HIDDEN, INTER, device)
    del raw
    fn = moe_gemm.routed_stream(
        layer.w13_weight, layer.w13_weight_scale, layer.w2_weight, layer.w2_weight_scale,
        moe_gemm.make_stream_scratch(bench.HIDDEN, INTER, E, device),
        num_experts=E, intermediate=INTER, swiglu_limit=SWIGLU_LIMIT)
    ext = moe_gemm.load_stream_extension()
    grid13, _ = moe_gemm.stream_grids(device)
    x = torch.randn(TOKENS, bench.HIDDEN, device=device).bfloat16()
    out = torch.empty_like(x)
    flush = torch.empty(FLUSH_BYTES // 4, dtype=torch.float32, device=device).normal_()
    sink = torch.empty((), dtype=torch.float32, device=device)
    shared_w13 = dense.build_humming(*dense.make_weight(2 * INTER, bench.HIDDEN, 0, device))
    side = torch.cuda.Stream()
    x_copy = torch.empty_like(x)
    gen = torch.Generator().manual_seed(5)
    per_case = []

    def call(mode, ids, w):
        torch.sum(flush, 0, out=sink)
        if mode == "warm_in":  # only the weights stay cold, as in serving
            torch.add(x, 0, out=x_copy)
            ids.add(0)
            w.add(0)
        if mode == "shared":
            main = torch.cuda.current_stream()
            side.wait_stream(main)
            with torch.cuda.stream(side):
                shared_w13(x)
            fn(x, w, ids, out)
            main.wait_stream(side)
        else:
            fn(x, w, ids, out)

    for d, k, mode in CASES:
        if k == 6:
            ids, w = bench.make_routing(TOKENS, d, E, 2000 + d, device)
        else:
            experts = torch.randperm(E, generator=gen)[:d].to(torch.int32)
            ids = experts.repeat(TOKENS, 1).contiguous().to(device)
            w = torch.full((TOKENS, k), 1.0 / k, device=device)
        deadline = time.time() + 1.0  # leave the idle clock state
        while time.time() < deadline:
            fn(x, w, ids, out)
        trials = []
        for _ in range(args.trials):
            call(mode, ids, w)
            torch.accelerator.synchronize()
            s = torch.tensor(ext.take_stamps()).view(2, -1, 5)[0, : grid13 * 8]
            rows = s[s[:, 2] > 0][:, :3].tolist()
            if len(rows) != grid13 * 8:
                raise SystemExit(f"R29F-STAMPS FAIL: {len(rows)} w13 warps, want {grid13 * 8}")
            trials.append(parts(rows))
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            for _ in range(args.profiled):
                call(mode, ids, w)
            torch.accelerator.synchronize()
        dur = [(e.end_ns() - e.start_ns()) / 1e3 for e in prof.profiler.kineto_results.events()
               if e.device_type() == torch.autograd.DeviceType.CUDA and "w13_ring" in e.name()]
        if len(dur) != args.profiled:
            raise SystemExit(f"R29F-STAMPS FAIL: {len(dur)} profiled w13_ring kernels")
        c = {p: statistics.median(t[p] for t in trials) for p in trials[0]}
        c.update(D=d, top_k=k, mode=mode, duration=statistics.median(dur), trials=args.trials,
                 profiled=args.profiled)
        c["edge"] = c["duration"] - c["span"]
        per_case.append(c)
    res = summarize(per_case)
    res["label"] = "MEASURED stamps (globaltimer, 32 ns step) + CUPTI kernel duration"
    res["device"] = torch.cuda.get_device_name()
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)
    report(res, res["device"])


if __name__ == "__main__":
    main()
