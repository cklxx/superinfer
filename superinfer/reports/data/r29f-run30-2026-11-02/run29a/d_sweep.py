# SPDX-License-Identifier: Apache-2.0
"""Ring MoE time versus distinct experts D, cold L2, recorded and synthetic rows.

Harness as route-replay r2 (graph_proxy --shared at mode 0): 40 layers with
their own cold weights (E=64), per-layer route writes, the shared expert forked
on a side stream and joined by the add, one CUDA graph. The graph reads its
routes from one static [40, 6, 6] tensor; every replay first copies in 40
patterns with the swept D (device to device, outside the timed region), then
reads a 256 MB buffer to flush L2.

- recorded: run-26 router id rows with exactly D distinct experts (cycled when
  fewer than needed), relabelled per layer onto seeded distinct slots of E;
- synthetic: bench.make_routing(6, D, E, seed), slots cycling over D experts.

Timed replays (CUDA events, unprofiled) give the full graph us/layer. A
separate profiled pass per block (torch.profiler / CUPTI kernel records) gives
per-layer chain segments: routes ready -> w13_ring end, w13_act, w2_ring
(end - w13_act end), w2_sum, join add, and routes ready -> add end. Fits
us = a + b * D per quantity over the D grid, per block, with a 95% t interval
across blocks. Prints MEASURED rows and the frozen CLAIMS classification.

    python d_sweep.py --input DIR --sha SHA256 --out result.json
"""

import argparse
import hashlib
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path

LAYERS, IDS, TOP_K, TOKENS = 40, 36, 6, 6
INTER, SWIGLU_LIMIT = 576, 10.0
D_GRID = (10, 14, 18, 22, 26, 30, 36)
# Routed weights + e8m0 scales read per expert per layer (stream_stamps.py).
BYTES13, BYTES2 = 1152 * 5120 * 17 // 32, 5120 * 576 * 17 // 32
SHARED_BYTES = (1280 * 5120 + 5120 * 640) * 33 // 32
PEAK_TBS = 4.04
# Frozen in CLAIMS.md: marginal TB/s = bytes per expert / slope.
BYTES_BOUND_TBS, LATENCY_BOUND_TBS = 0.75 * PEAK_TBS, 0.50 * PEAK_TBS
# Frozen control: synthetic D=22 graph us/layer, run-23 71.0 at D=21 + 1.58 (r2 fit).
CONTROL_D, CONTROL_US, CONTROL_TOL = 22, 72.6, 2.5
SEGMENTS = ("w13_ring", "w13_act", "w2_ring", "w2_sum", "add")
FLUSH_BYTES = 256 << 20


def relabel(ids, num_experts, seed):
    """Map one layer's 36 ids onto distinct slots, keeping the row pattern."""
    order = list(dict.fromkeys(ids))
    slots = random.Random(seed).sample(range(num_experts), len(order))
    mapping = dict(zip(order, slots))
    return [mapping[e] for e in ids]


def load_input(directory, sha):
    meta = json.loads((directory / "meta.json").read_text())
    data = (directory / "routes.bin").read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != sha or digest != meta["routes_bin_sha256"]:
        raise SystemExit(f"D-SWEEP INPUT FAIL: sha {digest}")
    steps, layers, ids = meta["shape"]
    if (layers, ids) != (LAYERS, IDS) or len(data) != 2 * steps * layers * ids:
        raise SystemExit("D-SWEEP INPUT FAIL: shape")
    values = memoryview(data).cast("h")
    return [list(values[i * IDS:(i + 1) * IDS]) for i in range(steps * layers)]


def recorded_pool(rows, d):
    return [r for r in rows if len(set(r)) == d]


def synthetic_row(d, num_experts, seed):
    """bench.make_routing's ids for 6 tokens, without torch."""
    experts = random.Random(seed).sample(range(num_experts), d)
    return [experts[slot % d] for slot in range(TOKENS * TOP_K)]


def plan(rows, d, arm, num_experts, blocks, replays, layers):
    """[block][replay][layer] -> 36 ids with exactly d distinct experts."""
    pool = recorded_pool(rows, d) if arm == "recorded" else None
    out, n = [], 0
    for b in range(blocks):
        block = []
        for r in range(replays):
            step = []
            for i in range(layers):
                seed = (d << 24) | (b << 16) | (r << 8) | i
                if arm == "recorded":
                    ids = relabel(pool[n % len(pool)], num_experts, seed)
                    n += 1
                else:
                    ids = synthetic_row(d, num_experts, seed)
                step.append(ids)
            block.append(step)
        out.append(block)
    return out


def segments(kernels, layers):
    """Per-layer chain segments (us) from one replay's (name, start_ns, end_ns).

    Routes ready = the latest end of any of the 16 preceding kernels that
    ended before w13_ring started (the route-write adds). The join add is the
    first bf16 add that starts after w2_sum starts.
    """
    ks = sorted(kernels, key=lambda k: k[1])
    rows = []
    for i, (name, start, _) in enumerate(ks):
        if "w13_ring" not in name:
            continue
        before = [k[2] for k in ks[max(0, i - 16):i] if k[2] <= start]
        if not before:
            raise ValueError("no kernel before w13_ring")
        prev = anchor = max(before)
        seen = {}
        for k in ks[i:i + 48]:
            short = next((s for s in SEGMENTS[:4] if s in k[0]), None)
            if short and short not in seen:
                seen[short] = k
            elif ("w2_sum" in seen and "add" in k[0] and "BFloat16" in k[0]
                  and k[1] >= seen["w2_sum"][1]):
                seen["add"] = k
                break
        if len(seen) != len(SEGMENTS):
            raise ValueError(f"incomplete layer: {sorted(seen)}")
        row = {"launch_gap": (start - anchor) / 1e3}
        for s in SEGMENTS:
            row[s] = (seen[s][2] - prev) / 1e3
            prev = seen[s][2]
        row["chain"] = (seen["add"][2] - anchor) / 1e3
        row["w13_ring_dur"] = (seen["w13_ring"][2] - start) / 1e3
        row["w2_ring_dur"] = (seen["w2_ring"][2] - seen["w2_ring"][1]) / 1e3
        rows.append(row)
    if len(rows) != layers:
        raise ValueError(f"{len(rows)} layers in one replay, want {layers}")
    return rows


def fit(xs, ys):
    """Least-squares intercept, slope and max |residual|."""
    mx, my = statistics.mean(xs), statistics.mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    intercept = my - slope * mx
    resid = max(abs(y - intercept - slope * x) for x, y in zip(xs, ys))
    return intercept, slope, resid


def t_interval(values):
    t95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365,
           9: 2.306, 10: 2.262, 11: 2.228, 12: 2.201, 16: 2.131, 20: 2.093}
    n = len(values)
    mean = statistics.mean(values)
    half = t95.get(n, 1.96) * statistics.stdev(values) / math.sqrt(n) if n > 1 else math.inf
    return mean, half


def classify(slope_ci, bytes_per_expert, device):
    """CLAIMS.md class from the 95% slope interval (us per expert)."""
    if "H200" not in device:
        return "N/A (the 4.04 TB/s classes apply to H200 only)"
    lo, hi = slope_ci
    floor = bytes_per_expert / (PEAK_TBS * 1e6)
    if hi < 0.95 * floor:
        return "INVALID (slope below the 4.04 TB/s byte time: weights not all read from DRAM)"
    bytes_bound = bytes_per_expert / (BYTES_BOUND_TBS * 1e6)
    latency_bound = bytes_per_expert / (LATENCY_BOUND_TBS * 1e6)
    if hi <= bytes_bound:
        return "BYTES-BOUND"
    if lo >= latency_bound:
        return "PER-EXPERT-LATENCY-BOUND"
    if lo > bytes_bound and hi < latency_bound:
        return "MIXED"
    return "UNRESOLVED (interval crosses a class boundary)"


def bytes_table(d):
    routed13, routed2 = d * BYTES13, d * BYTES2
    return {"w13_ring_bytes": routed13, "w2_ring_bytes": routed2,
            "routed_bytes": routed13 + routed2, "shared_bytes": SHARED_BYTES,
            "w13_ring_us_at_4.04": routed13 / (PEAK_TBS * 1e6),
            "w2_ring_us_at_4.04": routed2 / (PEAK_TBS * 1e6),
            "routed+shared_us_at_4.04": (routed13 + routed2 + SHARED_BYTES) / (PEAK_TBS * 1e6)}


def summarize(per_block, d_grid, device):
    """per_block[q][block][d] -> us; returns medians, fits and intervals."""
    out = {}
    per_expert = {"w13_ring": BYTES13, "w2_ring": BYTES2, "chain": BYTES13 + BYTES2,
                  "graph": BYTES13 + BYTES2}
    for q, blocks in per_block.items():
        med = {d: statistics.median(b[d] for b in blocks) for d in d_grid}
        a, s, r = fit(list(d_grid), [med[d] for d in d_grid])
        slopes = [fit(list(d_grid), [b[d] for d in d_grid])[1] for b in blocks]
        intercepts = [fit(list(d_grid), [b[d] for d in d_grid])[0] for b in blocks]
        sm, sh = t_interval(slopes)
        im, ih = t_interval(intercepts)
        row = {"median_us_by_D": {str(d): round(med[d], 3) for d in d_grid},
               "fit_on_medians": {"intercept": a, "slope": s, "max_abs_residual": r},
               "slope_ci95": [sm - sh, sm + sh], "intercept_ci95": [im - ih, im + ih]}
        if q in per_expert:
            row["marginal_TBps"] = per_expert[q] / (s * 1e6) if s > 0 else None
            row["class"] = classify((sm - sh, sm + sh), per_expert[q], device)
        out[q] = row
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--sha", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--num-experts", type=int, default=64)
    parser.add_argument("--layers", type=int, default=LAYERS)
    parser.add_argument("--blocks", type=int, default=10)
    parser.add_argument("--replays", type=int, default=20)
    parser.add_argument("--profiled", type=int, default=4)
    args = parser.parse_args()
    t0 = time.monotonic()
    rows = load_input(args.input, args.sha)
    layers, E = args.layers, args.num_experts
    if max(D_GRID) > E:
        raise SystemExit("D-SWEEP: num_experts below the largest D")
    arms = ("recorded", "synthetic")
    available = {d: len(recorded_pool(rows, d)) for d in D_GRID}
    plans = {(d, arm): plan(rows, d, arm, E, args.blocks, args.replays + args.profiled, layers)
             for d in D_GRID for arm in arms}

    import torch

    here = os.environ["SI_MOE_GEMM_DIR"]
    sys.path.insert(0, here)
    import importlib.util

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

    device = torch.device("cuda")
    torch.manual_seed(0)
    fns, shared, scratch = [], [], None
    for layer_idx in range(layers):
        raw = bench.make_random_weights(E, bench.HIDDEN, INTER, layer_idx, device)
        _, layer = bench.build_humming(raw, E, bench.HIDDEN, INTER, device)
        del raw
        w13 = dense.make_weight(2 * INTER, bench.HIDDEN, 2 * layer_idx, device)
        w2 = dense.make_weight(bench.HIDDEN, INTER, 2 * layer_idx + 1, device)
        shared.append((dense.build_humming(*w13), dense.build_humming(*w2)))
        scratch = scratch or moe_gemm.make_stream_scratch(bench.HIDDEN, INTER, E, device)
        fns.append(moe_gemm.routed_stream(
            layer.w13_weight, layer.w13_weight_scale, layer.w2_weight,
            layer.w2_weight_scale, scratch, num_experts=E, intermediate=INTER,
            swiglu_limit=SWIGLU_LIMIT))
    t_weights = time.monotonic()
    staged = {key: torch.tensor(p, dtype=torch.int32).view(
        args.blocks, args.replays + args.profiled, layers, TOKENS, TOP_K).to(device)
        for key, p in plans.items()}
    src_ids = staged[(D_GRID[0], "synthetic")][0, 0].clone()
    gen = torch.Generator().manual_seed(1)
    w = torch.rand(layers, TOKENS, TOP_K, generator=gen) + 0.1
    src_weights = (w / w.sum(-1, keepdim=True)).to(device)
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

        def replay(key, b, r, timed):
            src_ids.copy_(staged[key][b, r])
            torch.sum(flush, 0, out=sink)  # read flush: evicts L2 with clean lines
            if timed:
                start.record()
            graph.replay()
            if timed:
                end.record()
                torch.accelerator.synchronize()
                return start.elapsed_time(end) * 1e3 / layers
            return None

        for key in plans:  # clocks, lazy loading
            for r in range(3):
                replay(key, 0, r, True)
        timed = {key: [] for key in plans}
        prof_rows = {key: [] for key in plans}
        order = list(plans)
        for b in range(args.blocks):
            keys = order[b % len(order):] + order[:b % len(order)]
            if b % 2:
                keys.reverse()
            for key in keys:
                timed[key].append(statistics.median(
                    replay(key, b, r, True) for r in range(args.replays)))
            torch.accelerator.synchronize()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                for key in keys:
                    torch.cuda._sleep(20000)  # arm delimiter
                    for r in range(args.replays, args.replays + args.profiled):
                        replay(key, b, r, False)
                torch.accelerator.synchronize()
            kern = sorted(((e.name(), e.start_ns(), e.end_ns()) for e in prof.profiler.kineto_results.events()
                           if e.device_type() == torch.autograd.DeviceType.CUDA and e.end_ns() > e.start_ns()),
                          key=lambda k: k[1])
            marks = [i for i, k in enumerate(kern) if "spin" in k[0].lower()] + [len(kern)]
            if len(marks) != len(keys) + 1:
                raise SystemExit(f"D-SWEEP PROFILE FAIL: {len(marks) - 1} delimiters, want {len(keys)}")
            for j, key in enumerate(keys):
                chunk = kern[marks[j] + 1:marks[j + 1]]
                try:
                    layer_rows = segments(chunk, layers * args.profiled)
                except ValueError as e:
                    raise SystemExit(f"D-SWEEP PROFILE FAIL: {key}: {e}")
                prof_rows[key].append({q: statistics.median(row[q] for row in layer_rows)
                                       for q in layer_rows[0]})

    t_done = time.monotonic()
    result = {"label": "MEASURED single-GPU harness timing (events: graph; CUPTI via torch.profiler: segments). "
                       "Bytes columns are MODEL (weight bytes / 4.04 TB/s).",
              "device": torch.cuda.get_device_name(), "num_experts": E, "layers": layers,
              "input_sha256": args.sha, "D_grid": list(D_GRID), "recorded_rows_available": available,
              "blocks": args.blocks, "timed_replays": args.replays, "profiled_replays": args.profiled,
              "bytes_by_D": {str(d): bytes_table(d) for d in D_GRID},
              "peak_allocated_GiB": torch.cuda.max_memory_allocated() / 2**30,
              "peak_reserved_GiB": torch.cuda.max_memory_reserved() / 2**30,
              "wall_s": {"plans+weights": t_weights - t0, "sweep": t_done - t_weights}, "arms": {}}
    for arm in arms:
        per_block = {"graph": [{d: timed[(d, arm)][b] for d in D_GRID} for b in range(args.blocks)]}
        for q in prof_rows[(D_GRID[0], arm)][0]:
            per_block[q] = [{d: prof_rows[(d, arm)][b][q] for d in D_GRID} for b in range(args.blocks)]
        result["arms"][arm] = summarize(per_block, D_GRID, result["device"])
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"MEASURED {result['device']}: ring +shared {layers} layers, E={E}, cold L2, "
          f"{args.blocks} blocks; recorded rows available {available}; peak allocated "
          f"{result['peak_allocated_GiB']:.2f} GiB, reserved {result['peak_reserved_GiB']:.2f} GiB")
    for arm in arms:
        for q in ("graph", "chain", "w13_ring", "w2_ring", "w13_act", "w2_sum"):
            row = result["arms"][arm][q]
            f = row["fit_on_medians"]
            meds = " ".join(f"{d}:{row['median_us_by_D'][str(d)]:.2f}" for d in D_GRID)
            extra = (f"; marginal {row['marginal_TBps']:.2f} TB/s; {row['class']}"
                     if "class" in row and row["marginal_TBps"] else "")
            print(f"MEASURED {arm} {q}: {meds} | slope {f['slope']:.3f} us/expert "
                  f"[{row['slope_ci95'][0]:.3f}, {row['slope_ci95'][1]:.3f}], intercept "
                  f"{f['intercept']:.2f} [{row['intercept_ci95'][0]:.2f}, {row['intercept_ci95'][1]:.2f}], "
                  f"max resid {f['max_abs_residual']:.2f}{extra}")
    rec = result["arms"]["recorded"]
    control = result["arms"]["synthetic"]["graph"]["median_us_by_D"][str(CONTROL_D)]
    result["control"] = {"synthetic_graph_us": control, "want": CONTROL_US, "tol": CONTROL_TOL,
                         "ok": abs(control - CONTROL_US) <= CONTROL_TOL}
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(f"MEASURED wall: plans+weights {t_weights - t0:.1f} s, sweep {t_done - t_weights:.1f} s")
    verdict = "; ".join(f"{q} {rec[q]['class']}" for q in ("w13_ring", "w2_ring", "chain"))
    if not result["control"]["ok"]:
        verdict = f"INVALID (synthetic D={CONTROL_D} control {control:.2f}, want {CONTROL_US}+/-{CONTROL_TOL})"
    print("SLICE D-SWEEP " + verdict)


if __name__ == "__main__":
    main()
