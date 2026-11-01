# SPDX-License-Identifier: Apache-2.0
"""Run31 D22 context ablation. The probed last layer has a fixed matched input.

The 40-layer graphs retain the first39 layers' computation and stream ordering;
layer39 reads a common input fixture rather than the prior layer's output.
Only layer39 has recoverable stamps (one global bank); all CUPTI rows are kept.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
import uuid

ARMS = ("standalone", "graph_no_shared", "graph_shared")
PAIRS = 20
LAYER = 39
BOUNDS = [7.0, 11.0]


def split_grade(samples, h200=True):
    """Freeze magnitude and attribution rules before any H200 data."""
    by_pair = {}
    for s in samples:
        if s["arm"] not in ARMS or s["pair"] not in range(PAIRS):
            raise ValueError("unknown arm/pair")
        if s["arm"] in by_pair.setdefault(s["pair"], {}):
            raise ValueError("duplicate arm/pair")
        by_pair[s["pair"]][s["arm"]] = s
    if len(by_pair) != PAIRS or any(set(v) != set(ARMS) for v in by_pair.values()):
        return {"valid": False, "verdict": "INVALID: incomplete planned20 triplets"}
    if not all(s.get("valid", False) for s in samples):
        return {"valid": False, "verdict": "INVALID: malformed/missing evidence or correctness"}
    if not h200:
        return {"valid": False, "verdict": "PLUMBING ONLY: not H200; graph-tail/input-clamp caveat"}
    deltas = []
    for i in range(PAIRS):
        a, n, c = [by_pair[i][k]["metrics"] for k in ARMS]
        dn = n["duration"] - a["duration"]
        dc = c["duration"] - n["duration"]
        edge = n["edge"] + n["wave"] - a["edge"] - a["wave"]
        deltas.append({"pair": i, "predecessor_context": dn, "co_running_context": dc,
                       "total_context": c["duration"] - a["duration"],
                       "predecessor_edge_wave": edge,
                       "predecessor_prologue": n["prologue"] - a["prologue"],
                       "co_running_edge_wave": c["edge"] + c["wave"] - n["edge"] - n["wave"],
                       "co_running_prologue": c["prologue"] - n["prologue"]})
    med = {k: statistics.median(r[k] for r in deltas) for k in deltas[0] if k != "pair"}
    total = med["total_context"]
    context_match = BOUNDS[0] <= total <= BOUNDS[1]
    live = sum(bool(s.get("shared_live")) for s in samples if s["arm"] == "graph_shared")
    # Majority means >=70% of total, with 2us residual tolerance, all frozen.
    pred = (context_match and med["predecessor_context"] >= .7 * total
            and abs(med["co_running_context"]) <= 2.0
            and med["predecessor_edge_wave"] >= med["predecessor_context"] - 2.0)
    corun = (context_match and live >= 18 and med["co_running_context"] >= .7 * total
             and abs(med["predecessor_context"]) <= 2.0)
    label = "PREDECESSOR/LAUNCH EDGE" if pred else "CO-RUNNING WORK" if corun else "UNEXPLAINED"
    return {"valid": True, "verdict": label + ": last-layer graph-tail/input-clamp caveat",
            "frozen_total_range_us": BOUNDS, "total_context_in_range": context_match,
            "shared_live_count": live, "shared_live_denominator": PAIRS,
            "median_deltas_us": med, "paired_deltas_us": deltas,
            "attribution_rule": "70% majority and <=2us other component; predecessor edge+wave within2us; shared opportunity>=18/20",
            "warning": "diagnostic context differences, not removable time or speed gains"}


def dry_run():
    def rows(pred, co, edge):
        out = []
        for pair in range(PAIRS):
            for arm, d, e in zip(ARMS, (30., 30.+pred, 30.+pred+co), (1., 1.+edge, 1.+edge)):
                out.append({"pair": pair, "arm": arm, "valid": True,
                            "metrics": {"duration": d, "edge": e, "wave": .2, "prologue": 8.},
                            "shared_live": True})
        return out
    assert split_grade(rows(8., 1., 8.))["verdict"].startswith("PREDECESSOR")
    assert split_grade(rows(1., 8., 1.))["verdict"].startswith("CO-RUNNING")
    assert split_grade(rows(4., 5., 4.))["verdict"].startswith("UNEXPLAINED")
    assert split_grade(rows(8., 1., 0.))["verdict"].startswith("UNEXPLAINED")
    r = rows(1., 8., 1.)
    for s in r:
        if s["arm"] == "graph_shared" and s["pair"] >= 17:
            s["shared_live"] = False
    assert split_grade(r)["verdict"].startswith("UNEXPLAINED")
    assert not split_grade(r[:-1])["valid"]
    assert not split_grade(r, h200=False)["valid"]
    try:
        split_grade(r + r[:1])
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate not rejected")
    print("DRY CONTEXT PASS: split categories, magnitude, missing/duplicate samples, shared validity, local-only label")


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def append(path, row):
    with path.open("a") as f:
        f.write(json.dumps(row, allow_nan=False) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument("--deadline", type=float, default=math.inf)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if args.dry_run:
        return dry_run()
    from raw_capture import capture, timing_metrics
    import torch
    import moe_gemm
    from vllm.config import VllmConfig
    from vllm.forward_context import set_forward_context

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    def budget():
        if time.monotonic() >= args.deadline:
            raise TimeoutError("context deadline; keep partial raw files, INVALID")
    here = Path(os.environ["SI_MOE_GEMM_DIR"])
    bench = module("moe_gemm_bench", here / "../../bench/moe_gemm_bench.py")
    dense = module("dense_gemm_bench", here / "../../bench/dense_gemm_bench.py")
    route_path = Path(__file__).with_name("routes-d22.json")
    route_config = json.loads(route_path.read_text())
    assert len(route_config["rows"]) == 40
    assert all(len(set(r["ids"])) == 22 for r in route_config["rows"])
    device = torch.device("cuda")
    torch.manual_seed(31)
    scratch = moe_gemm.make_stream_scratch(5120, 576, 64, device)
    ext = moe_gemm.load_stream_extension()
    grid13, grid2 = moe_gemm.stream_grids(device)
    fns, shared = [], []
    for i in range(40):
        budget()
        raw = bench.make_random_weights(64, 5120, 576, i, device)
        _, layer = bench.build_humming(raw, 64, 5120, 576, device)
        del raw
        fns.append(moe_gemm.routed_stream(layer.w13_weight, layer.w13_weight_scale,
                                         layer.w2_weight, layer.w2_weight_scale, scratch,
                                         num_experts=64, intermediate=576, swiglu_limit=10.))
        shared.append((dense.build_humming(*dense.make_weight(1152, 5120, 2*i, device)),
                       dense.build_humming(*dense.make_weight(5120, 576, 2*i+1, device))))
    src_ids = torch.tensor([r["ids"] for r in route_config["rows"]], device=device, dtype=torch.int32).view(40, 6, 6)
    gen = torch.Generator().manual_seed(31)
    w = torch.rand(40, 6, 6, generator=gen) + .1
    src_weights = (w/w.sum(-1, keepdim=True)).to(device)
    ids = torch.empty(6, 6, dtype=torch.int32, device=device)
    weights = torch.empty(6, 6, dtype=torch.float32, device=device)
    x = torch.randn(6, 5120, device=device).bfloat16()
    probe_x = x.clone()
    bufs = {arm: [torch.empty_like(x) for _ in range(40)] for arm in ARMS}
    routed_only = torch.empty_like(x)
    acts = [torch.empty(6, 576, device=device, dtype=torch.bfloat16) for _ in range(40)]
    side = torch.cuda.Stream()
    # Keep Python references alive for every graph's shared outputs/workspace.
    retained = []
    flush = torch.empty((256 << 20)//4, device=device).normal_()
    sink = torch.empty((), device=device)

    def run(arm):
        cur = x
        main_stream = torch.cuda.current_stream()
        selected = range(39, 40) if arm == "standalone" else range(40)
        for i in selected:
            if i == LAYER:
                cur = probe_x
            torch.add(src_ids[i], 0, out=ids)
            torch.add(src_weights[i], 0, out=weights)
            if arm == "graph_shared":
                side.wait_stream(main_stream)
                with torch.cuda.stream(side):
                    h13, h2 = shared[i]
                    torch.ops._C.silu_and_mul_with_clamp(acts[i], h13(cur), 10., 1., 0.)
                    sout = h2(acts[i])
                    retained.append(sout)
            # Final ring writes a distinct buffer so its output can be checked before add.
            target = routed_only if i == LAYER else bufs[arm][i]
            fns[i](cur, weights, ids, target)
            if arm == "graph_shared":
                main_stream.wait_stream(side)
                if i == LAYER:
                    torch.add(target, sout, out=bufs[arm][i])
                else:
                    target.add_(sout)
            cur = target

    graphs = {}
    samples = []
    meta = {"part": "context", "process_id": os.getpid(), "run_uuid": uuid.uuid4().hex,
            "deadline": args.deadline, "device": torch.cuda.get_device_name(),
            "routes_sha256": hashlib.sha256(route_path.read_bytes()).hexdigest(),
            "route_weights": "synthetic normalized seed31; recorded IDs relabelled E64",
            "probe_layer": LAYER, "input_clamped": True, "stamp_scope": "last layer only",
            "graph_tail_caveat": "no next-layer work; not representative of middle-layer successor pressure",
            "knobs": moe_gemm.STREAM_KNOBS, "grid13": grid13, "grid2": grid2,
            "planned_triplets": PAIRS, "frozen_total_context_range_us": BOUNDS}
    (out / "config.json").write_text(json.dumps(meta, indent=2))
    with set_forward_context(None, VllmConfig(), num_tokens=6):
        for arm in ARMS:
            budget()
            for _ in range(3):
                run(arm)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                run(arm)
            graphs[arm] = g
        # All producers/routed/shared graph paths warmed; equality of the common probe.
        ref = None
        for arm in ARMS:
            budget()
            graphs[arm].replay()
            torch.cuda.synchronize()
            observed = routed_only.cpu()
            if not torch.isfinite(observed).all():
                raise ValueError("nonfinite routed probe output")
            if ref is None:
                ref = observed.clone()
            elif not torch.equal(ref, observed):
                raise ValueError("probe routed output differs despite matched input/routes")
        deadline_warm = min(time.monotonic()+1., args.deadline)
        while time.monotonic() < deadline_warm:
            for arm in ARMS:
                graphs[arm].replay()
        torch.cuda.synchronize()
        for pair in range(PAIRS):
            order = ARMS[pair % 3:] + ARMS[:pair % 3]
            if pair % 2:
                order = order[::-1]
            for arm in order:
                budget()
                torch.sum(flush, 0, out=sink)
                torch.cuda.synchronize()
                sid = f"context-p{pair:02d}-{arm}"
                cap = capture(graphs[arm], ext, out, sid, {**meta, "arm": arm, "pair": pair}, grid13, grid2)
                kernels = cap["events"]
                rings = [e for e in kernels if "w13_ring" in e["name"]]
                if len(rings) != (1 if arm == "standalone" else 40):
                    raise ValueError("wrong ring count; cannot map last layer")
                metrics = timing_metrics(cap, index=-1)
                # All ring events retained; final ring is the one whose stamps survive.
                ring = sorted(rings, key=lambda e: e["start_ns"])[-1]
                previous_ring = sorted(rings, key=lambda e: e["start_ns"])[-2]["start_ns"] if len(rings)>1 else -math.inf
                producers = [e for e in kernels if "add" in e["name"] and "BFloat16" not in e["name"]
                             and previous_ring < e["start_ns"] < ring["start_ns"]]
                producers.sort(key=lambda e: e["start_ns"])
                if len(producers) != 2:
                    raise ValueError("ambiguous final-layer route producers")
                # Graph fork scheduling may put the routed branch on a different
                # execution stream from the pre-fork producer.
                if (any(e["pid"] != ring["pid"] for e in producers)
                        or producers[0]["end_ns"] > producers[1]["start_ns"]
                        or producers[1]["end_ns"] > ring["start_ns"]):
                    raise ValueError("final route/ring timestamp ordering or process identity invalid")
                ready = producers[-1]["end_ns"]
                # Final shared W13 is the first Humming after its fork at routes-ready.
                # Require exactly two shared Humming launches in the final-layer region.
                hfinal = [e for e in kernels if "humming" in e["name"].lower() and e["start_ns"] >= ready]
                h13 = min(hfinal, key=lambda e:e["start_ns"]) if len(hfinal)==2 else None
                if arm == "graph_shared" and h13 is None:
                    raise ValueError("ambiguous final shared W13/W2")
                # The after-routes fork in this matched old graph can start just after ready;
                # use shared-live at ring CUPTI start as the opportunity indicator for B.
                live = bool(h13 and h13["start_ns"] <= ring["start_ns"] < h13["end_ns"])
                correct = torch.equal(ref, routed_only.cpu())
                if not correct:
                    raise ValueError("probe output equality failed during collection")
                row = {"sample_id": sid, "pair": pair, "arm": arm, "valid": True,
                       "metrics": metrics, "shared_live": live,
                       "shared_live_boundary": "ring CUPTI start (partB old after-routes fork)",
                       "routes_ready_ns": ready, "ring_start_ns": ring["start_ns"],
                       "shared_w13": h13, "trace": cap["trace"], "correct": correct,
                       "all_layer_w13_durations_us": [(e["end_ns"]-e["start_ns"])/1000 for e in sorted(rings,key=lambda e:e["start_ns"])]}
                append(out/"samples.jsonl", row)
                append(out/"warp_stamps.jsonl", {"sample_id":sid, "stamps":cap["stamps"]})
                for e in kernels:
                    append(out/"kernel_events.jsonl", {"sample_id":sid, **e})
                samples.append(row)
    result = split_grade(samples, h200="H200" in meta["device"])
    result["metadata"] = meta
    (out/"result.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print("VERDICT R31-CONTEXT", result["verdict"], flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"VERDICT R31-CONTEXT INVALID: {type(exc).__name__}: {exc}", flush=True)
        raise
