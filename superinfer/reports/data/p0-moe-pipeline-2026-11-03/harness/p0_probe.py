# SPDX-License-Identifier: Apache-2.0
"""P0 of the pipelined MoE kernel on one H200 (PIPELINE.md §5, CLAIMS record 6).

Order: runtime resource gate (stop if it fails), fixture, eager correctness
(ruled gate, every policy x replays + a 50-launch burst), big_fuse launch
calibration, 40-layer graphs per arm, interleaved CUPTI rounds with raw stamps,
then grade.py. Runner-owned: --out and an absolute time.monotonic --deadline.
No CUDA work on import; --dry-run is CPU only.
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

import grade

H = Path(__file__).resolve().parent
CHECK_LAYERS = (0, 5, 10, 15, 20, 25, 30, 39)
REPLAYS, STRESS = 3, 50
SPIN_NS = 12_000  # big_fuse's 12 µs (run 27 CUPTI)
ROUTER_CTAS, ROUTER_TARGET_US, ROUTER_START_NS = 6, 9.15, 6_500
FLUSH_BYTES = 256 << 20
HIDDEN, INTER, HC = 5120, 576, 4
PIPE_POLICY = {"A1": (0, 1), "A1-noS": (0, 1), "A1-probe": (0, 1),
               "A1-static": (1, 1), "A1-ahead2": (0, 2)}
THREADS, REGS, RING_LIMIT, MIN_REGS_LEFT, MIN_SMEM_LEFT = 384, 152, 230_400, 5376, 1024


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class Journal:
    def __init__(self, root):
        self.root = Path(root)

    def row(self, name, value):
        with (self.root / f"{name}.jsonl").open("a") as f:
            f.write(json.dumps(value, allow_nan=False, default=str) + "\n")
            f.flush()


def gate(ok, reason, kind="invalid", **evidence):
    return {"ok": bool(ok), "reason": None if ok else reason, "kind": kind, **evidence}


def resource_gate(ext, props, policies):
    """cudaFuncGetAttributes + occupancy for every timed instantiation."""
    regs_sm = getattr(props, "regs_per_multiprocessor", None) or 65536
    smem_sm = getattr(props, "shared_memory_per_multiprocessor", None) or 233472
    rows, bad = [], []
    for policy, ahead in policies:
        for stamp in (False, True):
            regs, static, dyn, local, occ = ext.resources(policy, ahead, stamp)
            per_warp = math.ceil(regs * 32 / 256) * 256
            row = {"policy": policy, "ahead": ahead, "stamp": stamp, "regs": regs,
                   "static_smem": static, "dynamic_smem": dyn, "local": local,
                   "ctas_per_sm": occ,
                   "regs_left_per_sm": regs_sm - per_warp * THREADS // 32,
                   "smem_left_per_sm": smem_sm - (static + dyn + 1024)}
            checks = {"regs == 152": regs == REGS, "local == 0": local == 0,
                      "smem <= 230400": static + dyn <= RING_LIMIT,
                      "1 CTA/SM": occ == 1,
                      "regs left >= 5376": row["regs_left_per_sm"] >= MIN_REGS_LEFT,
                      "smem left >= 1 KB": row["smem_left_per_sm"] >= MIN_SMEM_LEFT}
            row["checks"] = checks
            bad += [f"{policy}/{ahead}/{stamp}: {k}" for k, v in checks.items() if not v]
            rows.append(row)
    regs, static, _, local, _ = ext.probe_resources()
    probe = {"regs": regs, "static_smem": static, "local": local}
    if regs != 56 or local:
        bad.append(f"probe regs {regs} local {local}")
    return gate(not bad, "; ".join(bad), rows=rows, probe=probe,
                regs_per_sm=regs_sm, smem_per_sm=smem_sm)


def cupti_resource_gate(events_by_arm, runtime, grid, raw):
    """Observed launch args: our kernel as intended; the probe as big_fuse."""
    bad, seen = [], {}
    want_smem = {r["stamp"]: r["static_smem"] + r["dynamic_smem"] for r in runtime["rows"]}
    for arm, events in events_by_arm.items():
        for e in events:
            for key in (grade.PIPE, grade.PROBE, grade.BIG_FUSE):
                if key not in e["name"]:
                    continue
                try:
                    r = raw.launch_resources(e)
                except raw.InvalidSample as exc:
                    bad.append(f"{arm} {key}: {exc}")
                    continue
                keep = ("grid", "block", "registers_per_thread", "shared_memory_total")
                seen.setdefault(key, set()).add(json.dumps({k: r[k] for k in keep}))
    found = {k: [json.loads(v) for v in vs] for k, vs in seen.items()}
    pipe = found.get(grade.PIPE, [])
    if not pipe or any(r["grid"] != [grid, 1, 1] or r["block"] != [THREADS, 1, 1]
                       or r["registers_per_thread"] != REGS
                       or r["shared_memory_total"] != want_smem[True] for r in pipe):
        bad.append(f"pipelined launch args {pipe}")
    fuse, probe = found.get(grade.BIG_FUSE, []), found.get(grade.PROBE, [])
    if len(fuse) != 1 or len(probe) != 1:
        bad.append(f"big_fuse {fuse} / probe {probe} not one launch config each")
    else:
        f, p = fuse[0], probe[0]
        if (p["grid"], p["block"], p["registers_per_thread"]) != (
                f["grid"], f["block"], f["registers_per_thread"]) or \
                p["shared_memory_total"] < f["shared_memory_total"]:
            bad.append(f"probe {p} is not big_fuse's resource twin {f}")
    return gate(not bad, "; ".join(bad), observed=found)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument("--deadline", type=float, default=math.inf)
    p.add_argument("--build-evidence", type=Path)
    p.add_argument("--local", action="store_true", help="4070 plumbing only")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if args.dry_run:
        grade.dry_run()
        print("p0_probe dry_run PASS: grade module; GPU untouched")
        return 0

    import numpy as np
    import torch

    out = args.out
    for sub in ("traces", "stamps"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    journal = Journal(out)
    t_start = time.monotonic()

    def budget(what):
        if time.monotonic() >= args.deadline:
            raise TimeoutError(f"deadline before {what}; partial raw files kept, INVALID")
        journal.row("progress", {"t": round(time.monotonic() - t_start, 3), "step": what})

    moe = Path(os.environ["SI_MOE_GEMM_DIR"]).resolve()
    sys.path[:0] = [str(moe), str(moe / "../../bench")]
    import check_pipeline as chk
    import moe_gemm
    import pipeline
    raw = module("raw_capture", moe / "../../reports/data/r31-w13-context-2026-11-02/harness/raw_capture.py")
    dense = module("dense_gemm_bench", moe / "../../bench/dense_gemm_bench.py")
    msr = module("mhc_stats_ref", moe / "../../bench/mhc_stats_ref.py")
    from vllm.config import VllmConfig
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.kernels.mhc.warmup import (
        MHC_PRE_NORM_KERNEL,
        compute_mhc_pre_num_splits,
    )
    import vllm._custom_ops  # noqa: F401  (torch.ops._C)
    import vllm.utils.deep_gemm as dg

    dev = torch.device("cuda")
    props = torch.cuda.get_device_properties(dev)
    grid = props.multi_processor_count
    ext = pipeline.load_extension(dev)
    gates = {}
    meta = {"run_uuid": uuid.uuid4().hex, "process_id": os.getpid(),
            "device": torch.cuda.get_device_name(), "grid": grid,
            "deadline": args.deadline, "local_plumbing": args.local,
            "routes_sha256": hashlib.sha256(Path(chk.ROUTES).read_bytes()).hexdigest(),
            "check_layers": CHECK_LAYERS, "replays": REPLAYS, "stress": STRESS,
            "spin_ns": SPIN_NS, "deep_gemm": bool(dg.is_deep_gemm_supported()),
            "knobs": moe_gemm.STREAM_KNOBS, "arms": grade.ARMS, "rounds": grade.ROUNDS}
    (out / "config.json").write_text(json.dumps(meta, indent=2, default=str))

    # 1. Runtime resource gate, before any fixture or timing.
    budget("resource gate")
    gates["resources"] = resource_gate(ext, props, chk.POLICIES)
    (out / "resources.json").write_text(json.dumps(gates["resources"], indent=2))
    if args.build_evidence:
        sass = json.loads((args.build_evidence / "sass_gate.json").read_text())
        gates["sass"] = gate(sass["ok"], sass.get("reason"), evidence=sass)
    else:
        gates["sass"] = gate(False, "no build evidence")
    gates["h200"] = gate("H200" in meta["device"] and not args.local,
                         "not an H200: local plumbing only")
    gates["real_S"] = gate(meta["deep_gemm"], "DeepGEMM prenorm unavailable: S is a stand-in")
    if not args.local and not (gates["resources"]["ok"] and gates["sass"]["ok"]):
        result = grade.summarize([], gates, grid)
        (out / "result.json").write_text(json.dumps(result, indent=2, default=str))
        print("VERDICT P0", result["verdict"], "(resource gate, nothing timed)", flush=True)
        return 3

    # 2. Fixture: 40 layers (the 4070 reuses 4 weight sets).
    routes = json.loads(Path(chk.ROUTES).read_text())["rows"]
    unique = 4 if args.local else grade.LAYERS
    layers = []
    for i in range(grade.LAYERS):
        budget(f"fixture {i}")
        if i < unique:
            layers.append(chk.build_layer(i, routes[i]["ids"], dev,
                                          oracle=i in CHECK_LAYERS))
        else:
            layers.append(layers[i % unique])
    distinct = [len(set(routes[i % unique]["ids"])) for i in range(grade.LAYERS)]
    assert set(distinct) == {22}
    shared = [(dense.build_humming(*dense.make_weight(2 * INTER, HIDDEN, 2 * i, dev)),
               dense.build_humming(*dense.make_weight(HIDDEN, INTER, 2 * i + 1, dev)))
              for i in range(unique)]
    cases = []
    for i in range(unique):
        c = msr.make_case(6, 100 + i, dev)
        n = 6
        c["x"] = c["residual"].view(n, HC * HIDDEN)
        c["splits"] = compute_mhc_pre_num_splits(HC * HIDDEN, n)
        c["mix"] = torch.zeros(c["splits"], n, HC * (HC + 2), device=dev)
        c["sqr"] = torch.zeros(c["splits"], n, device=dev)
        c["post"] = torch.empty(n, HC, device=dev)
        c["comb"] = torch.empty(n, HC * HC, device=dev)
        c["next_pre"] = torch.empty(n, HC, device=dev)
        c["unused"] = torch.empty(n, HIDDEN, device=dev, dtype=torch.bfloat16)
        c["ones"] = torch.ones(HIDDEN, device=dev, dtype=torch.bfloat16)
        cases.append(c)
    ring = moe_gemm.make_stream_scratch(HIDDEN, INTER, chk.EXPERTS, dev)
    ring2 = moe_gemm.make_stream_scratch(HIDDEN, INTER, 2, dev)
    scratch = pipeline.make_scratch(dev)
    banks = pipeline.make_stamps(dev, grade.LAYERS, grid)

    # 3. Eager correctness, ruled gate (stamped = timed instantiations).
    eager, cat = {}, {"a0": [], "a1": [], "oracle": []}
    rows = []
    for i in CHECK_LAYERS:
        budget(f"correctness {i}")
        L = layers[i]
        if "raw" not in L:
            continue  # local: weights shared with a checked layer
        a0, oracle = chk.a0_and_oracle(L, ring, ring2)
        outs = chk.run_policies(L, scratch, REPLAYS, banks[i], STRESS)
        outs += [(("unstamped",) + k, o) for k, o in chk.run_policies(L, scratch, 1)]
        r = chk.grade_layer(a0, oracle, outs)
        r["layer"] = i
        rows.append(r)
        eager[i] = outs[0][1].clone()
        for k, v in (("a0", a0), ("a1", outs[0][1]), ("oracle", oracle)):
            cat[k].append(v)
        journal.row("correctness", r)
    concat = chk.grade_concat(cat["a0"], cat["a1"], cat["oracle"])
    ok = concat["pass"] and all(r["pass"] for r in rows)
    gates["correctness"] = gate(ok, f"ruled gate failed: concat {concat}, layers "
                                f"{[r['layer'] for r in rows if not r['pass']]}",
                                kind="kill", concat=concat, layers=rows)
    for L in layers[:unique]:
        L.pop("raw", None)
        L.pop("sraw", None)

    # 4. big_fuse calibration: one eager S under the profiler.
    def s_branch(i, probe=None):
        c = cases[i % unique]
        if meta["deep_gemm"]:
            dg.tf32_hc_prenorm_gemm(c["x"], c["fn"], c["mix"], c["sqr"], c["splits"])
        else:
            torch.matmul(c["x"].float(), c["fn"].T, out=c["mix"][0])
            torch.sum(c["x"].float().square(), -1, out=c["sqr"][0])
        if probe is not None:
            ext.r1_probe(probe, probe.numel() // 4, SPIN_NS)
            return
        MHC_PRE_NORM_KERNEL(
            c["mix"], c["sqr"], c["scale"], c["base"], c["residual"], c["post"],
            c["comb"], c["unused"], c["ones"], c["post"], c["next_pre"], c["unused"],
            hidden_size=HIDDEN, rms_eps=msr.RMS_EPS, hc_pre_eps=msr.HC_EPS,
            hc_sinkhorn_eps=msr.HC_EPS, hc_post_mult_value=msr.POST_MULT,
            sinkhorn_repeat=msr.SINKHORN, norm_eps=1e-6, hc_mult=HC,
            use_pre_mix_in=False, save_pre_mix=True, rms_numel=HC * HIDDEN,
            split_mode="stats")  # fmt: skip

    budget("big_fuse calibration")
    with set_forward_context(None, VllmConfig(), num_tokens=6):
        for _ in range(3):
            s_branch(0)
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            s_branch(0)
            torch.cuda.synchronize()
    calib = out / "traces" / "calibration.trace.json"
    prof.export_chrome_trace(str(calib))
    fuse = [e for e in json.loads(calib.read_text())["traceEvents"]
            if e.get("cat") == "kernel" and grade.BIG_FUSE in e.get("name", "")]
    if len(fuse) != 1:
        raise RuntimeError(f"calibration: {len(fuse)} big_fuse kernels")
    fuse_grid = raw._dims(fuse[0]["args"].get("grid"), "grid")
    probe_ctas = fuse_grid[0] * fuse_grid[1] * fuse_grid[2]
    meta["big_fuse_calibration"] = {"name": fuse[0]["name"], "args": fuse[0]["args"],
                                    "dur_us": fuse[0]["dur"], "probe_ctas": probe_ctas}
    (out / "config.json").write_text(json.dumps(meta, indent=2, default=str))
    probes = torch.zeros(grade.LAYERS, probe_ctas * 4, dtype=torch.int64, device=dev)

    # 5. One 40-layer graph per arm.
    src_ids = torch.stack([L["ids"].flatten() for L in layers])
    src_w = torch.stack([L["w"].flatten() for L in layers])
    ids = torch.empty(36, dtype=torch.int32, device=dev)
    w = torch.empty(36, dtype=torch.float32, device=dev)
    outs = {a: torch.empty(grade.LAYERS, 6, HIDDEN, dtype=torch.bfloat16, device=dev)
            for a in grade.ARMS}
    routed = torch.empty(grade.LAYERS, 6, HIDDEN, dtype=torch.bfloat16, device=dev)
    acts = torch.empty(grade.LAYERS, 6, INTER, dtype=torch.bfloat16, device=dev)
    ring_fns = [moe_gemm.routed_stream(*L["routed"], ring, num_experts=chk.EXPERTS,
                                       intermediate=INTER, swiglu_limit=chk.LIMIT)
                for L in layers]
    pipe_fns = {a: [pipeline.pipelined(L["routed"], L["stand_in"], scratch,
                                       num_experts=chk.EXPERTS, swiglu_limit=chk.LIMIT,
                                       policy=pol, ahead=ah, stamps=banks[i])
                    for i, L in enumerate(layers)]
                for a, (pol, ah) in PIPE_POLICY.items()}
    s_side, sh_side = torch.cuda.Stream(), torch.cuda.Stream()
    retained = {}
    router_spin = torch.full((1,), ROUTER_START_NS, dtype=torch.int64, device=dev)

    def body(arm):
        main = torch.cuda.current_stream()
        kept = retained.setdefault(arm, [])
        for i, L in enumerate(layers):
            if arm in grade.S_ARMS:
                s_side.wait_stream(main)
                with torch.cuda.stream(s_side):
                    s_branch(i, probes[i] if arm == "A1-probe" else None)
            if arm == "A0":
                sh_side.wait_stream(main)
                with torch.cuda.stream(sh_side):
                    h13, h2 = shared[i % unique]
                    torch.ops._C.silu_and_mul_with_clamp(acts[i], h13(L["x"]),
                                                         chk.LIMIT, 1.0, 0.0)
                    sout = h2(acts[i])
                    kept.append(sout)
            ext.router_spin(ROUTER_CTAS, router_spin)  # router stand-in
            ext.route_copy(src_ids[i], src_w[i], ids, w)
            if arm == "A0":
                ring_fns[i](L["x"], w.view(6, 6), ids.view(6, 6), routed[i])
                main.wait_stream(sh_side)
                torch.add(routed[i], sout, out=outs["A0"][i])
            else:
                pipe_fns[arm][i](L["x"], w.view(6, 6), ids.view(6, 6), outs[arm][i])
            if arm in grade.S_ARMS:
                main.wait_stream(s_side)

    def capture(arm):
        for _ in range(3):
            body(arm)
        torch.cuda.synchronize()
        retained[arm] = []
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            body(arm)
        return g

    graphs = {}
    flush = torch.empty(FLUSH_BYTES // 4, device=dev).normal_()
    sink = torch.empty((), device=dev)
    with set_forward_context(None, VllmConfig(), num_tokens=6):
        for arm in grade.ARMS:
            budget(f"capture {arm}")
            graphs[arm] = capture(arm)
        torch.cuda.synchronize()

        # 6. Graph outputs: A1 family bitwise across arms and vs eager.
        budget("graph equality")
        ref = {}
        for arm in grade.ARMS:
            outs[arm].fill_(float("nan"))
            graphs[arm].replay()
            torch.cuda.synchronize()
            ref[arm] = outs[arm].clone()
        same = all(torch.equal(ref[a], ref["A1"]) for a in grade.PIPE_ARMS)
        finite = all(torch.isfinite(ref[a]).all().item() for a in grade.ARMS)
        vs_eager = all(torch.equal(ref["A1"][i], o) for i, o in eager.items())
        gates["graph_outputs"] = gate(same and finite and vs_eager,
                                      f"A1 family equal {same}, finite {finite}, "
                                      f"graph == eager {vs_eager}", kind="kill")
        warm = min(time.monotonic() + 1.0, args.deadline)
        while time.monotonic() < warm:
            for arm in grade.ARMS:
                graphs[arm].replay()
        torch.cuda.synchronize()

        # Fixture ruling (b): tune the router stand-in (a device scalar, so no
        # recapture) until routes are ready 9.15 µs after the fork (the
        # layer's first kernel start), median over the graded arms' pilot
        # samples taken exactly as timed samples. Pilots are not graded.
        calibration = []
        for k in range(4):
            gaps = {}
            for arm in grade.GRADED:
                budget(f"router pilot {k} {arm}")
                sid = f"pilot-{k}-{arm}"
                torch.sum(flush, 0, out=sink)
                torch.cuda.synchronize()
                trace = raw.export_replay(graphs[arm], out / "traces", sid, meta)
                ev = raw.chrome_rows(json.loads(trace.read_text()), sid, meta)
                gaps[arm] = statistics.median(
                    row["router_gap"] for row in grade.cupti_layers(ev, arm))
            spin = int(router_spin.item())
            gap = statistics.median(gaps.values())
            calibration.append({"spin_ns": spin, "gap_us": gaps, "median_us": gap})
            if abs(gap - ROUTER_TARGET_US) <= 0.25 or k == 3:
                break
            router_spin.fill_(max(0, round(spin + (ROUTER_TARGET_US - gap) * 1000)))
        meta["router_calibration"] = calibration
        (out / "config.json").write_text(json.dumps(meta, indent=2, default=str))

        # 7. Interleaved rounds: flush, one profiled replay, raw stamps.
        samples, events_by_arm, mismatch = [], {}, []
        for r in range(grade.ROUNDS):
            for arm in grade.order(r):
                budget(f"r{r} {arm}")
                sid = f"p0-r{r:02d}-{arm}"
                banks.zero_()
                probes.zero_()
                outs[arm].fill_(float("nan"))
                torch.sum(flush, 0, out=sink)
                torch.cuda.synchronize()
                trace = raw.export_replay(graphs[arm], out / "traces", sid,
                                          {**meta, "arm": arm, "round": r})
                pipe_np, probe_np = banks.cpu().numpy(), probes.cpu().numpy()
                np.savez_compressed(out / "stamps" / f"{sid}.npz", pipe=pipe_np,
                                    probe=probe_np)
                equal = torch.equal(outs[arm], ref[arm])
                if not equal and arm != "A0":
                    mismatch.append(sid)
                events = raw.chrome_rows(json.loads(trace.read_text()), sid,
                                         {**meta, "arm": arm})
                if r == 0:
                    events_by_arm[arm] = events
                for e in events:
                    journal.row("kernel_events", e)
                try:
                    s = grade.sample(arm, r, events, pipe_np, probe_np, 22, grid)
                except (grade.Invalid, raw.InvalidSample) as exc:
                    s = {"round": r, "arm": arm, "error": f"{type(exc).__name__}: {exc}"}
                s["output_equal_first"] = equal
                journal.row("samples", s)
                samples.append(s)
    gates["replay_bitwise"] = gate(not mismatch, f"outputs changed in {mismatch}",
                                   kind="kill")
    gates["cupti_resources"] = cupti_resource_gate(events_by_arm, gates["resources"],
                                                   grid, raw)
    result = grade.summarize(samples, gates, grid)
    result["gates"] = gates
    result["a0_bitwise_rounds_diag"] = sum(
        s["output_equal_first"] for s in samples if s["arm"] == "A0")
    result["metadata"] = meta
    (out / "result.json").write_text(json.dumps(result, indent=2, default=str))
    print("VERDICT P0", result["verdict"], json.dumps(result.get("reasons")),
          f"X(A1) {result['X_median'].get('A1')}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"VERDICT P0 INVALID: {type(exc).__name__}: {exc}", flush=True)
        raise
