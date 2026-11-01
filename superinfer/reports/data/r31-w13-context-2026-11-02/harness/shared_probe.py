# SPDX-License-Identifier: Apache-2.0
"""Frozen run31(a) graph concurrency diagnostic, not serving or speed evidence.

CPU acceptance: shared_probe.py --dry-run. GPU execution is runner-owned, with
--out and an absolute time.monotonic --deadline. No CUDA work occurs on import.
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

import raw_capture as raw

PAIRS = 20
CASES = ((1, 1), (22, 6))
FLUSH_BYTES = 256 << 20
DISCLAIMER = ("Graph concurrency harness, not serving: router GEMM/top-k/"
              "hc_prenorm omitted. No speed/e2e claim; N1-N3 optimization lower "
              "bounds remain zero. Run30 S7 numerical MISS/co-run UNVERIFIED; S1 MISS.")


def write_json(path, value):
    with Path(path).open("w") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()


class Journal:
    """Flush every row so an externally interrupted job remains pullable."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def row(self, name, value):
        with (self.directory / f"{name}.jsonl").open("a") as handle:
            handle.write(json.dumps(value, allow_nan=False) + "\n")
            handle.flush()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest(directory):
    directory = Path(directory)
    rows = [(sha256(path), str(path.relative_to(directory)))
            for path in sorted(directory.rglob("*"))
            if path.is_file() and path.name != "SHA256SUMS"]
    (directory / "SHA256SUMS").write_text("".join(f"{digest}  {name}\n" for digest, name in rows))
    return rows


def graph_body(torch, side, shared, producer, ring, retained):
    """One fork before either producer, no side wait before ring, post-ring join."""
    main = torch.cuda.current_stream()
    if shared is not None:
        side.wait_stream(main)
        with torch.cuda.stream(side):
            retained.append(shared())
    producer()
    ring()
    if shared is not None:
        main.wait_stream(side)


def interval_metrics(humming, routes, ring):
    ready = routes["end_ns"]
    h0, h1 = humming["start_ns"], humming["end_ns"]
    r0, r1 = ring["start_ns"], ring["end_ns"]
    return {
        "shared_live_at_routes_ready": h0 <= ready < h1,
        "routes_ready_ns": ready,
        "shared_start_relative_us": (h0 - ready) / 1000,
        "shared_end_relative_us": (h1 - ready) / 1000,
        "ring_start_relative_us": (r0 - ready) / 1000,
        "ring_end_relative_us": (r1 - ready) / 1000,
        "humming_ring_overlap_us": max(0, min(h1, r1) - max(h0, r0)) / 1000,
        "clock": "CUPTI only; no absolute stamp-clock subtraction",
    }


def match_sample(sample, names, arm):
    """Exact calibration names plus process/replay/stream/ordinal constraints."""
    events = raw._qualified_events(sample)
    rings = [event for event in events if event["name"] == names["ring"]]
    if len(rings) != 1:
        raise raw.InvalidSample("expected exactly one routed W13 in shared probe")
    ring = rings[0]
    producers = [event for event in events if event["name"] in names["producers"]]
    producers.sort(key=lambda event: (event["start_ns"], event["trace_event_index"]))
    if len(producers) != 2 or [event["name"] for event in producers] != names["producers"]:
        raise raw.InvalidSample("missing/ambiguous routes producer events")
    if any(event["pid"] != ring["pid"] or event["stream"] != ring["stream"]
           for event in producers):
        raise raw.InvalidSample("routes/ring CUDA process or stream differs")
    # An unexplained same-stream overlap makes the CUPTI overlap gate unsafe.
    # Warp-bank clocks cannot validate producer/shared ordering across epochs.
    if producers[0]["end_ns"] > producers[1]["start_ns"] or producers[-1]["end_ns"] > ring["start_ns"]:
        raise raw.InvalidSample("routes producer ordering violated; timestamp source unresolved")
    shared = [event for event in events if event["name"] == names["shared"]]
    if len(shared) != (1 if arm == "shared" else 0):
        raise raw.InvalidSample("missing/ambiguous/unexpected shared W13")
    result = {"sample_id": sample["sample_id"], "arm": arm, "reason": None,
              "ring_event": ring, "producer_events": producers,
              "shared_event": shared[0] if shared else None,
              "shared_live_at_routes_ready": None,
              "not_applicable_reason": None if shared else "alone omits shared W13",
              "ring_resources": raw.resource_check(ring, "ring"),
              "shared_resources": None, "metrics": raw.timing_metrics(sample),
              "join": {"kind": "CUDA graph stream dependency after routed chain",
                       "event": None, "reason": "join is not a CUDA kernel; full trace retained"}}
    if shared:
        if shared[0]["pid"] != ring["pid"] or shared[0]["stream"] == ring["stream"]:
            raise raw.InvalidSample("shared must have same CUDA process and different stream")
        result.update(interval_metrics(shared[0], producers[-1], ring))
        result["shared_resources"] = raw.resource_check(shared[0], "shared")
    return result


def percentile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low = math.floor(position)
    high = math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def grade(valid, median):
    if not valid:
        return {"classification": "INVALID", "admission_threshold_met": None,
                "inside_prediction": None, "reason": "INVALID cannot reopen or falsify S7"}
    admission = median >= 7
    inside = 7 <= median <= 11
    return {"classification": "VALID+gate met" if admission else "VALID+prediction miss",
            "admission_threshold_met": admission, "inside_prediction": inside,
            "prediction_grade": "HIT" if inside else "MISS",
            "reason": "above 11 misses upper prediction despite admission" if median > 11 else None}


def summarize(samples, errors, target_h200, alignment_ok, complete,
              timestamp_source_verified=False):
    cases = []
    for distinct, topk in CASES:
        selected = [sample for sample in samples if sample["D"] == distinct]
        groups = {}
        for sample in selected:
            groups.setdefault(sample["pair"], {})[sample["arm"]] = sample
        pairs = []
        for pair in range(PAIRS):
            arms = groups.get(pair, {})
            if set(arms) != {"alone", "shared"}:
                pairs.append({"pair": pair, "delta_us": None, "overlap_valid": None,
                              "reason": "missing paired sample"})
                continue
            a, s = (arms[arm] for arm in ("alone", "shared"))
            available = a.get("metrics") is not None and s.get("metrics") is not None
            delta = ((s["metrics"]["edge"] + s["metrics"]["wave"])
                     - (a["metrics"]["edge"] + a["metrics"]["wave"])) if available else None
            pairs.append({"pair": pair, "delta_us": delta,
                          "overlap_valid": s.get("shared_live_at_routes_ready"),
                          "reason": None if available else "missing or malformed evidence"})
        live = sum(sample.get("shared_live_at_routes_ready") is True for sample in selected
                   if sample["arm"] == "shared")
        reasons = []
        if not timestamp_source_verified:
            reasons.append("part A disabled: routes/shared common-clock gate unverified; see ADDENDUM.md")
        if not complete:
            reasons.append("run incomplete/deadline/error")
        if not target_h200:
            reasons.append("not H200: local plumbing only, no VALID S7")
        if not alignment_ok:
            reasons.append("private runtime alignment evidence missing")
        if len(selected) != 40 or len(groups) != 20 or any(pair["delta_us"] is None for pair in pairs):
            reasons.append("all planned paired samples required")
        if any(sample.get("error") or not sample.get("finite")
               or not sample.get("pair_equal") or not sample.get("resources_match")
               for sample in selected):
            reasons.append("event/resource/correctness checks failed")
        if live < 18:
            reasons.append("fewer than 18 of planned 20 shared samples live at routes-ready")
        values = [pair["delta_us"] for pair in pairs if pair["delta_us"] is not None]
        summary = ({"median": statistics.median(values), "mean": statistics.fmean(values),
                    "p10": percentile(values, .1), "p90": percentile(values, .9)} if values else None)
        valid = not reasons
        cases.append({"D": distinct, "top_k": topk, "primary": distinct == 22,
                      "valid": valid, "invalid_reasons": reasons, "samples": len(selected),
                      "live_count": live, "planned_shared": PAIRS, "gate_fraction": live / PAIRS,
                      "pairs": pairs, "summary_us": summary,
                      "summary_population": "all 20 planned pairs required; partial summary descriptive only",
                      "percentile_formula": "linear interpolation at (n-1)*p",
                      "uncertainty": None, "uncertainty_reason": "no confidence estimate supplied",
                      "grade": grade(valid, summary["median"] if summary else None),
                      "can_reopen_primary": distinct == 22 and valid and summary["median"] >= 7})
    return {"label": "MEASURED", "source": "retained same-replay Chrome traces and full stamp banks",
            "prediction": {"label": "MODEL", "bounds_us": [7, 11],
                           "source": "SHARED-SPEC.md frozen S7, not a confidence interval"},
            "cases": cases, "errors": errors, "disclaimer": DISCLAIMER,
            "wave_note": "wave is not an additive median-phase partition"}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def cpu_tensor_record(torch, tensor, path):
    value = tensor.detach().cpu().contiguous()
    torch.save(value, path)
    return value, {"file": str(path), "file_sha256": sha256(path),
                   "tensor_sha256": hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest(),
                   "finite": bool(torch.isfinite(value).all()), "shape": list(value.shape),
                   "dtype": str(value.dtype)}


def run(outdir, deadline):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    if (outdir / "result.json").exists() or (outdir / "samples.jsonl").exists():
        raise FileExistsError("use a fresh output directory for this revision")
    journal = Journal(outdir)
    meta = {"run_uuid": uuid.uuid4().hex, "process_id": os.getpid(), "deadline": deadline,
            "mode": "CUDA graph concurrency harness", "planned_pairs_per_D": PAIRS,
            "cases": CASES, "tokens": 6, "intermediate": 576, "experts": 64,
            "flush_bytes": FLUSH_BYTES, "routes_seed": {"1": 5, "22": 2022},
            "env": {k: v for k, v in os.environ.items()
                    if k.startswith(("SI_", "CUDA_", "TORCH_", "CUBLAS_", "HUMMING_"))
                    or k in ("PYTHONPATH", "PATH", "LD_LIBRARY_PATH", "TMPDIR", "MAX_JOBS")},
            "env_scope": "exact runtime/compile variables; unrelated credentials not exported",
            "device": None, "device_reason": "not initialized",
            "alignment": os.environ.get("SI_ALIGNMENT_RESULT"),
            "alignment_file": os.environ.get("SI_ALIGNMENT_FILE"),
            "alignment_reason": "runner-owned prebuild verification; absent => INVALID",
            "driver": None, "driver_reason": "not exposed by portable torch API",
            "clocks": None, "clocks_reason": "not queried; no management subprocesses",
            "source_sha256": {str(path): sha256(path) for path in
                              (Path(__file__), Path(raw.__file__), Path(__file__).with_name("SHARED-SPEC.md"))}}
    samples, errors = [], []
    complete = target_h200 = False
    alignment_ok = False
    write_json(outdir / "config.json", meta)
    try:
        raw.check_deadline(meta)
        import torch
        here = Path(os.environ["SI_MOE_GEMM_DIR"]).resolve()
        if os.environ.get("SI_MOE_DIAG") != "SI_STAMPS":
            raise ValueError("require exactly SI_MOE_DIAG=SI_STAMPS")
        sys.path.insert(0, str(here))
        import moe_gemm
        bench = load_module("moe_gemm_bench", here / "../../bench/moe_gemm_bench.py")
        dense = load_module("dense_gemm_bench", here / "../../bench/dense_gemm_bench.py")
        raw.check_deadline(meta)
        device = torch.device("cuda")
        props = torch.cuda.get_device_properties(device)
        target_h200 = "H200" in props.name and props.major == 9
        meta.update(device=props.name, device_reason=None, device_uuid=str(getattr(props, "uuid", "")) or None,
                    device_uuid_reason=None if getattr(props, "uuid", None) else "Torch does not expose UUID",
                    torch=str(torch.__version__), cuda_runtime=torch.version.cuda,
                    knobs=moe_gemm.STREAM_KNOBS, pdl=moe_gemm.PDL)
        if meta["alignment_file"]:
            evidence = Path(meta["alignment_file"])
            meta["alignment_sha256"] = sha256(evidence)
            alignment_ok = (evidence.is_file()
                            and meta["alignment"] == "ALIGN-NODE PASS"
                            and "ALIGN-NODE PASS" in evidence.read_text())
        meta["alignment_ok"] = alignment_ok
        for source in (here / "moe_gemm.py", here / "stream.cu",
                       here / "../../bench/moe_gemm_bench.py", here / "../../bench/dense_gemm_bench.py"):
            meta["source_sha256"][str(source.resolve())] = sha256(source)
        meta["compile_flags"] = ["-O3", "-gencode=arch=compute_90a,code=sm_90a",
                                 "-gencode=arch=compute_89,code=sm_89",
                                 *[f"-D{k}={v}" for k, v in moe_gemm.STREAM_KNOBS.items()], "-DSI_STAMPS"]
        meta["compile_flags_source"] = str(here / "moe_gemm.py")
        write_json(outdir / "config.json", meta)
        torch.manual_seed(0)
        weights = bench.make_random_weights(64, bench.HIDDEN, 576, 0, device)
        _, layer = bench.build_humming(weights, 64, bench.HIDDEN, 576, device)
        del weights
        raw.check_deadline(meta)
        fn = moe_gemm.routed_stream(layer.w13_weight, layer.w13_weight_scale,
                                   layer.w2_weight, layer.w2_weight_scale,
                                   moe_gemm.make_stream_scratch(bench.HIDDEN, 576, 64, device),
                                   num_experts=64, intermediate=576, swiglu_limit=10.0)
        ext = moe_gemm.load_stream_extension()
        grid13, grid2 = moe_gemm.stream_grids(device)
        meta.update(grid13=grid13, grid2=grid2)
        shared = dense.build_humming(*dense.make_weight(1152, bench.HIDDEN, 0, device))
        x = torch.randn(6, bench.HIDDEN, device=device).bfloat16()
        output = torch.empty_like(x)
        flush = torch.empty(FLUSH_BYTES // 4, dtype=torch.float32, device=device).normal_()
        sink = torch.empty((), dtype=torch.float32, device=device)
        side = torch.cuda.Stream()
        retained = []

        def cold():
            raw.check_deadline(meta)
            torch.sum(flush, 0, out=sink)
            torch.cuda.synchronize()
            raw.check_deadline(meta)

        def calibration(graph, sample_id):
            cold()
            trace = raw.export_replay(graph, outdir / "traces", sample_id, meta)
            events = raw.chrome_rows(json.loads(trace.read_text()), sample_id, meta)
            for event in events:
                journal.row("kernel_events", {**event, "phase": "calibration", "trace": str(trace)})
            return events, str(trace)

        for distinct, topk in CASES:
            raw.check_deadline(meta)
            if topk == 1:
                generator = torch.Generator().manual_seed(5)
                route_ids = torch.randperm(64, generator=generator)[:1].to(torch.int32).repeat(6, 1).to(device)
                route_weights = torch.ones((6, 1), device=device)
            else:
                route_ids, route_weights = bench.make_routing(6, distinct, 64, 2022, device)
            ids, route_out = torch.empty_like(route_ids), torch.empty_like(route_weights)
            torch.save({"x": x.cpu(), "ids": route_ids.cpu(), "weights": route_weights.cpu()},
                       outdir / f"D{distinct}.inputs.pt")

            def producer():
                torch.add(route_ids, 0, out=ids)
                torch.add(route_weights, 0, out=route_out)

            def ring():
                fn(x, route_out, ids, output)

            def shared_call():
                return shared(x)

            warm_end = min(time.monotonic() + 1, deadline)
            while time.monotonic() < warm_end:
                raw.check_deadline(meta)
                graph_body(torch, side, shared_call, producer, ring, retained)
                torch.cuda.synchronize()
                retained.clear()
            raw.check_deadline(meta)
            # Warm Humming workspace/autotuning and all graph paths before any profile.
            graphs, graph_retained = {}, {}
            for arm in ("alone", "shared"):
                raw.check_deadline(meta)
                graph = torch.cuda.CUDAGraph()
                keep = []
                with torch.cuda.graph(graph):
                    graph_body(torch, side, shared_call if arm == "shared" else None,
                               producer, ring, keep)
                graphs[arm], graph_retained[arm] = graph, keep
                graph.replay()
                torch.cuda.synchronize()

            # Standalone producer and shared graphs establish exact full kernel names.
            producer_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(producer_graph):
                producer()
            shared_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(shared_graph):
                retained.append(shared_call())
            producer_rows, producer_trace = calibration(producer_graph, f"D{distinct}.cal-producer")
            shared_rows, shared_trace = calibration(shared_graph, f"D{distinct}.cal-shared")
            if len(producer_rows) != 2 or len(shared_rows) != 1:
                raise raw.InvalidSample("calibration requires exactly two producer kernels and one shared kernel")
            producer_rows.sort(key=lambda event: event["start_ns"])
            cold()
            pre = raw.capture(graphs["alone"], ext, outdir / "traces", f"D{distinct}.cal-ring", meta, grid13, grid2)
            ring_event = raw.select_w13(pre)
            names = {"ring": ring_event["name"], "shared": shared_rows[0]["name"],
                     "producers": [event["name"] for event in producer_rows]}
            meta["w13_name"] = names["ring"]
            write_json(outdir / f"D{distinct}.calibration.json", {
                "names": names, "producer_trace": producer_trace, "shared_trace": shared_trace,
                "ring_trace": pre["trace"], "shared_resources": raw.launch_resources(shared_rows[0])})
            # Reject non-deterministic outputs before interpreting timing.
            outputs = []
            for arm in ("alone", "shared"):
                cold()
                graphs[arm].replay()
                torch.cuda.synchronize()
                value, record = cpu_tensor_record(torch, output, outdir / f"D{distinct}.{arm}.preflight.pt")
                outputs.append(value)
                journal.row("correctness", {"phase": "unprofiled preflight", "D": distinct, "arm": arm, **record})
                if not record["finite"]:
                    raise raw.InvalidSample("nonfinite preflight output; STOP")
            if not torch.equal(outputs[0].view(torch.uint8), outputs[1].view(torch.uint8)):
                raise raw.InvalidSample("preflight bitwise mismatch; STOP, spec amendment required")
            for pair in range(PAIRS):
                order = ("alone", "shared") if pair % 2 == 0 else ("shared", "alone")
                paired, values = [], []
                for arm in order:
                    raw.check_deadline(meta)
                    sample_id = f"D{distinct}.pair{pair:02d}.{arm}"
                    identity = {"D": distinct, "top_k": topk, "pair": pair, "arm": arm,
                                "sample_id": sample_id, "run_uuid": meta["run_uuid"], "order": order}
                    sample_meta = {**meta, **identity, "phase": "paired profiled"}
                    cold()
                    sample = raw.capture(graphs[arm], ext, outdir / "traces", sample_id, sample_meta, grid13, grid2)
                    for event in sample["events"]:
                        journal.row("kernel_events", {**event, **identity, "trace": sample["trace"]})
                    journal.row("warp_stamps", {**identity, "stamps": sample["stamps"],
                                               "grid13": grid13, "grid2": grid2, "trace": sample["trace"],
                                               "columns": ["start_ns", "stream_ns", "end_ns", "smid", "items"]})
                    value, output_record = cpu_tensor_record(torch, output, outdir / f"{sample_id}.output.pt")
                    values.append(value)
                    record = {**identity, "trace": sample["trace"], "output": output_record,
                              "finite": output_record["finite"], "pair_equal": None,
                              "pair_equal_reason": "pending paired arm", "resources_match": False}
                    try:
                        mapping = match_sample(sample, names, arm)
                        record.update(mapping)
                        record["resources_match"] = (mapping["ring_resources"]["intended_match"]
                            and (arm == "alone" or mapping["shared_resources"]["intended_match"]))
                    except raw.InvalidSample as exc:
                        record.update(error=str(exc), metrics=None,
                                      shared_live_at_routes_ready=None, reason=str(exc))
                    journal.row("overlap", record)
                    journal.row("samples", record)
                    samples.append(record)
                    paired.append(record)
                    if not record["finite"]:
                        raise raw.InvalidSample("nonfinite sample output; STOP")
                equal = torch.equal(values[0].view(torch.uint8), values[1].view(torch.uint8))
                for record in paired:
                    record.update(pair_equal=equal, pair_equal_reason=None)
                journal.row("correctness", {"D": distinct, "pair": pair, "pair_equal": equal,
                                            "sample_ids": [record["sample_id"] for record in paired],
                                            "comparison": "torch.equal on CPU uint8 views; all finite"})
                if not equal:
                    raise raw.InvalidSample("paired bitwise mismatch; STOP, spec amendment required")
                raw.check_deadline(meta)
            # Keep both captured shared output allocations alive through all replays.
            del graphs, graph_retained, shared_graph, producer_graph
            retained.clear()
        complete = True
        raw.check_deadline(meta)
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
        journal.row("errors", {"error": errors[-1], "monotonic": time.monotonic()})
    finally:
        if time.monotonic() >= deadline:
            complete = False
            errors.append("deadline exhausted; partial evidence retained")
        result = summarize(samples, errors, target_h200, alignment_ok, complete)
        result["metadata"] = meta
        result["correctness"] = [{"sample_id": sample["sample_id"], "finite": sample.get("finite"),
                                  "pair_equal": sample.get("pair_equal"), "output": sample.get("output")}
                                 for sample in samples]
        write_json(outdir / "config.json", meta)
        write_json(outdir / "result.json", result)
        verdict = "VALID" if complete and all(case["valid"] for case in result["cases"]) else "INVALID"
        primary = next(case for case in result["cases"] if case["D"] == 22)
        reason = ("; ".join(primary["invalid_reasons"]) if not primary["valid"]
                  else f"{primary['grade']['classification']}; "
                  f"prediction={primary['grade']['prediction_grade']}")
        text = (f"VERDICT R31-SHARED {verdict}; D22={reason}; "
                f"MEASURED source={outdir / 'result.json'}; " + DISCLAIMER)
        (outdir / "VERDICT").write_text(text + "\n")
        print(text, flush=True)
        # All producers are synchronous and closed here; no subprocesses to kill.
        manifest(outdir)
    return 0 if verdict == "VALID" else 1


def dry_run():
    """Seven frozen CPU acceptance cases; no Torch import or device calls."""
    from copy import deepcopy
    import tempfile
    from types import SimpleNamespace

    raw.dry_run()
    # 1: Exercise the exact graph body with stream/tensor doubles.
    log = []
    class Stream:
        def __init__(self, name):
            self.name = name
        def wait_stream(self, other):
            log.append(f"{self.name}.wait({other.name})")
    class Scope:
        def __enter__(self):
            log.append("side.enter")
        def __exit__(self, *args):
            log.append("side.exit")
    main, side = Stream("main"), Stream("side")
    fake = SimpleNamespace(cuda=SimpleNamespace(current_stream=lambda: main, stream=lambda stream: Scope()))
    ids, weights, x = object(), object(), object()
    seen = []
    def producer():
        log.extend(["produce_ids", "produce_weights"])
        seen.append((ids, weights, x))
    def ring():
        log.append("ring")
    def shared():
        log.append("shared")
        return object()
    keep = []
    graph_body(fake, side, shared, producer, ring, keep)
    assert log == ["side.wait(main)", "side.enter", "shared", "side.exit",
                   "produce_ids", "produce_weights", "ring", "main.wait(side)"]
    assert len(keep) == 1
    log.clear()
    graph_body(fake, side, None, producer, ring, keep)
    assert log == ["produce_ids", "produce_weights", "ring"] and seen[0] == seen[1]
    print("CPU rubric 1 PASS: fork/producers/ring/join, paired fixture identity")

    meta = {"run_uuid": "cpu", "process_id": 44, "w13_name": "ring"}
    names = {"ring": "ring", "shared": "shared", "producers": ["ids", "weights"]}
    def event(name, start, end, index, stream=1):
        return {"sample_id": "s", "run_uuid": "cpu", "process_id": 44,
                "pid": 0, "stream": stream, "trace_event_index": index,
                "name": name, "start_ns": start, "end_ns": end,
                "args": {"grid": [132, 1, 1], "block": [640 if name == "shared" else 256, 1, 1],
                         "registers per thread": 96 if name == "shared" else 92,
                         "shared memory": 152576 if name == "shared" else 102960}}
    sample = {"sample_id": "s", "metadata": meta,
              "events": [event("ids", 0, 1000, 0), event("weights", 1000, 2000, 1),
                         event("ring", 12000, 22000, 2), event("shared", 0, 10000, 3, 2)],
              "metrics": {"span": 3, "wave": 1, "prologue": 1, "streaming": 1, "tail": 0}}
    assert match_sample(sample, names, "shared")["shared_live_at_routes_ready"]
    def rejected(fn):
        try:
            fn()
        except raw.InvalidSample:
            return
        raise AssertionError("invalid input accepted")
    early = deepcopy(sample)
    early["events"][2]["start_ns"] = 1500
    rejected(lambda: match_sample(early, names, "shared"))
    for name in ("shared", "weights"):
        changed = deepcopy(sample)
        changed["events"] = [e for e in changed["events"] if e["name"] != name]
        rejected(lambda: match_sample(changed, names, "shared"))
        changed = deepcopy(sample)
        duplicate = deepcopy(next(e for e in changed["events"] if e["name"] == name))
        duplicate["trace_event_index"] = 99
        changed["events"].append(duplicate)
        rejected(lambda: match_sample(changed, names, "shared"))
    changed = deepcopy(sample)
    changed["events"][0]["process_id"] = 45
    rejected(lambda: match_sample(changed, names, "shared"))
    print("CPU rubric 2 PASS: exact names, ambiguous/missing/process/replay rejection")

    def records(live=18):
        return [{"D": d, "pair": pair, "arm": arm, "finite": True,
                 "pair_equal": True, "resources_match": True,
                 "shared_live_at_routes_ready": pair < live if arm == "shared" else None,
                 "metrics": {"edge": 8 if arm == "shared" else 0, "wave": 1}}
                for d, _ in CASES for pair in range(PAIRS) for arm in ("alone", "shared")]
    assert all(c["valid"] for c in summarize(records(18), [], True, True, True,
                                            timestamp_source_verified=True)["cases"])
    assert not any(c["valid"] for c in summarize(records(20), [], True, True, True)["cases"])
    assert not any(c["valid"] for c in summarize(records(17), [], True, True, True, timestamp_source_verified=True)["cases"])
    missing = summarize(records()[:-2], [], True, True, True, timestamp_source_verified=True)["cases"][-1]
    assert not missing["valid"] and missing["planned_shared"] == 20 and missing["gate_fraction"] == .9
    h = {"start_ns": 0, "end_ns": 2000}
    route = {"end_ns": 2000}
    r = {"start_ns": 4000, "end_ns": 5000}
    assert not interval_metrics(h, route, r)["shared_live_at_routes_ready"]
    print("CPU rubric 3 PASS: 18/20,17/20,missing denominator,H_end equality")

    for h0, h1, r0, r1, expected in ((0, 10, 5, 15, .005), (0, 5, 5, 10, 0), (0, 5, 8, 10, 0)):
        metrics = interval_metrics({"start_ns": h0, "end_ns": h1}, {"end_ns": 1},
                                   {"start_ns": r0, "end_ns": r1})
        assert metrics["humming_ring_overlap_us"] == expected
    mapping = match_sample(sample, names, "shared")
    assert mapping["shared_live_at_routes_ready"] and mapping["humming_ring_overlap_us"] == 0
    print("CPU rubric 4 PASS: positive/zero/disjoint overlaps, delayed ring valid")

    changed = deepcopy(sample)
    changed["events"][0]["sample_id"] = "other"
    rejected(lambda: match_sample(changed, names, "shared"))
    changed = deepcopy(sample)
    del changed["events"][-1]["args"]["shared memory"]
    rejected(lambda: match_sample(changed, names, "shared"))
    invalid = records()
    invalid[1]["resources_match"] = False
    assert not summarize(invalid, [], True, True, True)["cases"][0]["valid"]
    print("CPU rubric 5 PASS: same-replay stamps, resources fail closed, malformed stamps (raw tests)")

    with tempfile.TemporaryDirectory(prefix="run31-cpu-", dir="/data/tmp") as directory:
        journal = Journal(directory)
        journal.row("partial", {"sample_id": "before-timeout"})
        try:
            raw.check_deadline({"deadline": time.monotonic() - 1})
        except TimeoutError:
            pass
        else:
            raise AssertionError("expired deadline accepted")
        assert json.loads((Path(directory) / "partial.jsonl").read_text())["sample_id"] == "before-timeout"
        hashes = manifest(directory)
        assert hashes and all(sha256(Path(directory) / name) == digest for digest, name in hashes)
    assert not any(c["valid"] for c in summarize(records(), ["deadline"], True, True, False)["cases"])
    assert "torch" not in sys.modules
    print("CPU rubric 6 PASS: deadline, flushed partial row, checksums, no import-time Torch")

    assert grade(True, 7)["inside_prediction"] and grade(True, 11)["inside_prediction"]
    assert grade(True, 12)["admission_threshold_met"] and not grade(True, 12)["inside_prediction"]
    assert not grade(True, 0)["admission_threshold_met"]
    assert not grade(True, -1)["inside_prediction"]
    assert grade(False, 8)["admission_threshold_met"] is None
    assert not any(c["valid"] for c in summarize(records(), [], False, True, True)["cases"])
    print("CPU rubric 7 PASS: [7,11] distinct from >=7, INVALID cannot upgrade, local not H200")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--deadline", type=float, help="absolute time.monotonic deadline")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        return dry_run()
    if args.out is None or args.deadline is None or not math.isfinite(args.deadline):
        parser.error("--out and finite absolute --deadline are required")
    return run(args.out, args.deadline)


if __name__ == "__main__":
    raise SystemExit(main())
