# SPDX-License-Identifier: Apache-2.0
"""One-replay Chrome/CUPTI and final-bank warp evidence; CPU-safe to import.

All timings returned by timing_metrics are microseconds. Absolute CUPTI and
stamp clocks are deliberately never mixed. For multi-layer graphs only the last
W13 owns the retained stamp bank; earlier W13 events remain available as events.
"""

import json
import math
import os
from pathlib import Path
import re
import statistics
import time
import uuid


class InvalidSample(ValueError):
    pass


def check_deadline(metadata):
    deadline = metadata.get("deadline")
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("absolute monotonic deadline exhausted")


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidSample(f"{name}: not a number")
    if not math.isfinite(value) or value < 0:
        raise InvalidSample(f"{name}: nonfinite or negative")
    return value


def chrome_rows(document, sample_id, metadata):
    """Map every kernel row, keeping args verbatim; the full trace is retained."""
    rows = []
    for index, event in enumerate(document.get("traceEvents", [])):
        if event.get("cat") != "kernel":
            continue
        if event.get("ph") != "X":
            raise InvalidSample("kernel row is not a complete-duration event")
        start = _number(event.get("ts"), "Chrome ts") * 1000
        duration = _number(event.get("dur"), "Chrome dur") * 1000
        args = event.get("args", {})
        if not isinstance(args, dict) or not event.get("name"):
            raise InvalidSample("kernel name/args missing")
        rows.append({
            "sample_id": sample_id, "run_uuid": metadata.get("run_uuid"),
            "process_id": metadata.get("process_id", os.getpid()),
            "trace_event_index": index, "name": event["name"],
            "start_ns": start, "end_ns": start + duration,
            "duration_us": duration / 1000, "stream": args.get("stream"),
            "pid": event.get("pid"), "tid": event.get("tid"),
            "device": args.get("device"), "correlation": args.get("correlation"),
            "graph_id": args.get("graph id"),
            "graph_node_id": args.get("graph node id"),
            "graph_identity_reason": "null when Chrome does not expose graph identity",
            "replay_id": sample_id, "args": args,
        })
    return rows


def _dims(value, field):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError as exc:
            raise InvalidSample(f"invalid {field}: {value}") from exc
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise InvalidSample(f"missing/invalid {field}")
    if any(type(v) is not int or v <= 0 for v in value):
        raise InvalidSample(f"invalid {field} dimensions")
    return list(value)


def launch_resources(event):
    """Use observed launch args only; never substitute intended resources."""
    args = event["args"]
    grid, block = _dims(args.get("grid"), "grid"), _dims(args.get("block"), "block")
    regs = args.get("registers per thread")
    smem = args.get("shared memory")
    static, dynamic = args.get("static shared memory"), args.get("dynamic shared memory")
    if smem is None and static is not None and dynamic is not None:
        smem = _number(static, "static shared memory") + _number(dynamic, "dynamic shared memory")
    if type(regs) is not int or regs <= 0:
        raise InvalidSample("unknown registers per thread")
    _number(smem, "total shared memory")
    if static is not None and dynamic is not None and static + dynamic != smem:
        raise InvalidSample("shared-memory total contradicts static+dynamic")
    return {
        "grid": grid, "block": block, "registers_per_thread": regs,
        "shared_memory_total": smem, "shared_memory_static": static,
        "shared_memory_dynamic": dynamic,
        "split_reason": None if static is not None and dynamic is not None else
        "Chrome exports total only; static/dynamic split not exposed",
        "source": "retained Chrome kernel args",
        "register_allocation": "observed per-thread count; stamped SM90 W13 uses 92, "
        "rounded to 96 per thread / 24576 per 256-thread CTA for occupancy",
    }


def resource_check(event, role):
    resources = launch_resources(event)
    if role == "shared":
        matches = (resources["grid"] == [132, 1, 1]
                   and resources["block"] == [640, 1, 1]
                   and resources["registers_per_thread"] == 96
                   and resources["shared_memory_total"] == 152576)
    elif role == "ring":
        matches = (resources["block"] == [256, 1, 1]
                   and resources["registers_per_thread"] == 92
                   and resources["shared_memory_total"] == 102960)
    else:
        raise ValueError(f"unknown resource role {role}")
    return {"observed": resources, "intended_match": matches, "role": role}


def stamp_metrics(stamps, grid13, grid2):
    if len(stamps) != 2 or len(stamps[0]) != len(stamps[1]):
        raise InvalidSample("expected two full equally sized stamp banks")
    for bank, grid in zip(stamps, (grid13, grid2)):
        if type(grid) is not int or grid <= 0 or len(bank) < grid * 8:
            raise InvalidSample("stamp count smaller than expected active warps")
        if any(len(row) != 5 for row in bank):
            raise InvalidSample("stamp row must retain all five columns")
        for row in bank[:grid * 8]:
            for value in row:
                _number(value, "stamp")
            start, stream, end, smid, items = row
            if start <= 0 or not start <= stream <= end:
                raise InvalidSample("malformed or unwritten active warp timestamps")
            if any(type(value) is not int for value in row):
                raise InvalidSample("stamp fields must retain integer precision")
    rows = stamps[0][:grid13 * 8]
    starts, streams, ends = ([row[i] for row in rows] for i in range(3))
    # The previous harness uses the upper order statistic for p50. Preserve it.
    p50 = lambda values: sorted(values)[len(values) // 2]
    return {
        "span": (max(ends) - min(starts)) / 1000,
        "wave": (max(starts) - min(starts)) / 1000,
        "prologue": (p50(streams) - p50(starts)) / 1000,
        "streaming": (p50(ends) - p50(streams)) / 1000,
        "tail": (max(ends) - p50(ends)) / 1000,
    }


def _qualified_events(sample):
    events = sample["events"]
    seen = set()
    for event in events:
        if (event["sample_id"] != sample["sample_id"]
                or event["run_uuid"] != sample["metadata"].get("run_uuid")
                or event["process_id"] != sample["metadata"]["process_id"]):
            raise InvalidSample("cross-replay/process event reuse")
        key = (event["pid"], event["trace_event_index"])
        if key in seen:
            raise InvalidSample("duplicate trace kernel identity")
        seen.add(key)
        if event["pid"] is None or event["stream"] is None:
            raise InvalidSample("missing CUDA process/stream")
    return events


def w13_events(sample):
    exact = sample["metadata"].get("w13_name")
    events = _qualified_events(sample)
    matches = [event for event in events if event["name"] == exact] if exact else [
        event for event in events
        if re.search(r"(?:^|::)w13_ring<", event["name"])
    ]
    names = {event["name"] for event in matches}
    if len(names) != 1:
        raise InvalidSample("missing or ambiguous W13 kernel specialization")
    return sorted(matches, key=lambda e: (e["start_ns"], e["trace_event_index"]))


def select_w13(sample, index=-1):
    matches = w13_events(sample)
    if not -len(matches) <= index < len(matches):
        raise InvalidSample("W13 index out of range")
    return matches[index]


def timing_metrics(sample, index=-1):
    events = w13_events(sample)
    selected = select_w13(sample, index)
    if selected is not events[-1]:
        raise InvalidSample("only final W13 has same-replay retained bank stamps")
    duration = (selected["end_ns"] - selected["start_ns"]) / 1000
    return {**sample["metrics"], "duration": duration,
            "edge": duration - sample["metrics"]["span"]}


metric = timing_metrics


def export_replay(graph, outdir, sample_id, metadata):
    """Retain one replay's lossless trace, including all nonkernel events."""
    import torch

    check_deadline(metadata)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", sample_id):
        raise ValueError("sample_id must be filename safe")
    trace = outdir / f"{sample_id}.trace.json"
    if trace.exists():
        raise FileExistsError(trace)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as prof:
        with torch.profiler.record_function(f"run31/{sample_id}"):
            graph.replay()
            torch.cuda.synchronize()
    prof.export_chrome_trace(str(trace))
    return trace


def capture(graph, ext, outdir: Path, sample_id: str, metadata: dict,
            grid13: int, grid2: int) -> dict:
    """Capture once, sync/read stamps before any later replay, preserve raw first.

    Caller performs cold flush outside this function. A multi-layer graph's stamp
    bank is the final layer only, not a population of all W13 kernel instances.
    """
    metadata = dict(metadata)
    metadata.setdefault("run_uuid", uuid.uuid4().hex)
    metadata.setdefault("process_id", os.getpid())
    trace = export_replay(graph, outdir, sample_id, metadata)
    # No GPU work intervenes between replay and take_stamps (synchronous D2H).
    flat = list(ext.take_stamps())
    if len(flat) % 10:
        raise InvalidSample("stamp buffer size is not two banks of five columns")
    n = len(flat) // 10
    stamps = [[[int(v) for v in flat[bank * n * 5 + row * 5:
                                    bank * n * 5 + (row + 1) * 5]]
               for row in range(n)] for bank in range(2)]
    raw_path = Path(outdir) / f"{sample_id}.stamps.json"
    raw_path.write_text(json.dumps({"sample_id": sample_id, "metadata": metadata,
                                    "stamps": stamps, "grid13": grid13,
                                    "grid2": grid2}) + "\n")
    document = json.loads(trace.read_text())
    sample = {"sample_id": sample_id, "metadata": metadata,
              "events": chrome_rows(document, sample_id, metadata),
              "stamps": stamps, "metrics": stamp_metrics(stamps, grid13, grid2),
              "trace": str(trace), "stamps_path": str(raw_path),
              "grid13": grid13, "grid2": grid2,
              "stamp_scope": "final W13/W2 only; all unused bank slots retained",
              "p50_definition": "sorted(values)[len(values)//2], upper order statistic"}
    check_deadline(metadata)
    return sample


def dry_run():
    """Synthetic parser/resource/stamp tests, without importing Torch."""
    from copy import deepcopy

    meta = {"run_uuid": "cpu", "process_id": 42}
    row = {"cat": "kernel", "ph": "X", "name": "void ns::w13_ring<int, 8>()",
           "ts": 1, "dur": 20, "pid": 0, "args": {
               "stream": 7, "correlation": 19, "grid": [132, 1, 1],
               "block": [256, 1, 1], "registers per thread": 92,
               "shared memory": 102960}}
    events = chrome_rows({"traceEvents": [row, {"cat": "cpu_op"}]}, "s", meta)
    stamps = [[[1000 + i, 2000 + i, 3000 + i, 2, 4] for i in range(8)]
              + [[0, 0, 0, 0, 0]] for _ in range(2)]
    sample = {"sample_id": "s", "metadata": meta, "events": events,
              "stamps": stamps, "metrics": stamp_metrics(stamps, 1, 1)}
    assert timing_metrics(sample)["duration"] == 20
    assert resource_check(events[0], "ring")["intended_match"]
    assert json.loads(json.dumps(stamps)) == stamps

    def rejected(fn):
        try:
            fn()
        except InvalidSample:
            return
        raise AssertionError("malformed evidence was accepted")

    for bad in (float("nan"), -1, None, "1"):
        changed = deepcopy(row)
        changed["ts"] = bad
        rejected(lambda: chrome_rows({"traceEvents": [changed]}, "s", meta))
    changed = deepcopy(sample)
    changed["events"][0]["sample_id"] = "other"
    rejected(lambda: select_w13(changed))
    changed = deepcopy(sample)
    changed["events"] *= 2
    rejected(lambda: select_w13(changed))
    changed = deepcopy(stamps)
    changed[0][2][1] = 999
    rejected(lambda: stamp_metrics(changed, 1, 1))
    rejected(lambda: stamp_metrics([stamps[0][:7], stamps[1][:7]], 1, 1))
    changed = deepcopy(events[0])
    del changed["args"]["registers per thread"]
    rejected(lambda: resource_check(changed, "ring"))
    print("raw_capture dry_run PASS: Chrome rows, resources, same replay, full banks, malformed timestamps")
    return True


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", required=True)
    parser.parse_args()
    dry_run()
