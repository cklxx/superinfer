# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-step host path of a vLLM server step from an nsys sqlite export.

    python -I superinfer/bench/host_path/parse.py TRACE.sqlite OUT_DIR

The trace is taken with ``VLLM_NVTX_SCOPES_FOR_PROFILING=1`` (the ranges named
below) and ``-t cuda,nvtx,osrt``, all processes of the server in one session
(docs: up64893-review/fine-si-spec.md).

- **Steps** are keyed by the per-rank counter in ``worker <r>: execute_model
  <n>``: every rank gets the same broadcast, so equal ``n`` is the same step. The
  ``sample_tokens`` call that follows it on the thread joins the step.
- **Host phases** are the leaf ranges inside those two on the worker's main
  thread, plus ``worker <r>: wait rpc`` before the step and ``worker <r>: output
  sync`` / ``send`` on its output thread after it.
- **GPU work** of a step is every kernel, graph replay, memcpy and memset whose
  launch call (by correlation id) runs inside the step's two ranges. Span is
  first start to last end; busy is the union of the intervals.
- **Gap** is the GPU idle from the previous step's last GPU end to this step's
  first GPU start, on that rank. It is split by the leaf range open on the
  worker's main thread at each instant ("untracked" when none).
- **Engine core**: the ``engine_core: submit`` range that ended last before the
  worker step began gives the engine step and its phases.

Writes OUT_DIR/steps.csv (one row per rank and step) and OUT_DIR/summary.md.
Times are µs. The trace is untrusted input: it is only read through sqlite.
"""

import argparse
import bisect
import csv
import sqlite3
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

NVTX_RANGE_TYPES = (59, 60)  # push/pop and start/end ranges
OUTER_METHODS = ("execute_model", "sample_tokens")
WORKER_THREAD_PHASES = ("wait rpc",)
WORKER_OUTPUT_PHASES = ("output sync", "send")
GPU_TABLES = (
    "CUPTI_ACTIVITY_KIND_KERNEL",
    "CUPTI_ACTIVITY_KIND_GRAPH_TRACE",
    "CUPTI_ACTIVITY_KIND_MEMCPY",
    "CUPTI_ACTIVITY_KIND_MEMSET",
)


def outer(name: str) -> tuple[int, int] | None:
    """(rank, n) of 'worker <rank>: execute_model|sample_tokens <n>'."""
    head, _, rest = name.partition(": ")
    who, _, rank = head.partition(" ")
    method, _, n = rest.partition(" ")
    if who == "worker" and method in OUTER_METHODS and rank.isdigit() and n.isdigit():
        return int(rank), int(n)
    return None


def engine_step(name: str) -> int | None:
    """N of 'engine_core: step <n>'."""
    prefix = "engine_core: step "
    n = name[len(prefix) :] if name.startswith(prefix) else ""
    return int(n) if n.isdigit() else None


def pid_of(global_tid: int) -> int:
    return (global_tid >> 24) & 0xFFFFFF


@dataclass(order=True)
class Range:
    start: int
    end: int
    name: str = field(compare=False)
    tid: int = field(compare=False)


@dataclass
class Step:
    rank: int
    n: int
    pid: int
    tid: int
    windows: list[tuple[int, int]] = field(default_factory=list)
    phases: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    gpu: list[tuple[int, int]] = field(default_factory=list)


def _tables(con: sqlite3.Connection) -> set[str]:
    return {r[0] for r in con.execute("select name from sqlite_master")}


def load_ranges(con: sqlite3.Connection) -> list[Range]:
    rows = con.execute(
        "select n.start, n.end, coalesce(n.text, s.value), n.globalTid "
        "from NVTX_EVENTS n left join StringIds s on s.id = n.textId "
        f"where n.end is not null and n.eventType in {NVTX_RANGE_TYPES}"
    )
    return sorted(Range(s, e, t, g) for s, e, t, g in rows if t)


def load_gpu(con: sqlite3.Connection) -> dict[int, list[tuple[int, int]]]:
    """GPU intervals by the global thread id of their launch call."""
    tables = _tables(con)
    if "CUPTI_ACTIVITY_KIND_RUNTIME" not in tables:
        return {}
    # Correlation ids are per process: key launches by (process, id).
    launch = {
        (pid_of(tid), corr): (tid, start)
        for corr, tid, start in con.execute(
            "select correlationId, globalTid, start from CUPTI_ACTIVITY_KIND_RUNTIME"
        )
    }
    by_tid: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
    for table in GPU_TABLES:
        if table not in tables:
            continue
        for start, end, corr, gpid in con.execute(
            f"select start, end, correlationId, globalPid from {table}"
        ):
            hit = launch.get((pid_of(gpid), corr))
            if hit is not None:
                by_tid[hit[0]].append((hit[1], start, end))
    return {tid: sorted(v) for tid, v in by_tid.items()}


def union_length(intervals: list[tuple[int, int]]) -> int:
    total, cur_s, cur_e = 0, None, None
    for s, e in sorted(intervals):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s
    return total


def leaf_ranges(ranges: list[Range]) -> list[Range]:
    """Ranges of one thread with no range nested inside them."""
    leaves = []
    for i, r in enumerate(ranges):
        nxt = ranges[i + 1] if i + 1 < len(ranges) else None
        if nxt is None or nxt.start >= r.end:
            leaves.append(r)
    return leaves


def overlap(a0: int, a1: int, b0: int, b1: int) -> int:
    return max(0, min(a1, b1) - max(a0, b0))


def phase_name(name: str) -> str:
    """'runner: sample' -> 'sample'; 'worker 3: wait rpc' -> 'wait rpc'."""
    return name.split(": ", 1)[1] if ": " in name else name


def build_steps(ranges: list[Range], gpu: dict[int, list]) -> list[Step]:
    by_tid: dict[int, list[Range]] = defaultdict(list)
    for r in ranges:
        by_tid[r.tid].append(r)
    # A step is an execute_model call plus the sample_tokens call that follows
    # it on the same thread: execute_model runs for steps that never sample
    # (no scheduled tokens), so the two counters drift apart.
    steps: dict[tuple[int, int], Step] = {}
    current: dict[int, Step] = {}
    for r in ranges:
        key = outer(r.name)
        if key is None:
            continue
        rank, n = key
        if " execute_model " in r.name:
            step = Step(rank, n, pid_of(r.tid), r.tid)
            steps[(rank, n)] = current[r.tid] = step
            step.windows.append((r.start, r.end))
        elif r.tid in current and len(current[r.tid].windows) == 1:
            current[r.tid].windows.append((r.start, r.end))

    for step in steps.values():
        thread = by_tid[step.tid]
        starts = [r.start for r in thread]
        first, last = min(w[0] for w in step.windows), max(w[1] for w in step.windows)
        lo = bisect.bisect_left(starts, first)
        hi = bisect.bisect_right(starts, last)
        inner = []
        for r in thread[lo:hi]:
            if outer(r.name):
                continue
            if any(s0 <= r.start and r.end <= s1 for s0, s1 in step.windows):
                inner.append(r)
            elif phase_name(r.name) in WORKER_THREAD_PHASES:
                # Between execute_model and sample_tokens: the second RPC.
                step.phases["wait sample rpc"] += (r.end - r.start) / 1e3
        for r in leaf_ranges(inner):
            step.phases[phase_name(r.name)] += (r.end - r.start) / 1e3
        # The wait for this step's RPC: the last "wait rpc" ending before it.
        waits = [
            r
            for r in thread[max(0, lo - 4) : lo]
            if phase_name(r.name) in WORKER_THREAD_PHASES and r.end <= first
        ]
        if waits:
            step.phases["wait rpc"] = (waits[-1].end - waits[-1].start) / 1e3
        for s0, s1 in step.windows:
            for launch, g0, g1 in gpu.get(step.tid, ()):
                if s0 <= launch <= s1:
                    step.gpu.append((g0, g1))

    # Output-thread phases: the first of each after the step's sample_tokens began.
    out_by_pid: dict[int, dict[str, list[Range]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for r in ranges:
        if r.name.startswith("worker ") and phase_name(r.name) in WORKER_OUTPUT_PHASES:
            out_by_pid[pid_of(r.tid)][phase_name(r.name)].append(r)
    for step in steps.values():
        begin = max(w[0] for w in step.windows)
        for name, rs in out_by_pid[step.pid].items():
            i = bisect.bisect_left([r.start for r in rs], begin)
            if i < len(rs):
                step.phases[name] = (rs[i].end - rs[i].start) / 1e3
    return sorted(steps.values(), key=lambda s: (s.rank, s.n))


def engine_rows(ranges: list[Range]) -> tuple[list[Range], dict[int, dict]]:
    """Engine steps and their phases; the submit ranges sorted by end."""
    steps = [r for r in ranges if engine_step(r.name)]
    by_tid: dict[int, list[Range]] = defaultdict(list)
    for r in ranges:
        if r.name.startswith("engine_core: ") and not engine_step(r.name):
            by_tid[r.tid].append(r)
    phases: dict[int, dict] = {}
    submits: list[Range] = []
    for s in steps:
        n = engine_step(s.name)
        row: dict[str, float] = defaultdict(float)
        row["start"] = s.start
        for r in by_tid[s.tid]:
            if s.start <= r.start and r.end <= s.end:
                row[phase_name(r.name)] += (r.end - r.start) / 1e3
                if r.name == "engine_core: submit":
                    submits.append(Range(r.start, r.end, str(n), r.tid))
        row["step"] = (s.end - s.start) / 1e3
        phases[n] = row
    submits.sort(key=lambda r: r.end)
    return submits, phases


def gap_split(
    t0: int, t1: int, leaves: list[Range], starts: list[int]
) -> dict[str, float]:
    split: dict[str, float] = defaultdict(float)
    covered = 0
    i = max(0, bisect.bisect_right(starts, t0) - 1)
    while i < len(leaves) and leaves[i].start < t1:
        o = overlap(t0, t1, leaves[i].start, leaves[i].end)
        if o:
            split[phase_name(leaves[i].name)] += o / 1e3
            covered += o
        i += 1
    split["untracked"] = max(0, t1 - t0 - covered) / 1e3
    return split


def analyze(trace: Path) -> tuple[list[dict], list[str]]:
    con = sqlite3.connect(f"file:{trace}?mode=ro", uri=True)
    ranges = load_ranges(con)
    gpu = load_gpu(con)
    steps = build_steps(ranges, gpu)
    submits, engine = engine_rows(ranges)
    submit_ends = [r.end for r in submits]

    leaves_by_tid: dict[int, list[Range]] = {}
    rows, phase_cols = [], set()
    prev_end: dict[int, int] = {}
    for step in steps:
        if step.tid not in leaves_by_tid:
            thread = sorted(r for r in ranges if r.tid == step.tid)
            leaves_by_tid[step.tid] = leaf_ranges(
                [r for r in thread if not outer(r.name)]
            )
        leaves = leaves_by_tid[step.tid]
        row: dict = {"rank": step.rank, "step": step.n}
        first = min(w[0] for w in step.windows)
        row["host_us"] = (max(w[1] for w in step.windows) - first) / 1e3
        for k, v in step.phases.items():
            row[f"host:{k}"] = v
            phase_cols.add(f"host:{k}")
        if step.gpu:
            g0 = min(s for s, _ in step.gpu)
            g1 = max(e for _, e in step.gpu)
            row["gpu_span_us"] = (g1 - g0) / 1e3
            row["gpu_busy_us"] = union_length(step.gpu) / 1e3
            row["gpu_start_after_host_us"] = (g0 - first) / 1e3
            if step.rank in prev_end:
                t0 = prev_end[step.rank]
                row["gap_us"] = max(0, g0 - t0) / 1e3
                if g0 > t0:
                    for k, v in gap_split(
                        t0, g0, leaves, [r.start for r in leaves]
                    ).items():
                        row[f"gap:{k}"] = v
                        phase_cols.add(f"gap:{k}")
            prev_end[step.rank] = g1
        i = bisect.bisect_right(submit_ends, first) - 1
        if i >= 0:
            n = int(submits[i].name)
            row["engine_step"] = n
            row["dispatch_us"] = (first - submits[i].end) / 1e3
            for k, v in engine[n].items():
                if k != "start":
                    row[f"engine:{k}"] = v
                    phase_cols.add(f"engine:{k}")
        rows.append(row)
    base = [
        "rank",
        "step",
        "engine_step",
        "host_us",
        "gpu_span_us",
        "gpu_busy_us",
        "gpu_start_after_host_us",
        "gap_us",
        "dispatch_us",
    ]
    return rows, base + sorted(phase_cols)


def summarize(rows: list[dict], cols: list[str], source: str) -> str:
    lines = [
        f"# Host path per step (MEASURED, {source})",
        "",
        f"{len(rows)} rank-steps, ranks {sorted({r['rank'] for r in rows})}.",
        "",
        "| column | n | p50 µs | p90 µs |",
        "| --- | --- | --- | --- |",
    ]
    for c in cols[3:]:
        vals = sorted(r[c] for r in rows if c in r)
        if not vals:
            continue
        p50 = statistics.median(vals)
        p90 = vals[min(len(vals) - 1, int(0.9 * len(vals)))]
        lines.append(f"| {c} | {len(vals)} | {p50:.1f} | {p90:.1f} |")
    gap_cols = [c for c in cols if c.startswith("gap:")]
    totals = sorted(
        ((sum(r.get(c, 0) for r in rows), c) for c in gap_cols), reverse=True
    )
    if totals:
        whole = sum(t for t, _ in totals) or 1
        lines += ["", "GPU idle between steps, by the host range open then:", ""]
        lines += [f"- {c[4:]}: {100 * t / whole:.1f}%" for t, c in totals[:8]]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("trace", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    rows, cols = analyze(args.trace)
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "steps.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, restval="")
        w.writeheader()
        w.writerows(rows)
    (args.out / "summary.md").write_text(summarize(rows, cols, args.trace.name))
    print(f"HOST-PATH {len(rows)} rank-steps -> {args.out}")


if __name__ == "__main__":
    main()
