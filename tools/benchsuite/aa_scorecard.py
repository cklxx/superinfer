# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compose an AA-shaped Time/Cost per Intelligence Index task scorecard.

The primary metrics are derived, not timed, exactly as AA derives them::

    time_per_task = sum_i w_i * output_tokens_per_task_i * r / S_ours
    cost_per_task = sum_i w_i * (input*p_in + cached*p_cache + output*p_out) * r

The reference profile (`data/aa-reference/deepseek-v4.1-flash-1017.json`) supplies
the weights, per-eval output tokens, prices, cache-hit rate and reference values.
`S_ours` is the equal-weight mean of the medians of four workloads: 1k, 10k, 100k
from the sweep and the closed-loop agentic replay. The self-hosted cost uses the
measured aggregate throughput and the rented node price. All outputs are labelled
`not AA-measured`; AA uses a 5-day mean of 6-hourly runs, this is one run.

Inputs are machine-readable only:

* sweep: per-cell JSON with per-request ``output_tokens``, ``duration_s``, ``ok``,
  ``error_kind``, ``endpoint_failure`` and a cell ``wall_clock_s``;
* replay: ``sessions.jsonl`` plus ``summary.json`` from ``replay_traces.py``;
* suite: ``tasks.jsonl`` per-task rows with ``workload``, ``c``, ``correct``,
  ``status``, token counts and ``request_spans_s``;
* run manifest: node $/h, model revision, sampling profile and dataset hashes.

Usage::

    python tools/benchsuite/aa_scorecard.py score --run-dir /data/run
    python tools/benchsuite/aa_scorecard.py compare --candidate /data/cand \\
        --baseline /data/base

The score command writes ``scorecard.json`` and ``scorecard.md``. The compare
command adds the spec's gates and a seeded bootstrap CI; missing or mismatched
inputs are reported as NOT-COMPARABLE, never silently defaulted.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REFERENCE = (
    REPO_ROOT / "tools/benchsuite/data/aa-reference/deepseek-v4.1-flash-1017.json"
)
WORKLOADS = ("1k", "10k", "100k", "agentic")
SWEEP_WORKLOADS = ("1k", "10k", "100k")
CONCURRENCIES = (1, 10)
TASK_STATUSES = {"VALID", "INVALID", "NOT-DISPATCHED", "TRUNCATED"}
ENDPOINT_KINDS = {"timeout", "network", "incomplete_read", "malformed_stream"}
LABEL_TIME = "AA formula, AA token profile, our speed; not AA-measured"
LABEL_API_COST = "AA formula, AA token profile, AA prices; not AA-measured"
LABEL_API_COST_FALLBACK = (
    "AA published per-eval cost x r (per-eval input/cached tokens not published); "
    "not AA-measured"
)
LABEL_SELF_HOSTED = "ours, not AA"
LABEL_NOT_AA_INDEX = (
    "NOT-AA-INDEX: our suite, not the AA Intelligence Index; no coverage of "
    "45% of Index weight"
)
LABEL_ACCURACY = f"{LABEL_NOT_AA_INDEX}; suite macro accuracy"
LABEL_ERROR = "AA definition, our workloads"
# AA's per-eval shares of weighted output tokens (DATASETS.md), each mapped to
# the closest thing this suite measures, weighted toward long multi-turn
# sessions and long answers:
#   A  Briefcase 21.8 + Terminal-Bench 15.7 + Terminal-Bench-Science 34.7
#      + FrontierCode 12.5 = 84.7: closed-loop replay of real repo agent loops
#   L  CritPt 8.6 + HLE-Diamond 3.7 = 12.3: math and science long answers
#   T  AutomationBench 2.3: tool-use
#   B  GDP.pdf 0.6: repo-QA over long context and code-edit
#   C  Omniscience 0.16: closed-book recall
CLASS_WEIGHTS = {"A": 0.847, "L": 0.123, "T": 0.023, "B": 0.006, "C": 0.0016}
CLASS_WORKLOADS = {
    "A": (),
    "L": ("math", "science"),
    "T": ("tool-use",),
    "B": ("code-edit", "repo-qa-1k", "repo-qa-10k", "repo-qa-100k"),
    "C": ("repo-qa-closed",),
}
CLASS_LABEL = (
    "class-weighted to AA's token profile (A agentic replay 84.7% / L long "
    "answers 12.3% / T tool-use 2.3% / B 0.6% / C 0.16%; grouping ours); "
    "NOT-AA-INDEX"
)
LABEL_RATIO = CLASS_LABEL
CAP_HIT_LIMIT = 0.10
SUITE_FAILURE_TOLERANCE = 0.01
Z_GATE = 1.645
Z_95 = 1.645
Z_80 = 0.8416
DEFAULT_ASSUMED_FLIP_RATE = 0.10
FIVE_DAY_CAVEAT = (
    "AA uses a 5-day mean of 6-hourly runs; this scorecard is one run at the "
    "stated concurrency. It is not an AA measurement."
)


class MissingInput(RuntimeError):
    """A required machine-readable input is absent or malformed."""


def _leaf(obj: dict, key: str = "value"):
    value = obj.get(key)
    if isinstance(value, dict) and "value" in value:
        return value["value"]
    return value


def load_reference(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("kind") != "aa-intelligence-index-reference-profile":
        raise MissingInput(f"{path} is not an AA reference profile")
    if not data.get("evals"):
        raise MissingInput(f"{path} has no evals")
    return data


def reference_time_per_task(reference: dict, r: float, speed_tok_s: float) -> float:
    """AA Time per Task: sum_i w_i * OutTok_i * r / S."""
    if not speed_tok_s or speed_tok_s <= 0:
        raise MissingInput("S_ours must be positive")
    total = 0.0
    for item in reference["evals"]:
        weight = _leaf(item["weight"], "value")
        out_tokens = _leaf(item["output_tokens_per_task"], "value")
        if weight is None or out_tokens is None:
            raise MissingInput(f"{item['id']}: missing weight or output tokens")
        total += weight * out_tokens * r / speed_tok_s
    return total


def reference_api_cost(reference: dict, r: float) -> tuple[float, str, str]:
    """AA Cost per Task from AA tokens*prices, or published cost * r."""
    prices = reference["prices_usd_per_mtok"]
    p_in = _leaf(prices["input"], "value")
    p_cached = _leaf(prices["cached_input"], "value")
    p_out = _leaf(prices["output"], "value")
    if p_in is None or p_cached is None or p_out is None:
        raise MissingInput("reference prices are incomplete")
    exact = True
    for item in reference["evals"]:
        for key in ("input_tokens_per_task", "cached_tokens_per_task"):
            if _leaf(item[key], "value") is None:
                exact = False
    if exact:
        total = 0.0
        for item in reference["evals"]:
            weight = _leaf(item["weight"], "value")
            in_tokens = _leaf(item["input_tokens_per_task"], "value")
            cached = _leaf(item["cached_tokens_per_task"], "value")
            out_tokens = _leaf(item["output_tokens_per_task"], "value")
            total += (
                weight
                * r
                * (in_tokens * p_in + cached * p_cached + out_tokens * p_out)
                / 1e6
            )
        return total, "token_formula", LABEL_API_COST
    total = 0.0
    for item in reference["evals"]:
        weight = _leaf(item["weight"], "value")
        cost = _leaf(item["cost_per_task_usd"], "value")
        if weight is None or cost is None:
            raise MissingInput(f"{item['id']}: missing published cost")
        total += weight * cost * r
    return total, "published_cost_times_r", LABEL_API_COST_FALLBACK


def self_hosted_cost(
    reference: dict, r: float, x_tok_s: float, node_usd_per_hour: float
) -> float:
    """Ours: sum_i w_i * OutTok_i * r * node$/s / X_ours."""
    if not x_tok_s or x_tok_s <= 0:
        raise MissingInput("X_ours must be positive")
    if node_usd_per_hour is None or node_usd_per_hour <= 0:
        raise MissingInput("node_usd_per_hour is unset")
    weighted_tokens = 0.0
    for item in reference["evals"]:
        weight = _leaf(item["weight"], "value")
        out_tokens = _leaf(item["output_tokens_per_task"], "value")
        if weight is None or out_tokens is None:
            raise MissingInput(f"{item['id']}: missing weight or output tokens")
        weighted_tokens += weight * out_tokens * r
    return weighted_tokens * (node_usd_per_hour / 3600.0) / x_tok_s


def classify_error_kind(kind: str | None) -> str:
    """Endpoint vs client-invalid from a request error kind."""
    if kind is None:
        return "none"
    if not isinstance(kind, str):
        return "client"
    if kind in ENDPOINT_KINDS:
        return "endpoint"
    if kind.startswith("http_"):
        suffix = kind.split("_", 1)[1]
        if suffix == "5xx":
            return "endpoint"
        if suffix == "4xx":
            return "client"
        try:
            status = int(suffix)
        except ValueError:
            return "client"
        return "endpoint" if status in (408, 429) or status >= 500 else "client"
    return "client"


def _normal_cdf(value: float) -> float:
    return 0.5 * (1.0 + math.erf(value / math.sqrt(2.0)))


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    weight = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * weight


def harmonic_mean(values: list[float]) -> float | None:
    if not values or any(value <= 0 for value in values):
        return None
    return len(values) / sum(1.0 / value for value in values)


def _manifest_path(run_dir: Path, manifest: dict | None, override: Path | None) -> Path:
    if override is not None:
        return override
    if manifest and manifest.get("task_rows"):
        return run_dir / manifest["task_rows"]
    return run_dir / "suite/tasks.jsonl"


def load_manifest(run_dir: Path, override: Path | None = None) -> dict:
    path = override or run_dir / "manifest.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise MissingInput(f"{path}: malformed JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise MissingInput(f"{path}: manifest must be an object")
    return data


def load_run_metadata(run_dir: Path, override: Path | None = None) -> dict:
    """Load run metadata, filling gaps from the sweep and suite manifests."""
    metadata = load_manifest(run_dir, override)
    sidecars = (
        run_dir / "sweep" / "sweep-manifest.json",
        run_dir / "suite" / "manifest.json",
    )
    for path in sidecars:
        if not path.exists():
            continue
        try:
            extra = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise MissingInput(f"{path}: malformed JSON: {exc}") from exc
        if not isinstance(extra, dict):
            raise MissingInput(f"{path}: manifest must be an object")
        for key, value in extra.items():
            if metadata.get(key) is not None:
                continue
            if key == "task_rows" and isinstance(value, str):
                rows = Path(value)
                if not rows.is_absolute():
                    resolved = (path.parent / rows).resolve()
                    try:
                        value = str(resolved.relative_to(run_dir.resolve()))
                    except ValueError:
                        value = str(resolved)
            metadata[key] = value
    return metadata


def _request_endpoint_failure(request: dict) -> bool:
    explicit = request.get("endpoint_failure")
    if isinstance(explicit, bool):
        return explicit
    return classify_error_kind(request.get("error_kind")) == "endpoint"


def compute_sweep_cell(cell: dict) -> dict:
    """Turn one sweep cell into per-request speed and token vectors."""
    workload = cell.get("workload") or cell.get("id") or cell.get("name")
    concurrency = cell.get("concurrency", cell.get("c"))
    requests = cell.get("requests")
    wall = cell.get("wall_clock_s", cell.get("wall_s", cell.get("cell_wall_s")))
    if workload not in SWEEP_WORKLOADS:
        raise MissingInput(f"sweep workload {workload!r} is not 1k/10k/100k")
    if not isinstance(concurrency, int) or concurrency <= 0:
        raise MissingInput(f"{workload}: bad concurrency {concurrency!r}")
    if not isinstance(requests, list) or not requests:
        raise MissingInput(f"{workload}@{concurrency}: no requests")
    speeds: list[float] = []
    outputs: list[int] = []
    durations: list[float] = []
    request_ids: list[str | int | None] = []
    endpoint_failures = 0
    client_invalid = 0
    total_output = 0
    total_duration = 0.0
    missing_failure_durations = 0
    ttfts: list[float] = []
    itls: list[float] = []
    for request in requests:
        ok = bool(request.get("ok"))
        out = request.get("output_tokens")
        duration = request.get("duration_s")
        if not isinstance(duration, (int, float)) or duration < 0:
            if ok:
                raise MissingInput(
                    f"{workload}@{concurrency}: ok request has no duration_s"
                )
            missing_failure_durations += 1
            duration = 0.0
        total_duration += float(duration)
        output = int(out) if isinstance(out, (int, float)) else 0
        if ok:
            if output <= 0:
                raise MissingInput(
                    f"{workload}@{concurrency}: ok request has no output_tokens"
                )
            speeds.append(output / float(duration) if duration > 0 else 0.0)
            outputs.append(output)
            total_output += output
        elif _request_endpoint_failure(request):
            endpoint_failures += 1
            speeds.append(0.0)
            outputs.append(0)
        else:
            # AA excludes client-side failures from the speed denominator;
            # they are reported separately, not scored as zero.
            client_invalid += 1
            continue
        durations.append(float(duration))
        request_ids.append(request.get("request_id"))
        ttft = request.get("ttft_s")
        if isinstance(ttft, (int, float)):
            ttfts.append(float(ttft) * 1000.0)
        itl = request.get("itl_s")
        if isinstance(itl, (int, float)):
            itls.append(float(itl) * 1000.0)
        elif isinstance(itl, list):
            itls.extend(float(value) * 1000.0 for value in itl)
    if not speeds:
        raise MissingInput(f"{workload}@{concurrency}: only client-side failures")
    wall_value = float(wall) if isinstance(wall, (int, float)) and wall > 0 else None
    return {
        "workload": workload,
        "concurrency": concurrency,
        "requests": len(requests),
        "output_tokens": total_output,
        "wall_clock_s": wall_value,
        "request_duration_s": total_duration,
        "speeds": speeds,
        "request_outputs": outputs,
        "request_durations": durations,
        "request_ids": request_ids,
        "median_speed_tok_s": statistics.median(speeds),
        "aggregate_speed_tok_s": (total_output / wall_value if wall_value else None),
        "speed_status": ("INVALID(client-failures)" if client_invalid else "MEASURED"),
        "endpoint_failures": endpoint_failures,
        "client_invalid": client_invalid,
        "missing_failure_durations": missing_failure_durations,
        "ttft_ms_p50": percentile(ttfts, 50),
        "ttft_ms_p90": percentile(ttfts, 90),
        "itl_ms_p50": percentile(itls, 50),
        "itl_ms_p90": percentile(itls, 90),
    }


def _sweep_cell_paths(sweep_dir: Path, errors: list[str]) -> list[Path] | None:
    """Resolve a sweep manifest's cell paths, or None for a directory scan."""
    manifest_path = sweep_dir / "sweep-manifest.json"
    if not manifest_path.exists():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        errors.append(f"{manifest_path.name}: malformed JSON: {exc}")
        return []
    if not isinstance(manifest, dict):
        errors.append(f"{manifest_path.name}: manifest must be an object")
        return []
    entries = manifest.get("cells")
    if not isinstance(entries, list):
        errors.append(f"{manifest_path.name}: cells must be a list")
        return []
    paths: list[Path] = []
    for entry in entries:
        if not isinstance(entry, str):
            errors.append(f"{manifest_path.name}: cell entry must be a path")
            continue
        path = manifest_path.parent / entry
        if not path.exists():
            errors.append(f"missing sweep cell {entry}")
            continue
        paths.append(path)
    return paths


def load_sweep(sweep_dir: Path) -> tuple[dict[int, dict[str, dict]], list[str]]:
    errors: list[str] = []
    cells: dict[tuple[int, str], dict] = {}
    if not sweep_dir.exists():
        return {}, [f"missing sweep directory {sweep_dir}"]
    listed = _sweep_cell_paths(sweep_dir, errors)
    paths = sorted(sweep_dir.rglob("*.json")) if listed is None else listed
    for path in paths:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errors.append(f"{path.name}: malformed JSON: {exc}")
            continue
        if not isinstance(data, dict):
            errors.append(f"{path.name}: cell must be an object")
            continue
        entries = data.get("cells")
        if isinstance(entries, list) and all(
            isinstance(entry, str) for entry in entries
        ):
            errors.append(f"{path.name}: unexpected nested sweep manifest")
            continue
        if entries is None:
            entries = [data] if "requests" in data else []
        if not isinstance(entries, list):
            errors.append(f"{path.name}: cells must be a list")
            continue
        for cell in entries:
            if not isinstance(cell, dict):
                errors.append(f"{path.name}: cell must be an object")
                continue
            try:
                stats = compute_sweep_cell(cell)
            except MissingInput as exc:
                errors.append(f"{path.name}: {exc}")
                continue
            key = (stats["concurrency"], stats["workload"])
            if key in cells:
                errors.append(
                    f"duplicate sweep cell {stats['workload']}@{stats['concurrency']}"
                )
                continue
            cells[key] = stats
    by_c: dict[int, dict[str, dict]] = {}
    for (concurrency, workload), stats in cells.items():
        by_c.setdefault(concurrency, {})[workload] = stats
    return by_c, errors


def _turn_valid(turn: dict) -> bool:
    return (
        not turn.get("aborted", False)
        and turn.get("error") is None
        and turn.get("usage") is not None
        and turn.get("shape_ok") is not False
        and turn.get("prompt_ok") is not False
        and turn.get("ttft_s") is not None
        and turn.get("wall_s") is not None
        and turn.get("cache_ok") is not False
    )


def compute_replay_session(session: dict) -> dict:
    """Turn one replay session into AA's answered-request speed."""
    answered_output = session.get("answered_output_tokens")
    if answered_output is None:
        answered_output = session.get("scored_output_tokens")
    if answered_output is None:
        answered_output = session.get("output_tokens", 0)
    answering_time = session.get("answering_time_s")
    if answering_time is None:
        turns = session.get("turns")
        if not isinstance(turns, list):
            raise MissingInput(
                f"{session.get('session_id')}: no answering_time_s or turns"
            )
        answering_time = sum(
            float(turn.get("request_s") or 0.0) for turn in turns if _turn_valid(turn)
        )
    answered_output = int(answered_output or 0)
    answering_time = float(answering_time or 0.0)
    ok = bool(session.get("ok", session.get("valid", False)))
    endpoint_failure = bool(
        session.get("endpoint_failure", session.get("endpoint_failed", False))
    )
    client_invalid = bool(session.get("client_invalid", False))
    if not ok and not endpoint_failure and not client_invalid:
        client_invalid = True
    speed = answered_output / answering_time if answering_time > 0 else 0.0
    return {
        "session_id": session.get("session_id"),
        "ok": ok,
        "endpoint_failure": endpoint_failure,
        "client_invalid": client_invalid,
        "answered_output_tokens": answered_output,
        "answering_time_s": answering_time,
        "speed_tok_s": speed,
        "started_at": session.get("started_at"),
        "ended_at": session.get("ended_at"),
        "prompt_tokens": session.get("prompt_tokens"),
        "cached_input_tokens": session.get("cached_input_tokens"),
        "turns_attempted": session.get("turns_attempted"),
        "turns_valid": session.get("turns_valid"),
    }


def _token_sessions(sessions: list[dict]) -> dict:
    """Per-session turn tokens for the class-A ratio, keyed by session id."""
    token_sessions = {}
    for session in sessions:
        turns = session.get("turns")
        if not isinstance(turns, list):
            turns = []
        token_sessions[session.get("session_id")] = {
            "ok": bool(session.get("ok", session.get("valid", False))),
            "turns": [
                {
                    "turn": turn.get("turn"),
                    "completion_tokens": turn.get("completion_tokens"),
                    "cap_hit": bool(turn.get("cap_hit", False)),
                }
                for turn in turns
            ],
        }
    return token_sessions


def compute_replay_stats(
    sessions: list[dict],
    wall_clock_s: float | None = None,
    natural_length: bool = False,
) -> dict:
    stats = [compute_replay_session(session) for session in sessions]
    speeds = [item["speed_tok_s"] for item in stats]
    total_output = sum(item["answered_output_tokens"] for item in stats)
    total_time = sum(item["answering_time_s"] for item in stats)
    if wall_clock_s is None:
        starts = [
            item["started_at"]
            for item in stats
            if isinstance(item["started_at"], (int, float))
        ]
        ends = [
            item["ended_at"]
            for item in stats
            if isinstance(item["ended_at"], (int, float))
        ]
        if starts and ends:
            wall_clock_s = max(ends) - min(starts)
    wall_clock_s = (
        float(wall_clock_s)
        if isinstance(wall_clock_s, (int, float)) and wall_clock_s > 0
        else None
    )
    endpoint_failures = sum(item["endpoint_failure"] for item in stats)
    client_invalid = sum(item["client_invalid"] for item in stats)
    prompted = sum(
        item["prompt_tokens"] for item in stats if item["prompt_tokens"] is not None
    )
    cached = sum(
        item["cached_input_tokens"]
        for item in stats
        if item["cached_input_tokens"] is not None
    )
    cache_complete = all(
        item["prompt_tokens"] is not None and item["cached_input_tokens"] is not None
        for item in stats
    )
    return {
        "sessions": len(stats),
        "natural_length": natural_length,
        "token_sessions": _token_sessions(sessions),
        "session_stats": stats,
        "session_ids": [item["session_id"] for item in stats],
        "answered_output_tokens": total_output,
        "answering_time_s": total_time,
        "speeds": speeds,
        "median_speed_tok_s": statistics.median(speeds) if speeds else None,
        "speed_status": ("INVALID(client-failures)" if client_invalid else "MEASURED"),
        "aggregate_speed_tok_s": (
            total_output / wall_clock_s if wall_clock_s else None
        ),
        "run_wall_clock_s": wall_clock_s,
        "aggregate_basis": (
            "run_wall_clock" if wall_clock_s else "run_wall_clock_missing"
        ),
        "endpoint_failures": endpoint_failures,
        "client_invalid": client_invalid,
        "measured_cache_hit_fraction": (
            cached / prompted if cache_complete and prompted > 0 else None
        ),
        "cache_complete": cache_complete,
    }


def load_replay(replay_dir: Path) -> tuple[dict[int, dict], list[str]]:
    """Replay stats per concurrency.

    A fixed-length (AA-shaped) arm supplies the speed. A natural-length arm at
    the same concurrency supplies only the token sessions for the class-A
    ratio; alone, it supplies both, as before.
    """
    errors: list[str] = []
    runs: dict[bool, dict[int, dict]] = {False: {}, True: {}}
    if not replay_dir.exists():
        return {}, [f"missing replay directory {replay_dir}"]
    for path in sorted(replay_dir.rglob("sessions.jsonl")):
        summary_path = path.parent / "summary.json"
        summary = {}
        if summary_path.exists():
            try:
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                errors.append(f"{summary_path}: malformed JSON: {exc}")
        concurrency = summary.get("concurrency")
        if concurrency is None:
            errors.append(f"{path}: summary.json has no concurrency")
            continue
        try:
            sessions = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        except json.JSONDecodeError as exc:
            errors.append(f"{path}: malformed JSONL: {exc}")
            continue
        if not sessions:
            errors.append(f"{path}: no sessions")
            continue
        natural = bool(summary.get("natural_length"))
        kind = runs[natural]
        if int(concurrency) in kind:
            label = "natural-length " if natural else ""
            errors.append(f"duplicate {label}replay concurrency {concurrency}")
            continue
        try:
            kind[int(concurrency)] = compute_replay_stats(
                sessions,
                wall_clock_s=summary.get("wall_clock_s"),
                natural_length=natural,
            )
        except MissingInput as exc:
            errors.append(f"{path}: {exc}")
    by_c = dict(runs[False])
    for concurrency, stats in runs[True].items():
        if concurrency in by_c:
            by_c[concurrency] = {
                **by_c[concurrency],
                "natural_length": True,
                "token_sessions": stats["token_sessions"],
                "token_source": "natural-length arm",
            }
        else:
            by_c[concurrency] = stats
    return by_c, errors


def load_suite(suite_path: Path, manifest: dict) -> tuple[list[dict], list[str]]:
    if not suite_path.exists():
        return [], [f"missing suite rows {suite_path}"]
    errors: list[str] = []
    rows: list[dict] = []
    required = {
        "workload",
        "c",
        "task",
        "task_id",
        "repeat",
        "correct",
        "status",
        "prompt_tokens",
        "cached_tokens",
        "completion_tokens",
        "request_spans_s",
    }
    try:
        lines = suite_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        return [], [f"{suite_path}: {exc}"]
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"{suite_path}:{index + 1}: malformed JSON: {exc}")
            continue
        missing = sorted(required - set(row))
        if missing:
            errors.append(
                f"{suite_path}:{index + 1}: missing fields {','.join(missing)}"
            )
            continue
        if row["status"] not in TASK_STATUSES:
            errors.append(f"{suite_path}:{index + 1}: bad status {row['status']!r}")
            continue
        if not isinstance(row["request_spans_s"], list):
            errors.append(f"{suite_path}:{index + 1}: request_spans_s is not a list")
            continue
        if row["correct"] is not None and not isinstance(row["correct"], bool):
            errors.append(f"{suite_path}:{index + 1}: correct must be bool or null")
            continue
        if not isinstance(row["c"], int):
            errors.append(f"{suite_path}:{index + 1}: c must be an integer")
            continue
        if not isinstance(row["task_id"], str) or not row["task_id"]:
            errors.append(
                f"{suite_path}:{index + 1}: task_id must be a non-empty string"
            )
            continue
        if row.get("cap_hit") is not None and not isinstance(row["cap_hit"], bool):
            errors.append(f"{suite_path}:{index + 1}: cap_hit must be bool or null")
            continue
        if row.get("finish_reason") is not None and not isinstance(
            row["finish_reason"], str
        ):
            errors.append(
                f"{suite_path}:{index + 1}: finish_reason must be a string or null"
            )
            continue
        rows.append(row)
    return rows, errors


def _row_cap_hit(row: dict) -> bool:
    """A task whose generation hit the per-request token cap."""
    return row.get("cap_hit") is True or row.get("finish_reason") == "length"


def _row_failure(row: dict) -> bool:
    """A suite task that failed, excluding cap hits and deadline bookkeeping."""
    return (
        row.get("status") in ("INVALID", "TRUNCATED")
        or row.get("endpoint_failure") is True
    )


def suite_stats(rows: list[dict], concurrency: int) -> dict:
    selected = [row for row in rows if int(row["c"]) == concurrency]
    if not selected:
        raise MissingInput(f"suite has no rows at c={concurrency}")
    by_workload: dict[str, list[dict]] = {}
    for row in selected:
        by_workload.setdefault(row["workload"], []).append(row)
    workloads: dict[str, dict] = {}
    correct_by_key: dict[tuple, bool] = {}
    tokens_by_key: dict[tuple, int | None] = {}
    for workload, items in sorted(by_workload.items()):
        correct = sum(row["correct"] is True for row in items)
        never = sum(row["status"] == "NOT-DISPATCHED" for row in items)
        truncated = sum(row["status"] == "TRUNCATED" for row in items)
        invalid = sum(row["status"] == "INVALID" for row in items)
        cap_hits = sum(_row_cap_hit(row) for row in items)
        failures = sum(_row_failure(row) for row in items)
        spans = [sum(float(value) for value in row["request_spans_s"]) for row in items]
        workloads[workload] = {
            "tasks": len(items),
            "correct": correct,
            "wrong": len(items) - correct,
            "accuracy": correct / len(items) if items else None,
            "never_dispatched": never,
            "truncated": truncated,
            "invalid": invalid,
            "cap_hits": cap_hits,
            "cap_hit_rate": cap_hits / len(items) if items else None,
            "failures": failures,
            "failure_rate": failures / len(items) if items else None,
            "wall_per_task_s": statistics.mean(spans) if spans else None,
            "label": LABEL_NOT_AA_INDEX,
        }
        for row in items:
            key = (row["workload"], row["task_id"], row["repeat"])
            if key in correct_by_key:
                raise MissingInput(f"duplicate suite task {key}")
            correct_by_key[key] = row["correct"] is True
            tokens_by_key[key] = (
                int(row["completion_tokens"])
                if row.get("completion_tokens") is not None
                else None
            )
    macro = statistics.mean(
        item["accuracy"] for item in workloads.values() if item["accuracy"] is not None
    )
    all_spans = [
        sum(float(value) for value in row["request_spans_s"]) for row in selected
    ]
    cap_hits = sum(_row_cap_hit(row) for row in selected)
    failures = sum(_row_failure(row) for row in selected)
    return {
        "rows": selected,
        "workloads": workloads,
        "macro_accuracy": macro,
        "cap_hits": cap_hits,
        "cap_hit_rate": cap_hits / len(selected) if selected else None,
        "failures": failures,
        "failure_rate": failures / len(selected) if selected else None,
        "correct_by_key": correct_by_key,
        "tokens_by_key": tokens_by_key,
        "wall_per_task_s": statistics.mean(all_spans),
        "label": LABEL_NOT_AA_INDEX,
    }


def class_a_pairs(
    candidate: dict, baseline: dict
) -> tuple[list[tuple[int, int]], dict]:
    """Pair replay sessions by id for the class-A ratio.

    A turn that hits the token cap, and every later turn of that session, is
    dropped: the capped reply enters the closed-loop history, so later turns
    no longer measure the same prompt. The cut is the union over both arms.
    """
    stats = {
        "paired_sessions": 0,
        "excluded_sessions": 0,
        "capped_sessions": 0,
        "paired_turns": 0,
        "cap_hit_excluded_turns": 0,
    }
    pairs: list[tuple[int, int]] = []
    ids = sorted(
        {key for key in candidate if key is not None}
        & {key for key in baseline if key is not None},
        key=str,
    )
    for session_id in ids:
        stats["paired_sessions"] += 1
        first = candidate[session_id]
        second = baseline[session_id]
        if not first.get("ok") or not second.get("ok"):
            stats["excluded_sessions"] += 1
            continue
        first_turns = {
            turn["turn"]: turn
            for turn in first.get("turns", [])
            if turn.get("turn") is not None
        }
        second_turns = {
            turn["turn"]: turn
            for turn in second.get("turns", [])
            if turn.get("turn") is not None
        }
        common = sorted(set(first_turns) & set(second_turns))
        cut = len(common)
        for position, turn in enumerate(common):
            if first_turns[turn].get("cap_hit") or second_turns[turn].get("cap_hit"):
                cut = position
                stats["capped_sessions"] += 1
                break
        stats["cap_hit_excluded_turns"] += len(common) - cut
        kept = common[:cut]
        totals = []
        for turns in (first_turns, second_turns):
            values = [
                turns[turn].get("completion_tokens")
                for turn in kept
                if turns[turn].get("completion_tokens") is not None
            ]
            if len(values) != len(kept):
                totals = []
                break
            totals.append(sum(values))
        if not totals:
            stats["excluded_sessions"] += 1
            continue
        stats["paired_turns"] += len(kept)
        pairs.append((int(totals[0]), int(totals[1])))
    return pairs, stats


def suite_token_pairs(
    candidate: dict, baseline: dict, workloads: tuple[str, ...]
) -> tuple[list[tuple[int, int]], dict]:
    """Pair suite tasks in ``workloads`` that are VALID and uncapped in both arms."""
    keys = [
        key
        for key in sorted(set(candidate) & set(baseline), key=str)
        if key[0] in workloads
    ]
    usable = [
        key
        for key in keys
        if candidate[key]["status"] == "VALID"
        and baseline[key]["status"] == "VALID"
        and not _row_cap_hit(candidate[key])
        and not _row_cap_hit(baseline[key])
    ]
    pairs = [
        (
            int(candidate[key]["completion_tokens"]),
            int(baseline[key]["completion_tokens"]),
        )
        for key in usable
        if candidate[key].get("completion_tokens") is not None
        and baseline[key].get("completion_tokens") is not None
        and int(baseline[key]["completion_tokens"]) > 0
    ]
    return pairs, {
        "paired_tasks": len(usable),
        "excluded_pairs": len(keys) - len(usable),
        "cap_hit_excluded_pairs": sum(
            1
            for key in keys
            if _row_cap_hit(candidate[key]) or _row_cap_hit(baseline[key])
        ),
    }


def _class_weights(class_pairs: dict[str, list[tuple[int, int]]]) -> dict[str, float]:
    available = {
        name: CLASS_WEIGHTS[name]
        for name, pairs in class_pairs.items()
        if name in CLASS_WEIGHTS and any(pair[1] > 0 for pair in pairs)
    }
    total = sum(available.values())
    return {name: weight / total for name, weight in available.items()}


def _sample_class_ratios(
    class_pairs: dict[str, list[tuple[int, int]]],
    weights: dict[str, float],
    rng: random.Random,
) -> dict[str, float] | None:
    ratios = {}
    for name in weights:
        pairs = class_pairs[name]
        picked = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        base = sum(pair[1] for pair in picked)
        if base <= 0:
            return None
        ratios[name] = sum(pair[0] for pair in picked) / base
    return ratios


def bootstrap_class_ratio(
    class_pairs: dict[str, list[tuple[int, int]]],
    samples: int,
    seed: int,
) -> dict:
    """Class-weighted token ratio with the AA token-profile weights.

    r = sum_class W_class * r_class over the classes that have paired data.
    Class A has no fallback: without agentic pairs the ratio is NOT-COMPARABLE.
    """
    weights = _class_weights(class_pairs)
    classes: dict[str, dict] = {}
    for name in CLASS_WEIGHTS:
        pairs = class_pairs.get(name) or []
        base = sum(pair[1] for pair in pairs)
        classes[name] = {
            "r": sum(pair[0] for pair in pairs) / base if pairs and base > 0 else None,
            "pairs": len(pairs),
            "weight": weights.get(name),
            "weight_aa": CLASS_WEIGHTS[name],
            "status": "MEASURED" if name in weights else "NO-DATA",
        }
    if "A" not in weights:
        return {
            "value": None,
            "ci_low": None,
            "ci_high": None,
            "flag": False,
            "status": "NOT-COMPARABLE",
            "reason": "token-ratio: no agentic data",
            "classes": classes,
            "label": LABEL_RATIO,
        }
    rng = random.Random(seed)
    combined: list[float] = []
    per_class: dict[str, list[float]] = {name: [] for name in weights}
    for _ in range(samples):
        ratios = _sample_class_ratios(class_pairs, weights, rng)
        if ratios is None:
            continue
        combined.append(sum(weights[name] * ratios[name] for name in weights))
        for name, ratio in ratios.items():
            per_class[name].append(ratio)
    for name, values in per_class.items():
        classes[name]["ci_low"] = percentile(values, 2.5)
        classes[name]["ci_high"] = percentile(values, 97.5)
        classes[name]["samples"] = len(values)
    ci_low = percentile(combined, 2.5)
    ci_high = percentile(combined, 97.5)
    flag = (
        ci_low is not None and ci_high is not None and (ci_high < 1.0 or ci_low > 1.0)
    )
    return {
        "value": sum(weights[name] * classes[name]["r"] for name in weights),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "flag": flag,
        "status": "MEASURED",
        "pairs": sum(len(pairs) for pairs in class_pairs.values()),
        "classes": classes,
        "weights": weights,
        "label": LABEL_RATIO,
    }


def bootstrap_accuracy_delta(
    candidate: dict[tuple, bool],
    baseline: dict[tuple, bool],
    samples: int,
    seed: int,
) -> dict:
    keys = [key for key in sorted(candidate, key=str) if key in baseline]
    if not keys:
        return {
            "value": None,
            "lower": None,
            "status": "NOT-COMPARABLE",
            "reason": "no paired suite tasks",
        }
    deltas = [
        (1.0 if candidate[key] else 0.0) - (1.0 if baseline[key] else 0.0)
        for key in keys
    ]
    rng = random.Random(seed)
    means = []
    for _ in range(samples):
        picked = [deltas[rng.randrange(len(deltas))] for _ in deltas]
        means.append(sum(picked) / len(picked))
    return {
        "value": sum(deltas) / len(deltas),
        "lower": percentile(means, 5.0),
        "status": "MEASURED",
        "pairs": len(keys),
        "label": "paired suite accuracy delta; not AA-measured",
    }


def aa_null_distribution(
    flip_rate: float, pairs: int, samples: int = 2000, seed: int = 0
) -> dict:
    """Null distribution of |delta accuracy| implied by an A/A flip rate."""
    if pairs <= 0 or flip_rate is None or not 0.0 <= flip_rate <= 1.0:
        return {
            "status": "NOT-COMPARABLE",
            "reason": "A/A flip rate and paired task count are required",
        }
    rng = random.Random(seed)
    abs_deltas = []
    signed_deltas = []
    for _ in range(samples):
        flips = sum(1 for _ in range(pairs) if rng.random() < flip_rate)
        signed = sum(1 if rng.random() < 0.5 else -1 for _ in range(flips))
        signed_deltas.append(signed / pairs)
        abs_deltas.append(abs(signed) / pairs)
    se = math.sqrt(flip_rate / pairs)
    if se > 0:
        margin = max(0.02, (Z_GATE + Z_95) * se)
        expected_false_fail = _normal_cdf(Z_GATE - margin / se)
        minimum_drop = (Z_95 + Z_80) * se
    else:
        margin = 0.02
        expected_false_fail = 0.0
        minimum_drop = 0.0
    return {
        "status": "MEASURED",
        "flip_rate": flip_rate,
        "pairs": pairs,
        "mean_signed_delta": statistics.mean(signed_deltas),
        "signed_delta_p2_5": percentile(signed_deltas, 2.5),
        "signed_delta_p50": percentile(signed_deltas, 50.0),
        "signed_delta_p97_5": percentile(signed_deltas, 97.5),
        "mean_abs_delta": statistics.mean(abs_deltas),
        "p95_abs_delta": percentile(abs_deltas, 95.0),
        "se": se,
        "margin_pts": margin,
        "expected_false_fail": expected_false_fail,
        "minimum_detectable_drop_pts": max(0.0, minimum_drop),
        "samples": samples,
        "label": LABEL_NOT_AA_INDEX,
    }


def aa_calibration(
    run_a_dir: Path,
    run_b_dir: Path,
    suite_a: Path | None = None,
    suite_b: Path | None = None,
    manifest_a: Path | None = None,
    manifest_b: Path | None = None,
    samples: int = 2000,
    seed: int = 0,
) -> dict:
    """Measure same-config per-task flips and the implied accuracy null."""
    meta_a = load_run_metadata(run_a_dir, manifest_a)
    meta_b = load_run_metadata(run_b_dir, manifest_b)
    rows_a, errors_a = load_suite(_manifest_path(run_a_dir, meta_a, suite_a), meta_a)
    rows_b, errors_b = load_suite(_manifest_path(run_b_dir, meta_b, suite_b), meta_b)
    errors = errors_a + errors_b
    per_c: dict[str, dict] = {}
    for concurrency in CONCURRENCIES:
        try:
            first = suite_stats(rows_a, concurrency)
            second = suite_stats(rows_b, concurrency)
        except MissingInput as exc:
            per_c[str(concurrency)] = {
                "status": "NOT-COMPARABLE",
                "reason": str(exc),
                "label": LABEL_NOT_AA_INDEX,
            }
            continue
        keys = sorted(
            set(first["correct_by_key"]) & set(second["correct_by_key"]), key=str
        )
        if not keys:
            per_c[str(concurrency)] = {
                "status": "NOT-COMPARABLE",
                "reason": "no paired suite tasks",
                "label": LABEL_NOT_AA_INDEX,
            }
            continue
        flips = sum(
            first["correct_by_key"][key] != second["correct_by_key"][key]
            for key in keys
        )
        flip_rate = flips / len(keys)
        null = aa_null_distribution(flip_rate, len(keys), samples, seed)
        per_c[str(concurrency)] = {
            "status": "MEASURED",
            "pairs": len(keys),
            "flips": flips,
            "flip_rate": flip_rate,
            "mean_signed_delta": null["mean_signed_delta"],
            "signed_delta_p2_5": null["signed_delta_p2_5"],
            "signed_delta_p50": null["signed_delta_p50"],
            "signed_delta_p97_5": null["signed_delta_p97_5"],
            "mean_abs_delta": null["mean_abs_delta"],
            "p95_abs_delta": null["p95_abs_delta"],
            "se": null["se"],
            "margin_pts": null["margin_pts"],
            "expected_false_fail": null["expected_false_fail"],
            "minimum_detectable_drop_pts": null["minimum_detectable_drop_pts"],
            "source_concurrency": concurrency,
            "label": LABEL_NOT_AA_INDEX,
        }
    for concurrency in CONCURRENCIES:
        key = str(concurrency)
        entry = per_c.get(key)
        if entry is not None and entry.get("status") == "MEASURED":
            continue
        for source in CONCURRENCIES:
            other = per_c.get(str(source))
            if source == concurrency or not other:
                continue
            if other.get("status") == "MEASURED":
                carried = dict(other)
                carried["label"] = f"{LABEL_NOT_AA_INDEX} (A/A measured at c={source})"
                carried["source_concurrency"] = source
                carried["applied_at_concurrency"] = concurrency
                per_c[key] = carried
                break
    return {
        "schema_version": 1,
        "kind": "aa-aa-calibration",
        "run_a": str(run_a_dir),
        "run_b": str(run_b_dir),
        "per_concurrency": per_c,
        "margin_label": "A/A-calibrated margin = max(2 pts, p95 |delta|)",
        "label": LABEL_NOT_AA_INDEX,
        "errors": errors,
    }


def _workload_vectors(
    cells: dict[str, dict] | None,
    replay: dict | None,
) -> dict[str, dict] | None:
    vectors: dict[str, dict] = {}
    if cells is not None:
        for workload in SWEEP_WORKLOADS:
            cell = cells.get(workload)
            if cell is None:
                return None
            vectors[workload] = {
                "speed": cell["speeds"],
                "output": cell["request_outputs"],
                "duration": cell["request_durations"],
                "ids": cell["request_ids"],
                "wall": cell["wall_clock_s"],
            }
    if replay is not None:
        vectors["agentic"] = {
            "speed": replay["speeds"],
            "output": [
                item["answered_output_tokens"] for item in replay["session_stats"]
            ],
            "duration": [item["answering_time_s"] for item in replay["session_stats"]],
            "ids": replay["session_ids"],
            "wall": replay.get("run_wall_clock_s"),
        }
    if set(vectors) != set(WORKLOADS):
        return None
    return vectors


def _pairs_are_aligned(candidate: dict[str, dict], baseline: dict[str, dict]) -> bool:
    for workload in WORKLOADS:
        cand_ids = candidate[workload]["ids"]
        base_ids = baseline[workload]["ids"]
        if (
            not cand_ids
            or not base_ids
            or any(value is None for value in cand_ids)
            or any(value is None for value in base_ids)
            or set(cand_ids) != set(base_ids)
        ):
            return False
    return True


def _index_by_id(vectors: dict, workload: str) -> dict:
    data = vectors[workload]
    return {
        request_id: (speed, output, duration)
        for request_id, speed, output, duration in zip(
            data["ids"], data["speed"], data["output"], data["duration"]
        )
    }


def bootstrap_primary(
    reference: dict,
    candidate_cells: dict[str, dict] | None,
    candidate_replay: dict | None,
    baseline_cells: dict[str, dict] | None,
    baseline_replay: dict | None,
    r_candidate: float,
    candidate_node_usd_per_hour: float | None,
    baseline_node_usd_per_hour: float | None,
    samples: int,
    seed: int,
    token_class_pairs: dict[str, list[tuple[int, int]]] | None = None,
) -> dict:
    candidate = _workload_vectors(candidate_cells, candidate_replay)
    baseline = _workload_vectors(baseline_cells, baseline_replay)
    if candidate is None or baseline is None:
        return {
            "status": "NOT-COMPARABLE",
            "reason": "one or more workloads missing",
        }
    for workload in WORKLOADS:
        if not candidate[workload]["wall"] or not baseline[workload]["wall"]:
            return {
                "status": "NOT-COMPARABLE",
                "reason": f"missing wall clock for {workload}",
            }
    paired = _pairs_are_aligned(candidate, baseline)
    if paired:
        candidate_by_id = {
            workload: _index_by_id(candidate, workload) for workload in WORKLOADS
        }
        baseline_by_id = {
            workload: _index_by_id(baseline, workload) for workload in WORKLOADS
        }
    rng = random.Random(seed)
    token_weights = _class_weights(token_class_pairs or {})
    time_deltas: list[float] = []
    self_deltas: list[float] = []
    for _ in range(samples):
        if token_weights:
            ratios = _sample_class_ratios(token_class_pairs or {}, token_weights, rng)
            r_sample = (
                sum(token_weights[name] * ratios[name] for name in token_weights)
                if ratios is not None
                else r_candidate
            )
        else:
            r_sample = r_candidate
        cand_medians = []
        base_medians = []
        cand_aggregates = []
        base_aggregates = []
        for workload in WORKLOADS:
            if paired:
                ids = sorted(candidate_by_id[workload], key=str)
                picked = [ids[rng.randrange(len(ids))] for _ in ids]
                cand_sample = [candidate_by_id[workload][key] for key in picked]
                base_sample = [baseline_by_id[workload][key] for key in picked]
            else:
                cand_data = candidate[workload]
                base_data = baseline[workload]
                cand_idx = [
                    rng.randrange(len(cand_data["speed"])) for _ in cand_data["speed"]
                ]
                base_idx = [
                    rng.randrange(len(base_data["speed"])) for _ in base_data["speed"]
                ]
                cand_sample = list(
                    zip(
                        [cand_data["speed"][i] for i in cand_idx],
                        [cand_data["output"][i] for i in cand_idx],
                        [cand_data["duration"][i] for i in cand_idx],
                    )
                )
                base_sample = list(
                    zip(
                        [base_data["speed"][i] for i in base_idx],
                        [base_data["output"][i] for i in base_idx],
                        [base_data["duration"][i] for i in base_idx],
                    )
                )
            cand_medians.append(statistics.median([item[0] for item in cand_sample]))
            base_medians.append(statistics.median([item[0] for item in base_sample]))
            cand_out = sum(item[1] for item in cand_sample)
            base_out = sum(item[1] for item in base_sample)
            cand_aggregates.append(cand_out / candidate[workload]["wall"])
            base_aggregates.append(base_out / baseline[workload]["wall"])
        cand_speed = statistics.mean(cand_medians)
        base_speed = statistics.mean(base_medians)
        cand_x = harmonic_mean(cand_aggregates)
        base_x = harmonic_mean(base_aggregates)
        if cand_speed <= 0 or base_speed <= 0 or not cand_x or not base_x:
            return {
                "status": "NOT-COMPARABLE",
                "reason": "a sampled workload had zero speed",
            }
        cand_time = reference_time_per_task(reference, r_sample, cand_speed)
        base_time = reference_time_per_task(reference, 1.0, base_speed)
        cand_self = self_hosted_cost(
            reference,
            r_sample,
            cand_x,
            candidate_node_usd_per_hour or 0.0,
        )
        base_self = self_hosted_cost(
            reference, 1.0, base_x, baseline_node_usd_per_hour or 0.0
        )
        time_deltas.append(cand_time - base_time)
        self_deltas.append(cand_self - base_self)
    return {
        "status": "MEASURED",
        "paired": paired,
        "r_joint": bool(token_weights),
        "aggregate_basis": "run wall clock",
        "time_delta_s": {
            "value": statistics.median(time_deltas),
            "ci_low": percentile(time_deltas, 2.5),
            "ci_high": percentile(time_deltas, 97.5),
            "label": (
                "bootstrap over per-request speeds, wall-clock throughput "
                "and token ratio"
            ),
        },
        "self_hosted_delta_usd": {
            "value": statistics.median(self_deltas),
            "ci_low": percentile(self_deltas, 2.5),
            "ci_high": percentile(self_deltas, 97.5),
            "label": (
                "bootstrap over per-request speeds, wall-clock throughput, "
                "token ratio and node price"
            ),
        },
    }


def metric(value, label: str, status: str = "MEASURED", **extra) -> dict:
    data = {"value": value, "label": label, "status": status}
    data.update(extra)
    return data


def not_comparable(reason: str, label: str) -> dict:
    return {
        "value": None,
        "label": label,
        "status": "NOT-COMPARABLE",
        "reason": reason,
    }


def no_data(reason: str, label: str) -> dict:
    """A value with no measured input; never labelled MEASURED."""
    return {
        "value": None,
        "label": label,
        "status": "NO-DATA",
        "reason": reason,
    }


def score_run(
    run_dir: Path,
    reference: dict,
    r_info: dict | None = None,
    reference_path: Path | None = None,
    sweep_override: Path | None = None,
    replay_override: Path | None = None,
    suite_override: Path | None = None,
    manifest_override: Path | None = None,
    node_override: float | None = None,
    samples: int = 2000,
    seed: int = 0,
    r_by_c: dict[int, dict] | None = None,
) -> dict:
    r_info = r_info or {
        "value": 1.0,
        "ci_low": 1.0,
        "ci_high": 1.0,
        "flag": False,
        "status": "MEASURED",
        "label": LABEL_RATIO,
        "basis": "no baseline",
    }
    manifest = load_run_metadata(run_dir, manifest_override)
    sweep_dir = sweep_override or run_dir / "sweep"
    replay_dir = replay_override or run_dir / "replay"
    suite_path = _manifest_path(run_dir, manifest, suite_override)
    sweep, sweep_errors = load_sweep(sweep_dir)
    replay, replay_errors = load_replay(replay_dir)
    suite_rows, suite_errors = load_suite(suite_path, manifest)
    node_usd_per_hour = (
        node_override
        if node_override is not None
        else manifest.get("node_usd_per_hour")
    )
    if isinstance(node_usd_per_hour, (int, float)) and node_usd_per_hour > 0:
        node_value = float(node_usd_per_hour)
    else:
        node_value = None
    errors = sweep_errors + replay_errors + suite_errors
    per_c: dict[str, dict] = {}
    for concurrency in CONCURRENCIES:
        current_r = (r_by_c or {}).get(concurrency, r_info)
        r_value = (
            float(current_r["value"]) if current_r.get("value") is not None else None
        )
        cells = sweep.get(concurrency)
        session_stats = replay.get(concurrency)
        suite = None
        suite_error = None
        if suite_errors:
            suite_error = "; ".join(suite_errors)
        else:
            try:
                suite = suite_stats(suite_rows, concurrency)
            except MissingInput as exc:
                suite_error = str(exc)
        workload_speeds: dict[str, float] = {}
        speed_statuses: dict[str, str] = {}
        invalid_speeds: list[str] = []
        if cells is not None:
            for workload in SWEEP_WORKLOADS:
                cell = cells.get(workload)
                if cell is None:
                    continue
                speed_status = cell.get("speed_status", "MEASURED")
                speed_statuses[workload] = speed_status
                if speed_status != "MEASURED":
                    invalid_speeds.append(f"{workload}@{concurrency}: {speed_status}")
                else:
                    workload_speeds[workload] = cell["median_speed_tok_s"]
        if session_stats is not None:
            speed_status = session_stats.get("speed_status", "MEASURED")
            speed_statuses["agentic"] = speed_status
            if speed_status != "MEASURED":
                invalid_speeds.append(f"agentic@{concurrency}: {speed_status}")
            else:
                workload_speeds["agentic"] = session_stats["median_speed_tok_s"]
        if invalid_speeds:
            time_metric = no_data("; ".join(invalid_speeds), LABEL_TIME)
            s_ours = None
        elif r_value is None:
            time_metric = no_data("r is unavailable", LABEL_TIME)
            s_ours = None
        elif set(workload_speeds) == set(WORKLOADS):
            s_ours = statistics.mean(workload_speeds.values())
            time_metric = metric(
                reference_time_per_task(reference, r_value, s_ours),
                LABEL_TIME,
                formula="sum_i w_i * OutTok_i * r / S_ours",
                r=r_value,
                s_ours_tok_s=s_ours,
                workload_speeds_tok_s=workload_speeds,
                source="reference profile + sweep + closed-loop replay",
                token_ratio_label=current_r.get("label", LABEL_RATIO),
                token_ratio_source_concurrency=current_r.get("source_concurrency"),
            )
        else:
            missing = sorted(set(WORKLOADS) - set(workload_speeds))
            time_metric = no_data(
                f"missing workload speeds: {','.join(missing)}", LABEL_TIME
            )
            s_ours = None
        # The API-price formula uses AA's published per-eval cost and the token
        # ratio r, not suite rows at this concurrency; a suite measured at one
        # concurrency (the session runs it at c=10 only) still supplies r. Only
        # a run with no suite token data at all leaves this NO-DATA.
        if (
            r_value is not None
            and current_r.get("status") == "MEASURED"
            and (suite is not None or suite_rows)
        ):
            try:
                api_cost, api_basis, api_label = reference_api_cost(reference, r_value)
                api_metric = metric(
                    api_cost,
                    api_label,
                    basis=api_basis,
                    r=r_value,
                    r_label=current_r.get("label", LABEL_RATIO),
                    source_concurrency=current_r.get("source_concurrency"),
                    cache_hit_rate_aa=_leaf(reference["cache_hit_rate"], "value"),
                    cache_hit_rate_ours=(
                        session_stats.get("measured_cache_hit_fraction")
                        if session_stats
                        else None
                    ),
                )
            except MissingInput as exc:
                api_metric = no_data(str(exc), LABEL_API_COST)
        elif not suite_rows:
            api_metric = no_data("no suite token data for r", LABEL_API_COST)
        else:
            api_metric = no_data("r is unavailable", LABEL_API_COST)
        aggregates = {}
        if cells is not None:
            for workload in SWEEP_WORKLOADS:
                if workload in cells:
                    aggregates[workload] = cells[workload]["aggregate_speed_tok_s"]
        if session_stats is not None:
            aggregates["agentic"] = session_stats["aggregate_speed_tok_s"]
        if invalid_speeds:
            self_metric = no_data("; ".join(invalid_speeds), LABEL_SELF_HOSTED)
        elif (
            set(aggregates) == set(WORKLOADS)
            and all(value and value > 0 for value in aggregates.values())
            and node_value is not None
            and r_value is not None
        ):
            x_ours = harmonic_mean([aggregates[workload] for workload in WORKLOADS])
            self_metric = metric(
                self_hosted_cost(reference, r_value, x_ours, node_value),
                LABEL_SELF_HOSTED,
                formula="sum_i w_i * OutTok_i * r * node$/s / X_ours",
                r=r_value,
                x_ours_tok_s=x_ours,
                workload_aggregate_tok_s=aggregates,
                node_usd_per_hour=node_value,
            )
        else:
            self_metric = no_data(
                "missing aggregate throughput or node_usd_per_hour",
                LABEL_SELF_HOSTED,
            )
        if suite is None:
            accuracy_metric = no_data(
                suite_error or "suite rows unavailable", LABEL_ACCURACY
            )
        else:
            accuracy_metric = metric(
                suite["macro_accuracy"],
                LABEL_ACCURACY,
                workloads=suite["workloads"],
                wall_per_task_s={
                    "value": suite["wall_per_task_s"],
                    "label": LABEL_NOT_AA_INDEX,
                },
                cap_hits=suite["cap_hits"],
                cap_hit_rate=suite["cap_hit_rate"],
                note=(
                    "suite macro accuracy over equal-weight workloads, not an "
                    "Index-style weighted aggregate; correct=True; wrong, "
                    "never-dispatched and deadline-truncated count as wrong"
                ),
            )
        requests = 0
        endpoint_failures = 0
        client_invalid = 0
        if cells is not None:
            for workload in SWEEP_WORKLOADS:
                cell = cells.get(workload)
                if cell is not None:
                    requests += cell["requests"]
                    endpoint_failures += cell["endpoint_failures"]
                    client_invalid += cell["client_invalid"]
        if session_stats is not None:
            requests += session_stats["sessions"]
            endpoint_failures += session_stats["endpoint_failures"]
            client_invalid += session_stats["client_invalid"]
        if requests > 0 and cells is not None and session_stats is not None:
            error_metric = metric(
                endpoint_failures / requests,
                LABEL_ERROR,
                requests=requests,
                endpoint_failures=endpoint_failures,
                client_invalid=client_invalid,
                client_invalid_rate=client_invalid / requests,
                note="agentic session counts as one request",
            )
        else:
            error_metric = no_data("missing sweep or replay error data", LABEL_ERROR)
        diagnostics = {
            "workloads": {
                workload: {
                    "median_speed_tok_s": workload_speeds.get(workload),
                    "aggregate_speed_tok_s": aggregates.get(workload),
                    "speed_status": speed_statuses.get(workload, "NO-DATA"),
                    "source": (
                        "sweep" if workload in SWEEP_WORKLOADS else "closed-loop replay"
                    ),
                }
                for workload in WORKLOADS
            },
            "sweep": {
                workload: {
                    "requests": cells[workload]["requests"],
                    "ttft_ms_p50": cells[workload]["ttft_ms_p50"],
                    "ttft_ms_p90": cells[workload]["ttft_ms_p90"],
                    "itl_ms_p50": cells[workload]["itl_ms_p50"],
                    "itl_ms_p90": cells[workload]["itl_ms_p90"],
                }
                for workload in SWEEP_WORKLOADS
                if cells is not None and workload in cells
            },
            "replay": (
                {
                    "sessions": session_stats["sessions"],
                    "measured_cache_hit_fraction": session_stats[
                        "measured_cache_hit_fraction"
                    ],
                }
                if session_stats
                else None
            ),
            "suite_wall_per_task_s": (
                suite["wall_per_task_s"] if suite is not None else None
            ),
            "suite_wall_per_task_s_label": LABEL_NOT_AA_INDEX,
            "suite_cap_hit_rate": suite["cap_hit_rate"] if suite else None,
            "suite_cap_hit_rate_label": LABEL_NOT_AA_INDEX,
            "gpu_util": manifest.get("gpu_util"),
            "five_day_caveat": FIVE_DAY_CAVEAT,
        }
        statuses = [
            time_metric["status"],
            api_metric["status"],
            self_metric["status"],
            accuracy_metric["status"],
            error_metric["status"],
        ]
        if all(status == "MEASURED" for status in statuses):
            status = "MEASURED"
        elif time_metric["status"] == "NO-DATA":
            status = "NO-DATA"
        elif time_metric["status"] != "MEASURED":
            status = "NOT-COMPARABLE"
        else:
            status = "PARTIAL"
        per_c[str(concurrency)] = {
            "status": status,
            "r": current_r,
            "primary": {
                "time_per_index_task_s": time_metric,
                "cost_per_index_task_usd": {
                    "api_price": api_metric,
                    "self_hosted": self_metric,
                },
            },
            "constraints": {
                "accuracy": accuracy_metric,
                "error_rate": error_metric,
            },
            "diagnostics": diagnostics,
        }
    return {
        "schema_version": 1,
        "kind": "aa-scorecard",
        "run": {
            "run_dir": str(run_dir),
            "manifest": manifest,
            "node_usd_per_hour": node_value,
            "r": r_info,
        },
        "reference": {
            "path": str(reference_path or DEFAULT_REFERENCE),
            "model": _leaf(reference["model"], "value"),
            "index_version": _leaf(reference["index_version"], "value"),
            "output_speed_tok_s": _leaf(
                reference["reference"]["output_speed_tok_s"], "value"
            ),
            "time_per_task_s": _leaf(
                reference["reference"]["time_per_task_s"], "value"
            ),
            "cost_per_task_usd": _leaf(
                reference["reference"]["cost_per_task_usd"], "value"
            ),
            "cache_hit_rate": _leaf(reference["cache_hit_rate"], "value"),
        },
        "caveats": [
            FIVE_DAY_CAVEAT,
            "AA concurrency is unpublished; c=1 and c=10 are ours.",
            (
                "API-price cost is AA's token profile and prices, not our serving "
                "cost; self-hosted cost is ours."
            ),
            "Accuracy is our suite, not the AA Intelligence Index.",
        ],
        "errors": errors,
        "per_concurrency": per_c,
    }


def _fmt(value, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def render_scorecard_markdown(scorecard: dict) -> str:
    lines = [
        "# AA-shaped scorecard: time and cost per Intelligence Index task",
        "",
        (
            f"Reference profile: `{scorecard['reference']['path']}` "
            f"({scorecard['reference']['model']}, Index "
            f"{scorecard['reference']['index_version']})."
        ),
        "",
        f"**Caveat:** {FIVE_DAY_CAVEAT}",
        "",
        (
            "Suite-derived numbers are labelled NOT-AA-INDEX: they are a paired "
            "serving-regression guard, not an AA Intelligence Index score and "
            "not convertible to one."
        ),
        "",
    ]
    for concurrency in sorted(scorecard["per_concurrency"], key=int):
        block = scorecard["per_concurrency"][concurrency]
        lines.append(f"## c={concurrency} (status: {block['status']})")
        lines.append("")
        lines.append("### PRIMARY")
        lines.append("")
        lines.append("| metric | value | label |")
        lines.append("| --- | ---: | --- |")
        primary = block["primary"]
        time_metric = primary["time_per_index_task_s"]
        lines.append(
            f"| Time per Index task (s) | {_fmt(time_metric['value'])} | "
            f"{time_metric['label']} |"
        )
        for name, key in (
            ("Cost per Index task, API price ($)", "api_price"),
            ("Cost per Index task, self-hosted ($)", "self_hosted"),
        ):
            metric_data = primary["cost_per_index_task_usd"][key]
            lines.append(
                f"| {name} | {_fmt(metric_data['value'], 9)} | {metric_data['label']} |"
            )
        lines.append("")
        lines.append("### CONSTRAINTS")
        lines.append("")
        lines.append("| constraint | value | label |")
        lines.append("| --- | ---: | --- |")
        accuracy = block["constraints"]["accuracy"]
        error = block["constraints"]["error_rate"]
        lines.append(
            f"| Accuracy (macro) | {_fmt(accuracy['value'], 4)} | {accuracy['label']} |"
        )
        lines.append(
            f"| Endpoint error rate | {_fmt(error['value'], 4)} | {error['label']} |"
        )
        lines.append("")
        lines.append("### DIAGNOSTICS")
        lines.append("")
        lines.append("| workload | median speed (tok/s) | aggregate (tok/s) |")
        lines.append("| --- | ---: | ---: |")
        for workload in WORKLOADS:
            item = block["diagnostics"]["workloads"][workload]
            lines.append(
                f"| {workload} | {_fmt(item['median_speed_tok_s'])} | "
                f"{_fmt(item['aggregate_speed_tok_s'])} |"
            )
        lines.append("")
        lines.append(f"5-day caveat: {FIVE_DAY_CAVEAT}")
        lines.append("")
    return "\n".join(lines) + "\n"


def _gate(status: str, reason: str | None = None, **extra) -> dict:
    data = {"status": status}
    if reason:
        data["reason"] = reason
    data.update(extra)
    return data


def _accuracy_margin(
    concurrency: int,
    accuracy_source: int | None,
    accuracy: dict | None,
    aa_calibration_data: dict | None,
    aa_flip_rate: float | None,
    aa_pairs: int | None,
    samples: int,
    seed: int,
) -> tuple[float, str, str | None, float | None, float | None, float | None]:
    """Return (margin, label, problem, expected false-fail, assumed d, mdd)."""
    margin = 0.02
    label = "margin uncalibrated (no A/A)"
    problem = None
    expected = None
    assumed = None
    minimum_drop = None
    pairs = (
        accuracy["pairs"]
        if accuracy is not None and accuracy.get("status") == "MEASURED"
        else 0
    )
    if aa_calibration_data is not None:
        per_c = aa_calibration_data.get("per_concurrency", {})
        calibrated = per_c.get(str(concurrency)) or {}
        if calibrated.get("status") not in (None, "MEASURED"):
            calibrated = {}
        if not calibrated and accuracy_source not in (None, concurrency):
            calibrated = per_c.get(str(accuracy_source)) or {}
        if not calibrated:
            calibrated = aa_calibration_data
        margin_value = calibrated.get("margin_pts")
        flip = calibrated.get("flip_rate")
        cal_pairs = calibrated.get("pairs")
        if margin_value is None and flip is not None and cal_pairs:
            null = aa_null_distribution(flip, cal_pairs, samples, seed)
            margin_value = null.get("margin_pts")
            minimum_drop = null.get("minimum_detectable_drop_pts")
            expected = null.get("expected_false_fail")
        if margin_value is None and calibrated.get("p95_abs_delta") is not None:
            margin_value = calibrated["p95_abs_delta"]
        if margin_value is None:
            problem = "A/A calibration has no usable margin"
        else:
            margin = max(0.02, float(margin_value))
            if minimum_drop is None:
                minimum_drop = calibrated.get("minimum_detectable_drop_pts")
            if expected is None:
                expected = calibrated.get("expected_false_fail")
            label = f"A/A-calibrated margin {margin * 100:.2f} pts"
            if minimum_drop is not None:
                label += (
                    f"; min detectable drop at 80% power {minimum_drop * 100:.2f} pts"
                )
    elif aa_flip_rate is not None:
        null = aa_null_distribution(aa_flip_rate, aa_pairs or pairs, samples, seed)
        if null.get("status") == "MEASURED":
            margin = null["margin_pts"]
            minimum_drop = null["minimum_detectable_drop_pts"]
            expected = null["expected_false_fail"]
            label = (
                f"A/A-calibrated margin {margin * 100:.2f} pts; "
                f"min detectable drop at 80% power "
                f"{minimum_drop * 100:.2f} pts "
                f"(flip rate {aa_flip_rate:.4f})"
            )
        else:
            problem = null.get("reason")
    else:
        assumed = DEFAULT_ASSUMED_FLIP_RATE
        if pairs:
            se = math.sqrt(assumed / pairs)
            expected = _normal_cdf(Z_GATE - margin / se)
            label = (
                "margin uncalibrated (no A/A); expected A/A false-fail "
                f"{expected:.0%} at assumed d={assumed:.0%}, n={pairs}"
            )
            minimum_drop = max(0.0, (Z_95 + Z_80) * se)
    return margin, label, problem, expected, assumed, minimum_drop


def compare_runs(
    candidate_dir: Path,
    baseline_dir: Path,
    reference: dict,
    reference_path: Path | None = None,
    samples: int = 2000,
    seed: int = 0,
    node_candidate: float | None = None,
    node_baseline: float | None = None,
    sweep_candidate: Path | None = None,
    replay_candidate: Path | None = None,
    suite_candidate: Path | None = None,
    manifest_candidate: Path | None = None,
    sweep_baseline: Path | None = None,
    replay_baseline: Path | None = None,
    suite_baseline: Path | None = None,
    manifest_baseline: Path | None = None,
    aa_calibration_data: dict | None = None,
    aa_flip_rate: float | None = None,
    aa_pairs: int | None = None,
) -> dict:
    cand_manifest = load_run_metadata(candidate_dir, manifest_candidate)
    base_manifest = load_run_metadata(baseline_dir, manifest_baseline)
    cand_suite_rows, cand_suite_errors = load_suite(
        _manifest_path(candidate_dir, cand_manifest, suite_candidate),
        cand_manifest,
    )
    base_suite_rows, base_suite_errors = load_suite(
        _manifest_path(baseline_dir, base_manifest, suite_baseline),
        base_manifest,
    )
    metadata_keys = (
        "reference_profile",
        "model",
        "model_revision",
        "sampling_profile",
        "suite_hash",
    )
    conditional_keys = ("dataset_hashes", "task_subset_hash")
    metadata_problems = []
    task_set_problems = []
    for key in metadata_keys:
        if cand_manifest.get(key) is None or base_manifest.get(key) is None:
            metadata_problems.append(f"{key} missing")
        elif cand_manifest.get(key) != base_manifest.get(key):
            metadata_problems.append(f"{key} differs")
    for key in conditional_keys:
        cand_value = cand_manifest.get(key)
        base_value = base_manifest.get(key)
        if cand_value is None and base_value is None:
            continue
        if cand_value is None or base_value is None:
            task_set_problems.append(f"{key} missing")
        elif cand_value != base_value:
            task_set_problems.append(f"{key} differs")
    if cand_suite_errors or base_suite_errors:
        metadata_problems.extend(cand_suite_errors + base_suite_errors)
    cand_sweep, cand_sweep_errors = load_sweep(
        sweep_candidate or candidate_dir / "sweep"
    )
    base_sweep, base_sweep_errors = load_sweep(sweep_baseline or baseline_dir / "sweep")
    cand_replay, cand_replay_errors = load_replay(
        replay_candidate or candidate_dir / "replay"
    )
    base_replay, base_replay_errors = load_replay(
        replay_baseline or baseline_dir / "replay"
    )
    r_info = {
        "value": 1.0,
        "ci_low": 1.0,
        "ci_high": 1.0,
        "flag": False,
        "status": "MEASURED",
        "label": LABEL_RATIO,
        "basis": "no baseline",
    }
    r_by_c: dict[int, dict] = {}
    token_class_pairs_by_c: dict[int, dict[str, list[tuple[int, int]]]] = {}
    if not metadata_problems:
        for concurrency in CONCURRENCIES:
            cand_rows = {}
            base_rows = {}
            cand_all = []
            base_all = []
            for row in cand_suite_rows:
                if int(row["c"]) != concurrency:
                    continue
                cand_all.append(row)
                key = (row["workload"], row["task_id"], row["repeat"])
                cand_rows[key] = row
            for row in base_suite_rows:
                if int(row["c"]) != concurrency:
                    continue
                base_all.append(row)
                key = (row["workload"], row["task_id"], row["repeat"])
                base_rows[key] = row
            class_pairs: dict[str, list[tuple[int, int]]] = {}
            class_stats: dict[str, dict] = {}
            for name, workloads in CLASS_WORKLOADS.items():
                pairs, counts = suite_token_pairs(cand_rows, base_rows, workloads)
                class_pairs[name] = pairs
                class_stats[name] = counts
            agentic_stats = {
                "paired_sessions": 0,
                "excluded_sessions": 0,
                "capped_sessions": 0,
                "paired_turns": 0,
                "cap_hit_excluded_turns": 0,
            }
            cand_natural = (cand_replay.get(concurrency) or {}).get(
                "natural_length", False
            )
            base_natural = (base_replay.get(concurrency) or {}).get(
                "natural_length", False
            )
            if cand_natural and base_natural:
                agentic_pairs, agentic_stats = class_a_pairs(
                    cand_replay[concurrency]["token_sessions"],
                    base_replay[concurrency]["token_sessions"],
                )
                class_pairs["A"] = class_pairs["A"] + agentic_pairs
            token_class_pairs_by_c[concurrency] = class_pairs
            ratio = bootstrap_class_ratio(class_pairs, samples, seed)
            cand_with_output = [
                row for row in cand_all if row.get("completion_tokens") is not None
            ]
            base_with_output = [
                row for row in base_all if row.get("completion_tokens") is not None
            ]
            ratio.update(
                cap_hit_rate_candidate=(
                    sum(_row_cap_hit(row) for row in cand_with_output)
                    / len(cand_with_output)
                    if cand_with_output
                    else None
                ),
                cap_hit_rate_baseline=(
                    sum(_row_cap_hit(row) for row in base_with_output)
                    / len(base_with_output)
                    if base_with_output
                    else None
                ),
                cap_hit_excluded_pairs=sum(
                    counts["cap_hit_excluded_pairs"] for counts in class_stats.values()
                ),
                excluded_pairs=sum(
                    counts["excluded_pairs"] for counts in class_stats.values()
                ),
                paired_tasks=sum(
                    counts["paired_tasks"] for counts in class_stats.values()
                ),
                agentic_paired_sessions=agentic_stats["paired_sessions"],
                agentic_excluded_sessions=agentic_stats["excluded_sessions"],
                agentic_capped_sessions=agentic_stats["capped_sessions"],
                agentic_paired_turns=agentic_stats["paired_turns"],
                agentic_cap_hit_excluded_turns=agentic_stats["cap_hit_excluded_turns"],
                natural_length_arms=cand_natural and base_natural,
                cap_hit_limit=CAP_HIT_LIMIT,
                source_concurrency=concurrency,
            )
            r_by_c[concurrency] = ratio
        # The token ratio does not depend on the suite concurrency. If the
        # suite ran at only one level, use that level's measured ratio for the
        # other and record which level it came from.
        for concurrency in CONCURRENCIES:
            ratio = r_by_c.get(concurrency)
            if ratio is None or ratio["status"] == "MEASURED":
                continue
            for source in CONCURRENCIES:
                other = r_by_c.get(source)
                if source == concurrency or not other:
                    continue
                if other["status"] == "MEASURED":
                    fallback = dict(other)
                    fallback["label"] = f"{other['label']} (r measured at c={source})"
                    fallback["source_concurrency"] = source
                    fallback["applied_at_concurrency"] = concurrency
                    r_by_c[concurrency] = fallback
                    token_class_pairs_by_c[concurrency] = token_class_pairs_by_c.get(
                        source, {}
                    )
                    break
        # Accuracy is a property of the serving numerics, not the load level.
        # Measure it at every concurrency that has suite rows; the per-c loop
        # carries a measured result to a level that has none.
        accuracy_by_c: dict[int, dict] = {}
        suite_by_c: dict[int, tuple[dict, dict]] = {}
        accuracy_reason = "suite has no rows at any concurrency"
        saw_suite = False
        for concurrency in CONCURRENCIES:
            try:
                first = suite_stats(cand_suite_rows, concurrency)
                second = suite_stats(base_suite_rows, concurrency)
            except MissingInput:
                continue
            saw_suite = True
            suite_by_c[concurrency] = (first, second)
            paired_accuracy = bootstrap_accuracy_delta(
                first["correct_by_key"],
                second["correct_by_key"],
                samples,
                seed,
            )
            if paired_accuracy["status"] == "MEASURED":
                accuracy_by_c[concurrency] = paired_accuracy
        if saw_suite and not accuracy_by_c:
            accuracy_reason = "no paired suite accuracy at any concurrency"
        r_info = r_by_c.get(1, r_info)
    candidate = score_run(
        candidate_dir,
        reference,
        r_info=r_info,
        reference_path=reference_path,
        sweep_override=sweep_candidate,
        replay_override=replay_candidate,
        suite_override=suite_candidate,
        manifest_override=manifest_candidate,
        node_override=node_candidate,
        samples=samples,
        seed=seed,
        r_by_c=r_by_c,
    )
    baseline = score_run(
        baseline_dir,
        reference,
        reference_path=reference_path,
        sweep_override=sweep_baseline,
        replay_override=replay_baseline,
        suite_override=suite_baseline,
        manifest_override=manifest_baseline,
        node_override=node_baseline,
        samples=samples,
        seed=seed,
    )
    comparison = {
        "schema_version": 1,
        "kind": "aa-scorecard-compare",
        "candidate": {"run_dir": str(candidate_dir), "manifest": cand_manifest},
        "baseline": {"run_dir": str(baseline_dir), "manifest": base_manifest},
        "metadata_gate": _gate(
            "PASS" if not metadata_problems else "FAIL",
            ",".join(metadata_problems) or None,
        ),
        "task_set_gate": _gate(
            "PASS" if not task_set_problems else "FAIL",
            ",".join(task_set_problems) or None,
            label=LABEL_NOT_AA_INDEX,
        ),
        "candidate_scorecard": candidate,
        "baseline_scorecard": baseline,
        "caveats": [FIVE_DAY_CAVEAT],
        "per_concurrency": {},
        "errors": (
            cand_sweep_errors
            + base_sweep_errors
            + cand_replay_errors
            + base_replay_errors
        ),
    }
    for concurrency in CONCURRENCIES:
        gate_results = {"metadata": comparison["metadata_gate"]}
        if task_set_problems:
            gate_results["task_set"] = comparison["task_set_gate"]
        if metadata_problems or task_set_problems:
            reason = "task-set mismatch" if task_set_problems else "metadata mismatch"
            gate_results["accuracy"] = _gate("NOT-COMPARABLE", reason)
            gate_results["error_rate"] = _gate("NOT-COMPARABLE", reason)
            gate_results["token_profile"] = _gate("NOT-COMPARABLE", reason)
            comparison["per_concurrency"][str(concurrency)] = {
                "verdict": (
                    "NOT-COMPARABLE(task-set)"
                    if task_set_problems
                    else "NOT-COMPARABLE"
                ),
                "gates": gate_results,
            }
            continue
        accuracy = accuracy_by_c.get(concurrency)
        accuracy_source = concurrency if accuracy is not None else None
        if accuracy is None:
            for source in CONCURRENCIES:
                if source in accuracy_by_c:
                    accuracy = accuracy_by_c[source]
                    accuracy_source = source
                    break
        accuracy_label = LABEL_NOT_AA_INDEX
        if accuracy_source is not None and accuracy_source != concurrency:
            accuracy_label = (
                f"{LABEL_NOT_AA_INDEX} (accuracy measured at c={accuracy_source})"
            )
        suite_pair = suite_by_c.get(concurrency)
        suite_source = concurrency if suite_pair is not None else None
        if suite_pair is None:
            for source in CONCURRENCIES:
                if source in suite_by_c:
                    suite_pair = suite_by_c[source]
                    suite_source = source
                    break
        (
            margin,
            margin_label,
            margin_problem,
            expected_false_fail,
            assumed_flip_rate,
            minimum_detectable_drop,
        ) = _accuracy_margin(
            concurrency,
            accuracy_source,
            accuracy,
            aa_calibration_data,
            aa_flip_rate,
            aa_pairs,
            samples,
            seed,
        )
        accuracy_extra = {
            "margin": margin,
            "margin_label": margin_label,
            "source_concurrency": accuracy_source,
            "expected_false_fail": expected_false_fail,
            "assumed_flip_rate": assumed_flip_rate,
            "minimum_detectable_drop_pts": minimum_detectable_drop,
            "label": accuracy_label,
        }
        if accuracy is None:
            gate_results["accuracy"] = _gate(
                "NOT-COMPARABLE",
                accuracy_reason,
                **accuracy_extra,
            )
        elif margin_problem is not None:
            gate_results["accuracy"] = _gate(
                "NOT-COMPARABLE",
                margin_problem,
                **accuracy_extra,
            )
        elif accuracy["status"] == "MEASURED":
            passed = accuracy["lower"] >= -margin
            gate_results["accuracy"] = _gate(
                "PASS" if passed else "FAIL",
                None if passed else f"lower bound < -{margin * 100:.2f} pts",
                delta=accuracy["value"],
                lower=accuracy["lower"],
                pairs=accuracy["pairs"],
                **accuracy_extra,
            )
        else:
            gate_results["accuracy"] = _gate(
                "NOT-COMPARABLE",
                accuracy.get("reason"),
                **accuracy_extra,
            )
        token_info = r_by_c.get(concurrency, r_info)
        cap_candidate = token_info.get("cap_hit_rate_candidate")
        cap_baseline = token_info.get("cap_hit_rate_baseline")
        cap_problem = (cap_candidate is not None and cap_candidate > CAP_HIT_LIMIT) or (
            cap_baseline is not None and cap_baseline > CAP_HIT_LIMIT
        )
        token_fields = {
            "r": token_info["value"],
            "ci": [token_info["ci_low"], token_info["ci_high"]],
            "classes": token_info.get("classes"),
            "class_weights": token_info.get("weights"),
            "cap_hit_rate_candidate": cap_candidate,
            "cap_hit_rate_baseline": cap_baseline,
            "cap_hit_excluded_pairs": token_info.get("cap_hit_excluded_pairs"),
            "paired_tasks": token_info.get("paired_tasks"),
            "agentic_paired_sessions": token_info.get("agentic_paired_sessions"),
            "agentic_excluded_sessions": token_info.get("agentic_excluded_sessions"),
            "agentic_capped_sessions": token_info.get("agentic_capped_sessions"),
            "agentic_paired_turns": token_info.get("agentic_paired_turns"),
            "agentic_cap_hit_excluded_turns": token_info.get(
                "agentic_cap_hit_excluded_turns"
            ),
            "natural_length_arms": token_info.get("natural_length_arms"),
            "source_concurrency": token_info.get("source_concurrency"),
            "label": token_info.get("label", LABEL_RATIO),
        }
        if token_info["status"] == "MEASURED" and cap_problem:
            gate_results["token_profile"] = _gate(
                "NOT-COMPARABLE",
                "token-ratio: cap-hit > "
                f"{CAP_HIT_LIMIT:.0%} "
                f"(candidate={cap_candidate}, baseline={cap_baseline})",
                **token_fields,
            )
        elif token_info["status"] == "MEASURED":
            gate_results["token_profile"] = _gate(
                "FAIL" if token_info["flag"] else "PASS",
                "TOKEN-PROFILE-CHANGED" if token_info["flag"] else None,
                **token_fields,
            )
        else:
            gate_results["token_profile"] = _gate(
                "NOT-COMPARABLE", token_info.get("reason"), **token_fields
            )
        if suite_pair is None:
            gate_results["suite-failures"] = _gate(
                "NOT-COMPARABLE", accuracy_reason, label=LABEL_NOT_AA_INDEX
            )
        else:
            cand_failures = suite_pair[0]["failure_rate"]
            base_failures = suite_pair[1]["failure_rate"]
            failures_ok = (
                cand_failures is not None
                and base_failures is not None
                and cand_failures <= base_failures + SUITE_FAILURE_TOLERANCE
            )
            failures_label = LABEL_NOT_AA_INDEX
            if suite_source is not None and suite_source != concurrency:
                failures_label = (
                    f"{LABEL_NOT_AA_INDEX} "
                    f"(suite failures measured at c={suite_source})"
                )
            gate_results["suite-failures"] = _gate(
                "PASS" if failures_ok else "FAIL",
                (
                    None
                    if failures_ok
                    else "candidate suite failure rate exceeds baseline + 1 pt"
                ),
                candidate=cand_failures,
                baseline=base_failures,
                tolerance=SUITE_FAILURE_TOLERANCE,
                source_concurrency=suite_source,
                label=failures_label,
            )
        cand_cells = cand_sweep.get(concurrency)
        base_cells = base_sweep.get(concurrency)
        cand_replay_stats = cand_replay.get(concurrency)
        base_replay_stats = base_replay.get(concurrency)
        requests = 0
        cand_endpoint = 0
        base_endpoint = 0
        cand_client = 0
        base_client = 0
        if cand_cells is not None:
            for workload in SWEEP_WORKLOADS:
                cell = cand_cells.get(workload)
                if cell is not None:
                    requests += cell["requests"]
                    cand_endpoint += cell["endpoint_failures"]
                    cand_client += cell["client_invalid"]
        if cand_replay_stats is not None:
            requests += cand_replay_stats["sessions"]
            cand_endpoint += cand_replay_stats["endpoint_failures"]
            cand_client += cand_replay_stats["client_invalid"]
        base_requests = 0
        if base_cells is not None:
            for workload in SWEEP_WORKLOADS:
                cell = base_cells.get(workload)
                if cell is not None:
                    base_requests += cell["requests"]
                    base_endpoint += cell["endpoint_failures"]
                    base_client += cell["client_invalid"]
        if base_replay_stats is not None:
            base_requests += base_replay_stats["sessions"]
            base_endpoint += base_replay_stats["endpoint_failures"]
            base_client += base_replay_stats["client_invalid"]
        if requests and base_requests:
            cand_error = cand_endpoint / requests
            base_error = base_endpoint / base_requests
            error_ok = cand_error <= base_error + 0.005 and cand_error <= 0.01
            gate_results["error_rate"] = _gate(
                "PASS" if error_ok else "FAIL",
                None if error_ok else "error rate gate",
                candidate=cand_error,
                baseline=base_error,
            )
        else:
            cand_error = base_error = None
            gate_results["error_rate"] = _gate(
                "NOT-COMPARABLE", "missing sweep or replay error data"
            )
        if (
            cand_cells is not None
            and base_cells is not None
            and cand_replay_stats is not None
            and base_replay_stats is not None
        ):
            client_ok = cand_client <= base_client
            gate_results["client-failures"] = _gate(
                "PASS" if client_ok else "FAIL",
                (None if client_ok else "candidate client failures exceed baseline"),
                candidate=cand_client,
                baseline=base_client,
                note=(
                    "client-side failures invalidate our speed; AA excludes "
                    "them from its speed denominator"
                ),
            )
        else:
            gate_results["client-failures"] = _gate(
                "NOT-COMPARABLE", "missing sweep or replay client data"
            )
        try:
            primary = bootstrap_primary(
                reference,
                cand_cells,
                cand_replay_stats,
                base_cells,
                base_replay_stats,
                token_info["value"] if token_info["value"] is not None else 1.0,
                candidate["run"]["node_usd_per_hour"],
                baseline["run"]["node_usd_per_hour"],
                samples,
                seed,
                token_class_pairs=token_class_pairs_by_c.get(concurrency),
            )
        except MissingInput as exc:
            primary = {"status": "NOT-COMPARABLE", "reason": str(exc)}
        failed = [
            name for name, gate in gate_results.items() if gate["status"] == "FAIL"
        ]
        nc = [
            name
            for name, gate in gate_results.items()
            if gate["status"] == "NOT-COMPARABLE"
        ]
        token_reason = gate_results["token_profile"].get("reason") or ""
        if failed:
            verdict = f"WORSE(gate:{','.join(failed)})"
        elif nc or primary["status"] != "MEASURED":
            verdict = (
                "NOT-COMPARABLE(token-ratio)"
                if "cap-hit" in token_reason or "token-ratio" in token_reason
                else "NOT-COMPARABLE"
            )
        else:
            time_delta = primary["time_delta_s"]
            self_delta = primary["self_hosted_delta_usd"]
            better = (
                time_delta["ci_high"] is not None
                and self_delta["ci_high"] is not None
                and time_delta["ci_high"] < 0
                and self_delta["ci_high"] < 0
            )
            verdict = "BETTER" if better else "NOT-COMPARABLE"
        comparison["per_concurrency"][str(concurrency)] = {
            "verdict": verdict,
            "gates": gate_results,
            "primary_delta": primary,
            "candidate_error_rate": cand_error,
            "baseline_error_rate": base_error,
        }
    return comparison


def render_compare_markdown(comparison: dict) -> str:
    lines = [
        "# AA-shaped scorecard comparison",
        "",
        f"Candidate: `{comparison['candidate']['run_dir']}`",
        f"Baseline: `{comparison['baseline']['run_dir']}`",
        "",
        f"**Caveat:** {FIVE_DAY_CAVEAT}",
        "",
    ]
    for concurrency in sorted(comparison["per_concurrency"], key=int):
        block = comparison["per_concurrency"][concurrency]
        lines.append(f"## c={concurrency}: {block['verdict']}")
        lines.append("")
        lines.append("| gate | status | detail |")
        lines.append("| --- | --- | --- |")
        for name, gate in block["gates"].items():
            detail = gate.get("reason") or ""
            if name == "accuracy" and "lower" in gate:
                detail = (
                    f"delta={gate['delta']:+.4f}, lower={gate['lower']:+.4f}, "
                    f"{gate.get('margin_label', 'margin uncalibrated (no A/A)')}"
                )
            if name == "token_profile" and "r" in gate:
                detail = f"r={gate['r']}, ci={gate['ci']}"
                if gate.get("cap_hit_rate_candidate") is not None:
                    detail += (
                        f", cap-hit candidate="
                        f"{_fmt(gate['cap_hit_rate_candidate'], 4)}"
                        f" baseline={_fmt(gate.get('cap_hit_rate_baseline'), 4)}"
                        f" excluded_pairs={gate.get('cap_hit_excluded_pairs')}"
                    )
            if name == "error_rate" and "candidate" in gate:
                detail = (
                    f"candidate={gate['candidate']:.4f}, "
                    f"baseline={gate['baseline']:.4f}"
                )
            lines.append(f"| {name} | {gate['status']} | {detail} |")
        token_gate = block["gates"].get("token_profile") or {}
        classes = token_gate.get("classes") or {}
        if classes:
            lines.append("")
            lines.append("### Token ratio by class")
            lines.append("")
            lines.append("| class | r | 95% CI | pairs | weight | status |")
            lines.append("| --- | ---: | --- | ---: | ---: | --- |")
            for name in sorted(classes):
                item = classes[name]
                ci = (
                    f"{_fmt(item['ci_low'])}..{_fmt(item['ci_high'])}"
                    if item.get("ci_low") is not None
                    else "n/a"
                )
                lines.append(
                    f"| {name} | {_fmt(item['r'])} | {ci} | {item['pairs']} | "
                    f"{_fmt(item['weight'], 4)} | {item['status']} |"
                )
        primary = block.get("primary_delta")
        if primary and primary.get("status") == "MEASURED":
            time_delta = primary["time_delta_s"]
            self_delta = primary["self_hosted_delta_usd"]
            lines.append("")
            lines.append(
                f"Delta time: {time_delta['value']:+.3f} s "
                f"(95% CI {time_delta['ci_low']:+.3f}..{time_delta['ci_high']:+.3f})"
            )
            lines.append(
                f"Delta self-hosted cost: {self_delta['value']:+.9f} $ "
                f"(95% CI {self_delta['ci_low']:+.9f}..{self_delta['ci_high']:+.9f})"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    score = sub.add_parser("score")
    score.add_argument("--run-dir", type=Path, required=True)
    score.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    score.add_argument("--out", type=Path, default=None)
    score.add_argument("--sweep-dir", type=Path, default=None)
    score.add_argument("--replay-dir", type=Path, default=None)
    score.add_argument("--suite", type=Path, default=None)
    score.add_argument("--manifest", type=Path, default=None)
    score.add_argument("--node-usd-per-hour", type=float, default=None)
    score.add_argument("--bootstrap-samples", type=int, default=2000)
    score.add_argument("--bootstrap-seed", type=int, default=0)
    compare = sub.add_parser("compare")
    compare.add_argument("--candidate", type=Path, required=True)
    compare.add_argument("--baseline", type=Path, required=True)
    compare.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    compare.add_argument("--out", type=Path, default=None)
    compare.add_argument("--bootstrap-samples", type=int, default=2000)
    compare.add_argument("--bootstrap-seed", type=int, default=0)
    compare.add_argument("--node-usd-per-hour-candidate", type=float, default=None)
    compare.add_argument("--node-usd-per-hour-baseline", type=float, default=None)
    compare.add_argument("--aa-calibration", type=Path, default=None)
    compare.add_argument("--aa-flip-rate", type=float, default=None)
    compare.add_argument("--aa-pairs", type=int, default=None)
    aa = sub.add_parser("aa")
    aa.add_argument("--run-a", type=Path, required=True)
    aa.add_argument("--run-b", type=Path, required=True)
    aa.add_argument("--out", type=Path, default=None)
    aa.add_argument("--suite-a", type=Path, default=None)
    aa.add_argument("--suite-b", type=Path, default=None)
    aa.add_argument("--manifest-a", type=Path, default=None)
    aa.add_argument("--manifest-b", type=Path, default=None)
    aa.add_argument("--bootstrap-samples", type=int, default=2000)
    aa.add_argument("--bootstrap-seed", type=int, default=0)
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)
    if args.command == "aa":
        result = aa_calibration(
            args.run_a,
            args.run_b,
            suite_a=args.suite_a,
            suite_b=args.suite_b,
            manifest_a=args.manifest_a,
            manifest_b=args.manifest_b,
            samples=args.bootstrap_samples,
            seed=args.bootstrap_seed,
        )
        out = args.out or Path("aa-calibration")
        _write(out / "aa-calibration.json", result)
        print(f"SCORECARD: A/A calibration out={out}")
        for concurrency, block in result["per_concurrency"].items():
            if block["status"] == "MEASURED":
                print(
                    f"SCORECARD: c={concurrency} flip_rate={block['flip_rate']:.4f} "
                    f"p95|delta|={block['p95_abs_delta']:.4f} "
                    f"margin={block['margin_pts']:.4f} "
                    f"min_detectable_drop_80="
                    f"{block['minimum_detectable_drop_pts']:.4f} "
                    f"expected_false_fail="
                    f"{block['expected_false_fail']:.3f}"
                )
            else:
                print(f"SCORECARD: c={concurrency} {block['status']}")
        measured = all(
            block["status"] == "MEASURED"
            for block in result["per_concurrency"].values()
        )
        return 0 if measured else 3
    reference = load_reference(args.reference)
    if args.command == "score":
        result = score_run(
            args.run_dir,
            reference,
            reference_path=args.reference,
            sweep_override=args.sweep_dir,
            replay_override=args.replay_dir,
            suite_override=args.suite,
            manifest_override=args.manifest,
            node_override=args.node_usd_per_hour,
            samples=args.bootstrap_samples,
            seed=args.bootstrap_seed,
        )
        out = args.out or args.run_dir / "scorecard"
        _write(out / "scorecard.json", result)
        (out / "scorecard.md").write_text(
            render_scorecard_markdown(result), encoding="utf-8"
        )
        print(f"SCORECARD: out={out} status={result['per_concurrency']}")
        primary_ok = all(
            block["primary"]["time_per_index_task_s"]["status"] == "MEASURED"
            and block["primary"]["cost_per_index_task_usd"]["api_price"]["status"]
            == "MEASURED"
            and block["primary"]["cost_per_index_task_usd"]["self_hosted"]["status"]
            == "MEASURED"
            for block in result["per_concurrency"].values()
        )
        return 0 if primary_ok else 3
    calibration = None
    if args.aa_calibration is not None:
        calibration = json.loads(args.aa_calibration.read_text(encoding="utf-8"))
        if not isinstance(calibration, dict):
            raise MissingInput(f"{args.aa_calibration}: calibration must be an object")
    result = compare_runs(
        args.candidate,
        args.baseline,
        reference,
        reference_path=args.reference,
        samples=args.bootstrap_samples,
        seed=args.bootstrap_seed,
        node_candidate=args.node_usd_per_hour_candidate,
        node_baseline=args.node_usd_per_hour_baseline,
        aa_calibration_data=calibration,
        aa_flip_rate=args.aa_flip_rate,
        aa_pairs=args.aa_pairs,
    )
    out = args.out or Path("scorecard-compare")
    _write(out / "compare.json", result)
    (out / "compare.md").write_text(render_compare_markdown(result), encoding="utf-8")
    print(f"SCORECARD: compare out={out}")
    for concurrency, block in result["per_concurrency"].items():
        print(f"SCORECARD: c={concurrency} verdict={block['verdict']}")
    better_all = all(
        block["verdict"] == "BETTER" for block in result["per_concurrency"].values()
    )
    return 0 if better_all else 4


if __name__ == "__main__":
    sys.exit(main())
