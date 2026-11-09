# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One boot, the four Artificial Analysis workloads, one AA metric block per cell.

Artificial Analysis measures four workloads - 1K, 10K and 100K input tokens, plus a
1-megapixel vision workload - under a single-prompt and a 10-concurrent scenario, and
publishes TTFT, output speed, total response time for 100 output tokens, and end-to-end
response time. This driver makes the workload the cell and concurrency a separate axis:
every workload the stack can serve is crossed with `aa.concurrency`, and the result
JSONs are reduced to those AA metrics per request from `--save-detailed` data.

It does not invent an AA number. A workload that cannot be issued (vision on a
language-only pin) prints `NOT-AA` with the reason; a cell whose measured input or
output tokens miss the AA shape prints `NOT-AA` with the measured counts; a cell with no
result JSON or no per-request data prints `NOT-AA` with the cause. The AA definitions
and the exact-to-approximate mapping are printed at the start of every run (`AA-MAP:`)
and are recorded in `tools/sweep/README.md`.

    python tools/sweep/run_plan.py --plan tools/sweep/plan.json --out /data/tmp/sweep
    python tools/sweep/run_plan.py --plan tools/sweep/plan.json --out /tmp/s --dry-run

`--dry-run` prints the exact commands and writes the parameter files; it touches no GPU.
"""

from __future__ import annotations

import argparse
import atexit
import contextlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

AA_WORKLOAD_IDS = ("1k", "10k", "100k", "vision")
AA_INPUT_TOLERANCE = 0.10
DEFAULT_COMMON = {
    "backend": "openai-chat",
    "dataset_name": "random",
    "ignore_eos": True,
    "metric_percentiles": "50,90,95,99",
    "save_result": True,
    "save_detailed": True,
}
INTERNAL_KEYS = ("_workload", "_concurrency")


def _fail(message: str) -> None:
    raise SystemExit(f"PLAN: FAIL {message}")


def start_notify(out: Path, plan: dict, enabled: bool) -> subprocess.Popen | None:
    """Start the progress poster and wait briefly for its start post."""
    if not enabled and not os.environ.get("SUPERINFER_NOTIFY_WEBHOOK"):
        return None
    script = Path(__file__).resolve().parents[1] / "notify/run_notify.py"
    ready = out / "notify.ready"
    with contextlib.suppress(OSError):
        ready.unlink()
    process = subprocess.Popen(
        [
            sys.executable,
            str(script),
            "--run-dir",
            str(out),
            "--budget-min",
            str(plan["budget_min"]),
            "--ready-file",
            str(ready),
        ]
    )
    deadline = time.monotonic() + 5.0
    while not ready.exists() and process.poll() is None:
        if time.monotonic() >= deadline:
            break
        time.sleep(0.05)
    return process


def stop_notify(process: subprocess.Popen | None) -> None:
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def load_plan(path: Path) -> dict:
    plan = json.loads(path.read_text())
    if "aa" not in plan and "bench" in plan:
        _fail(
            "legacy 'bench' cells are not AA workloads; move them under "
            "'aa.workloads' and give 'aa.concurrency' as a separate axis"
        )
    for key in ("budget_min", "serve", "aa", "extra"):
        if key not in plan:
            _fail(f"missing key {key!r} in {path}")
    aa = plan["aa"]
    for key in (
        "workloads",
        "concurrency",
        "single_concurrency",
        "parallel_concurrency",
        "parallel_workload",
    ):
        if key not in aa:
            _fail(f"missing aa.{key!r} in {path}")
    workloads = aa["workloads"]
    ids = [workload.get("id") for workload in workloads]
    if tuple(ids) != AA_WORKLOAD_IDS:
        _fail(f"workloads must be exactly {AA_WORKLOAD_IDS} in order, got {ids}")
    for workload in workloads:
        wid = workload["id"]
        for key in ("input_len", "output_len", "min_output", "definition"):
            if key not in workload:
                _fail(f"workload {wid} misses {key!r}")
        if workload["input_len"] < 1:
            _fail(f"workload {wid}: input_len must be positive")
        if workload["output_len"] < workload["min_output"]:
            _fail(
                f"workload {wid}: output_len={workload['output_len']} is below "
                f"the AA answer minimum {workload['min_output']}"
            )
        if workload.get("not_aa"):
            if not isinstance(workload["not_aa"], str):
                _fail(f"workload {wid}: not_aa must say why")
        elif "num_prompts" not in workload:
            _fail(f"workload {wid} misses 'num_prompts'")
    concurrency = aa["concurrency"]
    if not concurrency or any(
        not isinstance(level, int) or level < 1 for level in concurrency
    ):
        _fail("aa.concurrency must be a non-empty list of positive integers")
    if len(set(concurrency)) != len(concurrency):
        _fail(f"duplicate concurrency levels: {concurrency}")
    if aa["single_concurrency"] != 1:
        _fail("AA's single-prompt scenario is concurrency 1")
    if aa["parallel_concurrency"] != 10:
        _fail("AA's parallel scenario is 10 concurrent requests")
    for key in ("single_concurrency", "parallel_concurrency"):
        if aa[key] not in concurrency:
            _fail(f"aa.{key}={aa[key]} is not in aa.concurrency={concurrency}")
    if aa["parallel_workload"] not in ids:
        _fail(f"parallel_workload {aa['parallel_workload']!r} is not a workload")
    runnable = [w for w in workloads if not w.get("not_aa")]
    by_id = {w["id"]: w for w in runnable}
    if aa["parallel_workload"] not in by_id:
        _fail("parallel_workload is marked NOT-AA, so the parallel scenario is lost")
    for workload in runnable:
        if workload["num_prompts"] < max(concurrency):
            _fail(
                f"workload {workload['id']}: num_prompts={workload['num_prompts']} "
                f"is below the largest concurrency {max(concurrency)}"
            )
    runs = plan.get("runs", 1)
    if not isinstance(runs, int) or runs < 1:
        _fail("runs must be a positive integer")
    return plan


def bench_cells(plan: dict) -> tuple[list[dict], list[dict]]:
    """The workload x concurrency cells, plus the workloads that cannot be issued."""
    aa = plan["aa"]
    cells: list[dict] = []
    skipped: list[dict] = []
    for workload in aa["workloads"]:
        if workload.get("not_aa"):
            skipped.append(workload)
            continue
        for concurrency in aa["concurrency"]:
            cells.append(
                {
                    "_benchmark_name": f"aa-{workload['id']}-c{concurrency}",
                    "random_input_len": workload["input_len"],
                    "random_output_len": workload["output_len"],
                    "max_concurrency": concurrency,
                    "num_prompts": workload["num_prompts"],
                    "_workload": workload,
                    "_concurrency": concurrency,
                }
            )
    return cells, skipped


def bench_params(plan: dict, out: Path, cells: list[dict]) -> list[dict]:
    """One dict per cell: the AA shape plus the shared bench flags."""
    common = dict(DEFAULT_COMMON)
    common.update(plan.get("bench_common") or {})
    rows = []
    for cell in cells:
        row = dict(common)
        row.update(
            {key: value for key, value in cell.items() if key not in INTERNAL_KEYS}
        )
        row["result_dir"] = str(out / "bench")
        row["result_filename"] = f"{cell['_benchmark_name']}.json"
        rows.append(row)
    return rows


def sweep_command(
    plan: dict, out: Path, serve_json: Path, bench_json: Path
) -> list[str]:
    # `model` arrives through the parameter files, so the base commands carry no
    # positional model.
    serve_cmd = ["vllm", "serve", "--port", "8000"]
    bench_cmd = ["vllm", "bench", "serve", "--port", "8000"]
    return [
        "vllm",
        "bench",
        "sweep",
        "serve",
        "--serve-cmd",
        " ".join(serve_cmd),
        "--bench-cmd",
        " ".join(bench_cmd),
        "--serve-params",
        str(serve_json),
        "--bench-params",
        str(bench_json),
        "--output-dir",
        str(out / "results"),
        "--experiment-name",
        str(plan.get("experiment", "aa-sweep")),
        "--num-runs",
        str(plan.get("runs", 1)),
        "--server-ready-timeout",
        "900",
        "--continue-on-error",
    ]


def _percentile(pairs, want: float) -> float | None:
    """Pull one percentile out of vllm's `[[pct, value], ...]` list."""
    for pct, value in pairs or []:
        if abs(float(pct) - want) < 0.5:
            return float(value)
    return None


def _first(data: dict, *keys: str):
    for key in keys:
        value = data.get(key)
        if value is not None:
            return value
    return None


def _p50(data: dict, metric: str) -> float | None:
    value = _percentile(data.get(f"percentiles_{metric}_ms"), 50)
    if value is None:
        value = _first(data, f"p50_{metric}_ms", f"median_{metric}_ms")
    return float(value) if value is not None else None


def _p95(data: dict, metric: str) -> float | None:
    value = _percentile(data.get(f"percentiles_{metric}_ms"), 95)
    if value is None:
        value = _first(data, f"p95_{metric}_ms")
    return float(value) if value is not None else None


def read_cell(path: Path) -> dict:
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected one benchmark result object")
    e2e = _first(
        data,
        "median_e2el_ms",
        "median_e2e_ms",
        "p50_e2el_ms",
        "p50_e2e_ms",
    )
    return {
        "ttft_p50_ms": _p50(data, "ttft"),
        "ttft_p95_ms": _p95(data, "ttft"),
        "itl_p50_ms": _p50(data, "itl"),
        "itl_p95_ms": _p95(data, "itl"),
        "e2e_p50_ms": float(e2e) if e2e is not None else None,
        "tput": data.get("output_throughput"),
        "req_tput": data.get("request_throughput"),
        "completed": data.get("completed"),
        "num_prompts": data.get("num_prompts"),
        "max_concurrency": data.get("max_concurrency"),
        "input_lens": data.get("input_lens"),
        "output_lens": data.get("output_lens"),
        "ttfts": data.get("ttfts"),
        "itls": data.get("itls"),
        "file": path.name,
    }


def _fmt(value, unit: str = "") -> str:
    return f"{value:.2f}{unit}" if isinstance(value, (int, float)) else "n/a"


def _median_of(values) -> float | None:
    measured = [value for value in values if isinstance(value, (int, float))]
    return statistics.median(measured) if measured else None


def run_paths(out: Path, name: str) -> list[Path]:
    """The sweep's per-run files: results/<experiment>/SERVE-*/BENCH-<name>/run=*.json.

    `vllm bench serve` writes every run to the same `result_filename`, so `out/bench`
    keeps only the last one. The sweep copies each run here before the next overwrites
    it; reading these keeps a multi-run cell from being reported as its final run.
    """
    pattern = f"*/SERVE-*-BENCH-{name}/run=*.json"
    return sorted((out / "results").glob(pattern))


def merge_runs(runs: list[dict]) -> dict:
    """Pool the per-request arrays and take the median of the per-run summary fields."""
    if len(runs) == 1:
        return runs[0]
    merged = {
        "file": f"{len(runs)} runs",
        "runs": len(runs),
        "tput": _median_of(run.get("tput") for run in runs),
        "req_tput": _median_of(run.get("req_tput") for run in runs),
        "ttft_p50_ms": _median_of(run.get("ttft_p50_ms") for run in runs),
        "ttft_p95_ms": _median_of(run.get("ttft_p95_ms") for run in runs),
        "itl_p50_ms": _median_of(run.get("itl_p50_ms") for run in runs),
        "itl_p95_ms": _median_of(run.get("itl_p95_ms") for run in runs),
        "completed": sum(run.get("completed") or 0 for run in runs),
    }
    for key in ("ttfts", "itls", "output_lens", "input_lens"):
        merged[key] = []
        for run in runs:
            merged[key].extend(run.get(key) or [])
    return merged


def aa_metrics(result: dict) -> dict | None:
    """Per-request AA metrics from the `--save-detailed` arrays.

    AA output speed is (total tokens - first chunk tokens) / (last chunk time -
    first chunk time). The client's `itls[i]` holds the gaps after the first chunk, so
    `(output_lens[i] - 1) / sum(itls[i])` is that ratio under the one-token first chunk
    the OpenAI chat stream normally sends; `chunk_gap` counts requests where the chunk
    count and token count disagree, so a reader can see when it is an approximation.
    """
    ttfts = result.get("ttfts") or []
    itls = result.get("itls") or []
    outputs = result.get("output_lens") or []
    inputs = result.get("input_lens") or []
    if not ttfts or not itls or not outputs:
        return None
    if not (len(ttfts) == len(itls) == len(outputs)):
        return None

    ttft_ms: list[float] = []
    speed: list[float] = []
    e2e_ms: list[float] = []
    chunk_gap = 0
    for ttft, itl, tokens in zip(ttfts, itls, outputs):
        if not isinstance(tokens, int) or tokens < 2:
            continue
        span = float(sum(itl))
        if span <= 0:
            continue
        if len(itl) != tokens - 1:
            chunk_gap += 1
        first_ms = float(ttft) * 1000.0
        ttft_ms.append(first_ms)
        speed.append((tokens - 1) / span)
        e2e_ms.append(first_ms + span * 1000.0)
    if not speed:
        return None

    total_100_ms = [
        first + 100.0 / rate * 1000.0 for first, rate in zip(ttft_ms, speed)
    ]
    measured_inputs = [
        value for value in inputs if isinstance(value, int) and value > 0
    ]
    measured_outputs = [
        value for value in outputs if isinstance(value, int) and value > 0
    ]
    return {
        "requests": len(speed),
        "ttft_p50_ms": statistics.median(ttft_ms),
        "output_speed_p50": statistics.median(speed),
        "total_response_100_ms": statistics.median(total_100_ms),
        "e2e_p50_ms": statistics.median(e2e_ms),
        "input_tokens_p50": (
            statistics.median(measured_inputs) if measured_inputs else None
        ),
        "output_tokens_p50": (
            statistics.median(measured_outputs) if measured_outputs else None
        ),
        "chunk_gap": chunk_gap,
    }


def _shape_problem(workload: dict, metrics: dict | None) -> str | None:
    if metrics is None:
        return (
            "no per-request ttfts/itls/output_lens; the result JSON has no "
            "save_detailed data (run failed, or save_detailed was off)"
        )
    measured_input = metrics["input_tokens_p50"]
    if measured_input is None:
        return "no measured input token count"
    expected_input = workload["input_len"]
    tolerance = max(50.0, AA_INPUT_TOLERANCE * expected_input)
    if abs(measured_input - expected_input) > tolerance:
        return (
            f"input_tokens_p50={measured_input:.0f} is outside ~{expected_input} "
            f"(+/-{AA_INPUT_TOLERANCE:.0%})"
        )
    measured_output = metrics["output_tokens_p50"]
    if measured_output is None:
        return "no measured output token count"
    if measured_output < workload["min_output"]:
        return (
            f"output_tokens_p50={measured_output:.0f} is below the AA minimum "
            f"{workload['min_output']}"
        )
    return None


def aa_map_lines(plan: dict) -> list[str]:
    """The AA definitions and this tool's mapping, printed into every run log."""
    aa = plan["aa"]
    levels = ",".join(str(level) for level in aa["concurrency"])
    lines = [f"AA-MAP: source={aa['source']}"]
    for workload in aa["workloads"]:
        status = "NOT-AA" if workload.get("not_aa") else "runnable"
        cells = (
            "none" if workload.get("not_aa") else f"aa-{workload['id']}-c{{{levels}}}"
        )
        lines.append(
            f"AA-MAP: workload={workload['id']} "
            f"definition={workload['definition']!r} "
            f"input_len={workload['input_len']} "
            f"output_len={workload['output_len']} "
            f"min_output={workload['min_output']} "
            f"cells={cells} status={status}"
        )
        if workload.get("not_aa"):
            lines.append(
                f"AA-MAP: workload={workload['id']} status=NOT-AA "
                f"reason={workload['not_aa']!r}"
            )
    lines += [
        (
            "AA-MAP: metric=ttft definition='request sent to first token "
            "(the first reasoning token for reasoning models)' "
            "source='per-request ttfts[i] x 1000, P50 over requests' "
            "status='same definition and units; the window differs'"
        ),
        (
            "AA-MAP: metric=output_speed definition='(total output tokens - "
            "first chunk tokens) / (final chunk time - first chunk time)' "
            "source='(output_lens[i] - 1) / sum(itls[i]), P50 over requests' "
            "status='one-token first chunk assumed; chunk_gap flags bundled chunks'"
        ),
        (
            "AA-MAP: metric=total_response_100 "
            "definition='TTFT + 100 / output_speed' "
            "source='per-request TTFT + 100/output_speed, P50 over requests' "
            "status='derived from the per-request values, not summary fields'"
        ),
        (
            "AA-MAP: metric=e2e definition='time for the full response' "
            "source='ttft + sum(itls[i]), P50 over requests' "
            "status='same definition and units'"
        ),
        (
            "AA-MAP: metric=time_to_first_answer_token definition='time to the "
            "first answer token after any thinking' source='n/a' "
            "status='NOT-AA: the client records no reasoning/answer boundary'"
        ),
        (
            "AA-MAP: metric=answer_tokens definition='AA workload minimums are "
            "on answer tokens' source='provider usage completion_tokens (total)' "
            "status='NOT-AA: no reasoning/answer split, so output_tokens_p50 "
            "checks the total only'"
        ),
        (
            "AA-MAP: prompt='unique generated long-form prompt per AA' "
            "source='vllm bench serve dataset_name=random at the same length' "
            "status='shape match only; AA-shaped, not an AA headline'"
        ),
        (
            "AA-MAP: aggregation='AA publishes P50 over the trailing 72h "
            "(100K: 14 days)' source='P50 over requests in one boot' "
            "status='window deviation'"
        ),
        (
            "AA-MAP: scenarios='single prompt (c=1); parallel prompts (10 "
            "concurrent on the 1K workload)' "
            "source='aa.single_concurrency, aa.parallel_concurrency' "
            "status='other concurrencies are our throughput axis, not AA'"
        ),
    ]
    return lines


def scenario_of(workload_id: str, concurrency: int, plan: dict) -> tuple[str, bool]:
    """Name the load scenario, and whether AA publishes that scenario."""
    aa = plan["aa"]
    if concurrency == aa["single_concurrency"]:
        return "single", True
    if (
        workload_id == aa["parallel_workload"]
        and concurrency == aa["parallel_concurrency"]
    ):
        return "parallel", True
    return "throughput", False


def not_aa_lines(skipped: list[dict]) -> list[str]:
    return [
        f"NOT-AA: workload={workload['id']} reason={workload['not_aa']}"
        for workload in skipped
    ]


def aa_lines(cells: dict[str, dict], results: dict[str, dict], plan: dict) -> list[str]:
    lines = []
    for name in sorted(cells):
        cell = cells[name]
        workload = cell["_workload"]
        concurrency = cell["_concurrency"]
        scenario, published = scenario_of(workload["id"], concurrency, plan)
        result = results.get(name)
        if result is None:
            lines.append(
                f"NOT-AA: workload={workload['id']} cell={name} "
                f"concurrency={concurrency} scenario={scenario} "
                "reason=no result JSON (the cell failed or did not run); "
                "see sweep.log"
            )
            continue
        metrics = aa_metrics(result)
        problem = _shape_problem(workload, metrics)
        if problem is not None:
            lines.append(
                f"NOT-AA: workload={workload['id']} cell={name} "
                f"concurrency={concurrency} scenario={scenario} "
                f"reason={problem} MEASURED({result['file']})"
            )
            continue
        lines.append(
            f"AA-CELL: workload={workload['id']} cell={name} "
            f"concurrency={concurrency} scenario={scenario} "
            f"aa_scenario_published={'true' if published else 'false'} "
            f"ttft_p50_ms={_fmt(metrics['ttft_p50_ms'])} "
            f"output_speed_p50={_fmt(metrics['output_speed_p50'], 'tok/s')} "
            f"total_response_100_ms={_fmt(metrics['total_response_100_ms'])} "
            f"e2e_p50_ms={_fmt(metrics['e2e_p50_ms'])} "
            f"itl_p50_ms={_fmt(result.get('itl_p50_ms'))} "
            f"requests={metrics['requests']} runs={result.get('runs', 1)} "
            f"input_tokens_p50={_fmt(metrics['input_tokens_p50'])} "
            f"output_tokens_p50={_fmt(metrics['output_tokens_p50'])} "
            "answer_tokens=unverified "
            f"chunk_gap={metrics['chunk_gap']} prompt=random_tokens "
            f"window=single-boot MEASURED({result['file']})"
        )
    return lines


def throughput_lines(cells: dict[str, dict], results: dict[str, dict]) -> list[str]:
    lines = []
    for name in sorted(results):
        result = results[name]
        cell = cells.get(name)
        concurrency = cell["_concurrency"] if cell else "n/a"
        lines.append(
            f"THROUGHPUT: cell={name} concurrency={concurrency} "
            f"tput_aggregate={_fmt(result['tput'], 'tok/s')} "
            f"req_s={_fmt(result['req_tput'])} "
            f"ttft_p50_ms={_fmt(result['ttft_p50_ms'])} "
            f"ttft_p95_ms={_fmt(result['ttft_p95_ms'])} "
            f"completed={result['completed']} "
            f"MEASURED({result['file']}) (ours, not an AA metric)"
        )
    return lines


def summary_rows(cells: dict[str, dict], results: dict[str, dict]) -> list[str]:
    """Per-workload throughput knee across the concurrency axis (not an AA metric)."""
    grouped: dict[str, list[tuple[str, dict, dict]]] = {}
    for name, result in results.items():
        cell = cells.get(name)
        if cell is None:
            continue
        if not isinstance(result.get("tput"), (int, float)):
            continue
        grouped.setdefault(cell["_workload"]["id"], []).append((name, cell, result))
    if not grouped:
        return ["SWEEP-KNEE: FAIL no throughput in any cell"]
    lines = []
    for workload_id in sorted(grouped):
        name, cell, result = max(grouped[workload_id], key=lambda item: item[2]["tput"])
        lines.append(
            f"SWEEP-KNEE: workload={workload_id} cell={name} "
            f"concurrency={cell['_concurrency']} "
            f"tput={result['tput']:.2f}tok/s axis=throughput "
            f"MEASURED({result['file']})"
        )
    return lines


def run(cmd: list[str], log: Path, dry: bool) -> int:
    print("RUN:", " ".join(cmd), flush=True)
    if dry:
        return 0
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as handle:
        return subprocess.call(cmd, stdout=handle, stderr=subprocess.STDOUT)


def self_destruct(out: Path) -> None:
    instance = os.environ.get("VAST_INSTANCE_ID", "")
    if not instance:
        print("SELF-DESTRUCT: SKIP no VAST_INSTANCE_ID")
        return
    code = subprocess.call(["vastai", "destroy", "instance", instance, "-y"])
    print(f"SELF-DESTRUCT: {'PASS' if code == 0 else 'FAIL'} instance={instance}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan", type=Path, default=Path(__file__).with_name("plan.json")
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-sweep", action="store_true")
    parser.add_argument("--skip-extra", action="store_true")
    parser.add_argument(
        "--notify",
        action="store_true",
        help="start the progress notifier even without SUPERINFER_NOTIFY_WEBHOOK",
    )
    args = parser.parse_args()

    plan = load_plan(args.plan)
    cells, skipped = bench_cells(plan)
    out = args.out
    (out / "bench").mkdir(parents=True, exist_ok=True)
    cell_map = {cell["_benchmark_name"]: cell for cell in cells}
    notifier = start_notify(out, plan, args.notify)
    if notifier is not None:
        atexit.register(stop_notify, notifier)

    serve_json = out / "serve-params.json"
    bench_json = out / "bench-params.json"
    serve_json.write_text(json.dumps([plan["serve"]], indent=2))
    bench_json.write_text(json.dumps(bench_params(plan, out, cells), indent=2))

    for line in aa_map_lines(plan):
        print(line)
    for line in not_aa_lines(skipped):
        print(line)
    print(
        f"PLAN: workloads={len(plan['aa']['workloads'])} "
        f"runnable={len(plan['aa']['workloads']) - len(skipped)} "
        f"concurrency={plan['aa']['concurrency']} cells={len(cells)} "
        f"runs={plan.get('runs', 1)} extras={len(plan['extra'])} "
        f"budget_min={plan['budget_min']}"
    )

    started = time.monotonic()
    if not args.skip_sweep:
        code = run(
            sweep_command(plan, out, serve_json, bench_json),
            out / "sweep.log",
            args.dry_run,
        )
        state = (
            "SKIP(dry-run)"
            if args.dry_run
            else ("PASS" if code == 0 else f"FAIL rc={code}")
        )
        print(f"SWEEP-RUN: {state} log={out / 'sweep.log'}")

    results: dict[str, dict] = {}
    if not args.dry_run:
        for name in sorted(cell_map):
            runs = []
            for path in run_paths(out, name):
                try:
                    measured = read_cell(path)
                except (json.JSONDecodeError, ValueError) as exc:
                    print(f"SWEEP: cell={name} unreadable run {path.name}: {exc}")
                    continue
                measured["file"] = f"{name}/{path.name}"
                runs.append(measured)
            if not runs:
                path = out / "bench" / f"{name}.json"
                if path.exists():
                    try:
                        runs = [read_cell(path)]
                    except (json.JSONDecodeError, ValueError) as exc:
                        print(f"SWEEP: cell={name} unreadable result: {exc}")
            if runs:
                merged = merge_runs(runs)
                if len(runs) > 1:
                    merged["file"] = f"{name} x{len(runs)}"
                results[name] = merged

    if args.dry_run:
        print(f"AA-CELL: SKIP(dry-run) cells={len(cells)} (no results expected)")
    else:
        for line in aa_lines(cell_map, results, plan):
            print(line)
        for line in throughput_lines(cell_map, results):
            print(line)
        for line in summary_rows(cell_map, results):
            print(line)

    if not args.skip_extra:
        for step in plan["extra"]:
            spent = (time.monotonic() - started) / 60
            if spent > plan["budget_min"]:
                print(f"BUDGET: STOP after {spent:.0f}min, step={step['name']} not run")
                break
            cmd = [part.replace("{out}", str(out)) for part in step["cmd"]]
            code = run(cmd, out / f"extra-{step['name']}.log", args.dry_run)
            state = (
                "SKIP(dry-run)"
                if args.dry_run
                else ("PASS" if code == 0 else f"FAIL rc={code}")
            )
            print(f"EXTRA: step={step['name']} {state} log=extra-{step['name']}.log")

    print(f"PLAN-DONE: elapsed_min={(time.monotonic() - started) / 60:.1f}")
    stop_notify(notifier)
    if plan.get("self_destruct") and not args.dry_run:
        self_destruct(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
