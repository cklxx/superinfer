# SPDX-License-Identifier: Apache-2.0
"""One boot, eighteen sweep cells, three extra measurements, one verdict per cell.

`vllm bench sweep serve` already runs the server once and iterates bench parameter sets, so this
driver does not re-implement it. It writes the two parameter files, calls the sweep, then runs the
extras on the same server, and finally turns the result JSONs into `SWEEP:` and `EXTRA:` lines with
the run directory as provenance. Nothing is typed by hand.

    python tools/sweep/run_plan.py --plan tools/sweep/plan.json --out /data/tmp/sweep
    python tools/sweep/run_plan.py --plan tools/sweep/plan.json --out /tmp/s --dry-run

`--dry-run` prints the exact commands and writes the parameter files; it touches no GPU.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from pathlib import Path

SWEEP_KEYS = ("_benchmark_name",)
DEFAULT_COMMON = {
    "backend": "openai-chat",
    "dataset_name": "random",
    "ignore_eos": True,
    "metric_percentiles": "50,90,95,99",
    "save_result": True,
}


def load_plan(path: Path) -> dict:
    plan = json.loads(path.read_text())
    for key in ("budget_min", "serve", "bench", "extra"):
        if key not in plan:
            raise SystemExit(f"PLAN: FAIL missing key {key!r} in {path}")
    if not plan["bench"]:
        raise SystemExit("PLAN: FAIL bench is empty")
    names = [cell["_benchmark_name"] for cell in plan["bench"]]
    if len(set(names)) != len(names):
        raise SystemExit(f"PLAN: FAIL duplicate cell names: {names}")
    for cell in plan["bench"]:
        for key in ("random_input_len", "random_output_len", "max_concurrency", "num_prompts"):
            if key not in cell:
                raise SystemExit(f"PLAN: FAIL cell {cell['_benchmark_name']} misses {key}")
    return plan


def bench_params(plan: dict, out: Path) -> list[dict]:
    """One dict per sweep cell: the plan's cell plus the shared bench flags."""
    common = dict(DEFAULT_COMMON)
    common.update(plan.get("bench_common") or {})
    rows = []
    for cell in plan["bench"]:
        row = dict(common)
        row.update(cell)
        row["result_dir"] = str(out / "bench")
        row["result_filename"] = f"{cell['_benchmark_name']}.json"
        rows.append(row)
    return rows


def sweep_command(plan: dict, out: Path, serve_json: Path, bench_json: Path) -> list[str]:
    # `model` arrives through the parameter files, so the base commands carry no positional model.
    serve_cmd = ["vllm", "serve", "--port", "8000"]
    bench_cmd = ["vllm", "bench", "serve", "--port", "8000"]
    return [
        "vllm", "bench", "sweep", "serve",
        "--serve-cmd", " ".join(serve_cmd),
        "--bench-cmd", " ".join(bench_cmd),
        "--serve-params", str(serve_json),
        "--bench-params", str(bench_json),
        "--output-dir", str(out / "results"),
        "--experiment-name", str(plan.get("experiment", "sweep")),
        "--server-ready-timeout", "900",
    ]


def _percentile(pairs, want: float) -> float | None:
    """Pull one percentile out of vllm's `[[pct, value], ...]` list."""
    for pct, value in pairs or []:
        if abs(float(pct) - want) < 0.5:
            return float(value)
    return None


def read_cell(path: Path) -> dict:
    data = json.loads(path.read_text())
    return {
        "ttft_p50_ms": _percentile(data.get("percentiles_ttft_ms"), 50) or data.get("median_ttft_ms"),
        "ttft_p95_ms": _percentile(data.get("percentiles_ttft_ms"), 95),
        "itl_p50_ms": _percentile(data.get("percentiles_itl_ms"), 50),
        "itl_p95_ms": _percentile(data.get("percentiles_itl_ms"), 95),
        "tput": data.get("output_throughput"),
        "req_tput": data.get("request_throughput"),
        "completed": data.get("completed"),
        "file": path.name,
    }


def verdict_lines(cells: dict[str, dict]) -> list[str]:
    lines = []
    for name in sorted(cells):
        c = cells[name]
        def fmt(key, unit=""):
            value = c.get(key)
            return f"{value:.2f}{unit}" if isinstance(value, (int, float)) else "n/a"

        lines.append(
            f"SWEEP: cell={name} ttft_p50={fmt('ttft_p50_ms', 'ms')} "
            f"ttft_p95={fmt('ttft_p95_ms', 'ms')} itl_p50={fmt('itl_p50_ms', 'ms')} "
            f"tput={fmt('tput', 'tok/s')} completed={c.get('completed')} MEASURED({c['file']})"
        )
    return lines


def summary_row(cells: dict[str, dict]) -> str:
    """The knee: the concurrency with the highest output throughput."""
    best = max(
        ((name, c) for name, c in cells.items() if isinstance(c.get("tput"), (int, float))),
        key=lambda item: item[1]["tput"],
        default=(None, {}),
    )
    if best[0] is None:
        return "SWEEP-KNEE: FAIL no throughput in any cell"
    return f"SWEEP-KNEE: cell={best[0]} tput={best[1]['tput']:.2f}tok/s MEASURED({best[1]['file']})"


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
    parser.add_argument("--plan", type=Path, default=Path(__file__).with_name("plan.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-sweep", action="store_true")
    parser.add_argument("--skip-extra", action="store_true")
    args = parser.parse_args()

    plan = load_plan(args.plan)
    out = args.out
    (out / "bench").mkdir(parents=True, exist_ok=True)

    serve_json = out / "serve-params.json"
    bench_json = out / "bench-params.json"
    serve_json.write_text(json.dumps([plan["serve"]], indent=2))
    bench_json.write_text(json.dumps(bench_params(plan, out), indent=2))
    print(f"PLAN: cells={len(plan['bench'])} extras={len(plan['extra'])} budget_min={plan['budget_min']}")

    started = time.monotonic()
    if not args.skip_sweep:
        code = run(sweep_command(plan, out, serve_json, bench_json), out / "sweep.log", args.dry_run)
        state = "SKIP(dry-run)" if args.dry_run else ("PASS" if code == 0 else f"FAIL rc={code}")
        print(f"SWEEP-RUN: {state} log={out / 'sweep.log'}")

    cells = {}
    for path in sorted(Path(out / "bench").glob("*.json")):
        cells[path.stem] = read_cell(path)
    if cells:
        for line in verdict_lines(cells):
            print(line)
        print(summary_row(cells))
    elif not args.dry_run:
        print("SWEEP: FAIL no result JSON under bench/")

    if not args.skip_extra:
        for step in plan["extra"]:
            spent = (time.monotonic() - started) / 60
            if spent > plan["budget_min"]:
                print(f"BUDGET: STOP after {spent:.0f}min, step={step['name']} not run")
                break
            cmd = [part.replace("{out}", str(out)) for part in step["cmd"]]
            code = run(cmd, out / f"extra-{step['name']}.log", args.dry_run)
            state = "SKIP(dry-run)" if args.dry_run else ("PASS" if code == 0 else f"FAIL rc={code}")
            print(f"EXTRA: step={step['name']} {state} log=extra-{step['name']}.log")

    print(f"PLAN-DONE: elapsed_min={(time.monotonic() - started) / 60:.1f}")
    if plan.get("self_destruct") and not args.dry_run:
        self_destruct(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
