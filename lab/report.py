"""A run as a Markdown block for `docs/`: `lab/report.py <run-dir>`.

The block names the experiment, commit, backend (and says SYNTHETIC for a fake run), the kernel resolved
for each role, the per-rule result, per-candidate latency, and the artifact paths.
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):  # run as a script: import from the repo root, not from lab/
    sys.path[0] = str(Path(__file__).resolve().parents[1])

import argparse
import math
import statistics
from collections import defaultdict
from collections.abc import Sequence
from typing import Any, TextIO

from lab.compare import RunError, load_run
from lab.run import RECORDS, SUMMARY


def _num(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "-"
    return f"{value:.4g}" if isinstance(value, float) else str(value)


def render(run_dir: Path, summary: dict[str, Any], records: Sequence[dict[str, Any]]) -> str:
    s = summary
    backend = s["backend"] + (" — **SYNTHETIC** (fake backend; numbers test the harness, not a device)" if s["synthetic"] else "")
    lines = [
        f"### {s['experiment_id']} — {s['experiment']}",
        "",
        f"- Hypothesis: {s['hypothesis']}",
        f"- Decision: {s['decision']}",
        f"- Source: {s['source']}",
        f"- Commit `{s['git_sha'][:12]}`{' (dirty tree)' if s['git_dirty'] else ''}, backend {backend}, arch `{s['device'].get('arch')}`",
        f"- Status: **{s['status']}**{': ' + s['abort_reason'] if s['abort_reason'] else ''}; "
        f"{s['measurements']} of {s['measurements_planned']} measurements ({s['records']} records), {s['errors']} errors; "
        f"{s['gpu_minutes_used']:.1f} GPU-min used of {s['estimate']['gpu_minutes']:g} estimated, budget {s['estimate']['budget_gpu_minutes']:g}",
        "",
        "| role | kernel | fallback | under test |",
        "|---|---|---|---|",
        *(f"| {role} | `{k['kernel']}`{' (override)' if k['overridden'] else ''} | {'yes' if k['fallback'] else 'no'} | "
          f"{'yes' if role in s['roles_under_test'] else ''} |" for role, k in s["kernels"].items()),
        "",
        "| rule | value | threshold | n | status |",
        "|---|---:|---|---:|---|",
        *(f"| {e['rule']} — {e['aggregate']}({e['metric']}) | {_num(e['value'])} | "
          f"{e['op'] + ' ' + format(e['threshold'], 'g') if e['threshold'] is not None else '-'} | {e['n']} | {e['status']} |"
          for e in s["evaluations"]),
    ]
    by_candidate: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        if r["status"] == "ok":
            by_candidate[r["candidate"]].append(r)
    latency_keys = ("latency_p50_ms", "latency_p95_ms") if s["kind"] == "kernel" else ("ttft_ms", "itl_p50_ms", "itl_p95_ms", "accepted_tok_s")
    lines += ["", "| candidate | records | " + " | ".join(f"median {k}" for k in latency_keys) + " | max peak HBM GB |",
              "|---|---:|" + "---:|" * (len(latency_keys) + 1)]
    for candidate, rows in by_candidate.items():
        medians = [_num(statistics.median(vs)) if (vs := [r[k] for r in rows if r[k] is not None]) else "-" for k in latency_keys]
        peaks = [r["peak_hbm_bytes"] for r in rows if r["peak_hbm_bytes"] is not None]
        lines.append(f"| `{candidate}` | {len(rows)} | " + " | ".join(medians) + f" | {_num(max(peaks) / 1e9) if peaks else '-'} |")
    lines += ["", f"Artifacts: `{run_dir / RECORDS}`, `{run_dir / SUMMARY}`."]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None, stdout: TextIO = sys.stdout) -> int:
    p = argparse.ArgumentParser(prog="lab/report.py", description="Markdown block for one lab run")
    p.add_argument("run", type=Path)
    args = p.parse_args(argv)
    try:
        summary, records = load_run(args.run)
    except RunError as exc:
        print(f"REFUSED: {exc}", file=stdout)
        return 3
    print(render(args.run, summary, records), file=stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
