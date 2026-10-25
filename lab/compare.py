"""Verdicts between runs: `lab/compare.py <baseline-run> <run> [<run>...]`.

Every run after the first is compared with the first, rule by rule, using the baseline's decision rules
(`lab.rules.compare`). The output is one row per rule with `better / worse / inconclusive` and the reason;
values are shown only next to their verdict. Runs of different experiments are refused.

Exit codes: 0 no rule is worse, 1 some rule is worse, 3 refused.
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):  # run as a script: import from the repo root, not from lab/
    sys.path[0] = str(Path(__file__).resolve().parents[1])

import argparse
import json
import math
from collections.abc import Sequence
from typing import Any, TextIO

from lab import rules as R
from lab.config import Rule
from lab.run import RECORDS, SUMMARY


class RunError(ValueError):
    pass


def load_run(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not (path / SUMMARY).is_file() or not (path / RECORDS).is_file():
        raise RunError(f"{path}: not a run directory (needs {SUMMARY} and {RECORDS})")
    summary = json.loads((path / SUMMARY).read_text())
    records = [json.loads(line) for line in (path / RECORDS).read_text().splitlines() if line.strip()]
    return summary, records


def kernel_diff(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    ka, kb = a["kernels"], b["kernels"]
    return [f"{role}: {ka.get(role, {}).get('kernel')} -> {kb.get(role, {}).get('kernel')}"
            for role in sorted(ka.keys() | kb.keys()) if ka.get(role, {}).get("kernel") != kb.get(role, {}).get("kernel")]


def compare_runs(paths: Sequence[Path]) -> list[dict[str, Any]]:
    """One block per non-baseline run: its header facts and the per-rule verdict rows."""
    if len(paths) < 2:
        raise RunError("compare needs a baseline and at least one more run")
    base_summary, base_records = load_run(paths[0])
    rules = [Rule(**r) for r in base_summary["rules"]]
    blocks = []
    for path in paths[1:]:
        summary, records = load_run(path)
        if summary["experiment"] != base_summary["experiment"]:
            raise RunError(f"{path} is experiment {summary['experiment']!r}, baseline is {base_summary['experiment']!r}")
        notes = []
        if summary["config_sha256"] != base_summary["config_sha256"]:
            notes.append("config differs from the baseline's")
        if summary["synthetic"] != base_summary["synthetic"]:
            notes.append("one run is synthetic: the verdicts compare a fake backend with a real one")
        for name, s in (("baseline", base_summary), ("candidate", summary)):
            if s["status"] != "complete":
                notes.append(f"{name} {s['status']}: {s['abort_reason']}")
        blocks.append({"baseline": str(paths[0]), "candidate": str(path), "kernel_changes": kernel_diff(base_summary, summary),
                       "git": (base_summary["git_sha"][:12], summary["git_sha"][:12]), "notes": notes,
                       "rows": [R.compare(rule, base_records, records) for rule in rules]})
    return blocks


def _num(value: float) -> str:
    return "-" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{value:.4g}"


def render(blocks: Sequence[dict[str, Any]]) -> str:
    out = []
    for b in blocks:
        out += [f"baseline  {b['baseline']}  (git {b['git'][0]})", f"candidate {b['candidate']}  (git {b['git'][1]})",
                "kernel changes: " + ("; ".join(b["kernel_changes"]) or "none"), *(f"note: {n}" for n in b["notes"]), "",
                "| rule | metric | better | baseline | candidate | effect | pairs | verdict | reason |",
                "|---|---|---|---:|---:|---:|---:|---|---|"]
        for r in b["rows"]:
            effect = "-" if math.isnan(r["effect"]) else f"{r['effect']:+.1%}"
            out.append(f"| {r['rule']} | {r['metric']} | {r['better']} | {_num(r['baseline'])} {r['baseline_status']} | "
                       f"{_num(r['candidate'])} {r['candidate_status']} | {effect} | {r['pairs']} | **{r['verdict']}** | {r['reason']} |")
        out.append("")
    return "\n".join(out).rstrip()


def main(argv: Sequence[str] | None = None, stdout: TextIO = sys.stdout) -> int:
    p = argparse.ArgumentParser(prog="lab/compare.py", description="verdict per decision rule between lab runs")
    p.add_argument("runs", type=Path, nargs="+", help="baseline run directory first")
    args = p.parse_args(argv)
    try:
        blocks = compare_runs(args.runs)
    except RunError as exc:
        print(f"REFUSED: {exc}", file=stdout)
        return 3
    print(render(blocks), file=stdout)
    return 1 if any(r["verdict"] == R.WORSE for b in blocks for r in b["rows"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
