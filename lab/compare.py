"""Verdicts between runs: `lab/compare.py <baseline-run> <run> [<run>...]`.

Every run after the first is compared with the first, rule by rule, using the baseline's decision rules
(`lab.rules.compare`). The output is one row per rule with `better / worse / inconclusive` and the reason;
values are shown only next to their verdict. Runs of different experiments are refused unless their load
is equal (the same config on another engine, e.g. m1_gemm and m1_mpk).

`--rows serve,mpk,ref` sets the S3 runs side by side instead, one run per named row, in that order:
`serve` the `--engine deepinfer` run, `mpk` the `--engine mpk` run, `ref` the vLLM/SGLang reference
(optional). It refuses runs whose load, model revision or driver differ (and a serve/mpk pair from two
nodes), naming the field; otherwise it prints one table, one number per metric per run (the run's rule
value), and the MPK verdict of `lab.rules._mpk_verdict`: `KEEP` or `STOP`.

    lab/compare.py --rows serve,mpk,ref <s3_serve run> <s3_mpk run> <reference run>

Exit codes: 0 no rule is worse (rows: KEEP), 1 some rule is worse (rows: STOP), 3 refused.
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
        same_load = summary.get("load") is not None and summary.get("load") == base_summary.get("load")
        if summary["experiment"] != base_summary["experiment"] and not same_load:
            raise RunError(f"{path} is experiment {summary['experiment']!r}, baseline is {base_summary['experiment']!r}")
        notes = []
        if summary["experiment"] != base_summary["experiment"]:
            notes.append(f"experiment {base_summary['experiment']} vs {summary['experiment']} (engine "
                         f"{base_summary.get('engine')} vs {summary.get('engine')}), same load")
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


_ROWS = {"serve": "deepinfer", "mpk": "mpk", "ref": None}  # row -> the engine its run must report (ref: neither)
# Run facts that must be equal before runs are set side by side, and what a mismatch is called.
_SAME = (("load", "load"), ("model_revision", "model revision"), ("driver", "driver"))


def _compare_rows(names: Sequence[str], paths: Sequence[Path]) -> dict[str, Any]:
    """The three-row S3 comparison: refuses unequal runs, else one value per metric per run and the verdict."""
    if unknown := [n for n in names if n not in _ROWS]:
        raise RunError(f"--rows: unknown row {unknown[0]!r}; rows are {', '.join(_ROWS)}")
    if len(set(names)) != len(names) or not {"serve", "mpk"} <= set(names):
        raise RunError(f"--rows {','.join(names)}: each row once, serve and mpk required")
    if len(names) != len(paths):
        raise RunError(f"--rows names {len(names)} rows but {len(paths)} run directories were given")
    runs = {name: (path, *load_run(path)) for name, path in zip(names, paths, strict=True)}
    for name, (path, summary, _) in runs.items():
        engine = summary.get("engine")
        if summary.get("kind") != "serve":
            raise RunError(f"{path} ({name}) is a {summary.get('kind')} run; --rows compares serve runs")
        if _ROWS[name] is not None and engine != _ROWS[name]:
            raise RunError(f"{path} is engine {engine!r}; row {name} needs engine {_ROWS[name]!r}")
        if _ROWS[name] is None and engine in ("deepinfer", "mpk"):
            raise RunError(f"{path} is engine {engine!r}; row ref is the vLLM/SGLang reference")
    first, first_summary = names[0], runs[names[0]][1]
    for key, label in _SAME:
        for name, (path, summary, _) in runs.items():
            if summary.get(key) is None:
                raise RunError(f"{label} differs: {path} ({name}) records none")
            if summary[key] != first_summary[key]:
                raise RunError(f"{label} differs: {first} {first_summary[key]!r} vs {name} {summary[key]!r}")
    serve, mpk = runs["serve"][1], runs["mpk"][1]
    if serve.get("node") != mpk.get("node"):
        raise RunError(f"node differs: serve {serve.get('node')!r} vs mpk {mpk.get('node')!r}; the pass rule needs one node")
    metrics = [e["metric"] for e in serve["evaluations"]]
    rows = []
    for name, (path, summary, _) in runs.items():
        values = {e["metric"]: e for e in summary["evaluations"]}
        rows.append({"row": name, "engine": summary.get("engine"), "run": str(path), "synthetic": summary["synthetic"],
                     "status": summary["status"], "abort_reason": summary["abort_reason"],
                     "values": {m: values[m]["value"] if m in values else None for m in metrics},
                     "aggregates": {m: values[m]["aggregate"] if m in values else None for m in metrics}})
    p95 = {name: next((r["values"]["itl_p95_ms"] for r in rows if r["row"] == name), None) for name in ("serve", "mpk")}
    verdict = R._mpk_verdict(p95["serve"], p95["mpk"], runs["serve"][2], runs["mpk"][2])
    return {"metrics": metrics, "rows": rows, "verdict": verdict, "load": first_summary["load"],
            "model_revision": first_summary["model_revision"], "driver": first_summary["driver"], "node": serve.get("node")}


def _render_rows(result: dict[str, Any]) -> str:
    metrics, rows = result["metrics"], result["rows"]
    aggregates = rows[0]["aggregates"]
    out = [f"model revision {result['model_revision']}  driver {result['driver']}  node {result['node']}",
           f"load {json.dumps(result['load'], sort_keys=True)}"]
    out += [f"note: {r['row']} is SYNTHETIC (fake backend)" for r in rows if r["synthetic"]]
    out += [f"note: {r['row']} {r['status']}: {r['abort_reason']}" for r in rows if r["status"] != "complete"]
    out += ["", "| row | engine | " + " | ".join(f"{aggregates[m]}({m})" for m in metrics) + " | run |",
            "|---|---|" + "---:|" * len(metrics) + "---|"]
    out += [f"| {r['row']} | {r['engine']} | " + " | ".join(_num(r["values"][m]) for m in metrics) + f" | {r['run']} |"
            for r in rows]
    v = result["verdict"]
    out += ["", f"MPK: {v['verdict']} ({v['reason']}; rule: p95 ratio <= {v['limit']:.2f} and first {v['tokens']} token ids identical)"]
    return "\n".join(out)


def main(argv: Sequence[str] | None = None, stdout: TextIO = sys.stdout) -> int:
    p = argparse.ArgumentParser(prog="lab/compare.py", description="verdict per decision rule between lab runs")
    p.add_argument("runs", type=Path, nargs="+", help="baseline run directory first (with --rows: one per row, in order)")
    p.add_argument("--rows", help="serve,mpk[,ref]: the S3 side-by-side table and the MPK verdict")
    args = p.parse_args(argv)
    try:
        if args.rows is not None:
            result = _compare_rows(args.rows.split(","), args.runs)
        else:
            blocks = compare_runs(args.runs)
    except RunError as exc:
        print(f"REFUSED: {exc}", file=stdout)
        return 3
    if args.rows is not None:
        print(_render_rows(result), file=stdout)
        return 0 if result["verdict"]["verdict"] == R._KEEP else 1
    print(render(blocks), file=stdout)
    return 1 if any(r["verdict"] == R.WORSE for b in blocks for r in b["rows"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
