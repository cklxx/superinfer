"""Run one experiment config to completion: `lab/run.py <config.yaml>`.

Writes `<out>/<name>-<utc>-<sha7>[-dry]/` with `config.yaml` (the input, verbatim), `records.jsonl` (one
record per measurement) and `summary.json`, then prints the summary table.

    lab/run.py lab/configs/m1_gemm.yaml --dry-run                 # fake backend, no GPU
    lab/run.py lab/configs/m1_gemm.yaml --model /data/models/X    # real kernels on the local GPU
    lab/run.py lab/configs/s3_serve.yaml --backend serve --url http://127.0.0.1:30000
    lab/run.py lab/configs/s3_serve.yaml --backend ref --url http://vllm-host:8000   # same load, external server

    lab/run.py lab/configs/m-spec.yaml --url 0=http://h:30000 --url 1=http://h:30001 ...  # a server per draft

Exit codes: 0 every threshold rule passed (with a `draft_lengths` sweep: some candidate draft length passed
every rule against the baseline), 1 a rule failed, 2 aborted (abort condition met), 3 refused (dirty tree,
bad config, wrong device).
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):  # run as a script: import from the repo root, not from lab/
    sys.path[0] = str(Path(__file__).resolve().parents[1])

import argparse
import json
import math
import shutil
import socket
import subprocess
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Any, TextIO

from lab import ablation
from lab import rules as R
from lab.backends import FakeBackend, KernelBackend, MeasurementError, RefBackend, Refused, ServeBackend
from lab.config import DRAFT_AXIS, REPO, ConfigError, Experiment, load, resolve_kernels
from lab.estimate import estimate

EXIT_OK, EXIT_FAIL, EXIT_ABORT, EXIT_REFUSED = 0, 1, 2, 3
RECORDS, SUMMARY, CONFIG = "records.jsonl", "summary.json", "config.yaml"
# Every record has every key; a failed measurement keeps them as nulls.
EMPTY_MEASUREMENT = {"candidate": None, "ttft_ms": None, "itl_p50_ms": None, "itl_p95_ms": None, "accepted_tok_s": None,
                     "latency_p50_ms": None, "latency_p95_ms": None, "peak_hbm_bytes": None, "metrics": {},
                     "finite": None, "has_nan": None, "detail": {}}


class DirtyTree(RuntimeError):
    pass


def git_state(root: Path = REPO) -> tuple[str, list[str]]:
    """(HEAD sha, porcelain status lines). Untracked files count as dirty: they can change what runs."""
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True, timeout=30).stdout

    return git("rev-parse", "HEAD").strip(), [line for line in git("status", "--porcelain").splitlines() if line.strip()]


def run_dir_for(out: Path, experiment: Experiment, sha: str, synthetic: bool, now: datetime) -> Path:
    base = out / f"{experiment.name}-{now.strftime('%Y%m%dT%H%M%SZ')}-{sha[:7]}{'-dry' if synthetic else ''}"
    path, n = base, 1
    while path.exists():
        n += 1
        path = base.with_name(f"{base.name}.{n}")
    return path


def run_experiment(experiment: Experiment, backend: Any, out: Path, *, allow_dirty: bool = False,
                   git: Callable[[], tuple[str, list[str]]] | None = None, now: datetime | None = None) -> tuple[Path, dict[str, Any]]:
    """Run every measurement, honoring the abort conditions; returns (run dir, summary)."""
    sha, dirty = (git or git_state)()
    if dirty and not allow_dirty:
        raise DirtyTree(f"git tree is dirty ({len(dirty)} paths, first: {dirty[0].strip()!r}); commit, or pass --allow-dirty")
    capabilities = backend.capabilities(experiment)
    kernels = resolve_kernels(experiment, capabilities)
    fallback_roles = sorted(role for role, k in kernels.items() if k.fallback)
    started = now or datetime.now(UTC)
    run_dir = run_dir_for(out, experiment, sha, backend.synthetic, started)
    run_id = run_dir.name
    t0 = backend.clock()  # before open: imports and JIT count against the cap
    facts = backend.open(experiment)
    run_dir.mkdir(parents=True)
    shutil.copyfile(experiment.path, run_dir / CONFIG)
    cap_minutes = experiment.abort.max_minutes or experiment.cost.budget_gpu_minutes / experiment.gpus
    common = {
        "run_id": run_id, "experiment": experiment.name, "experiment_id": experiment.experiment_id,
        "config_sha256": experiment.sha256, "git_sha": sha, "git_dirty": bool(dirty), "backend": backend.name,
        "synthetic": backend.synthetic, "platform": experiment.platform, "arch": facts.get("arch"),
        "kernels": {role: k.kernel for role, k in kernels.items()}, "fallback_hits": len(fallback_roles),
        "fallback_roles": fallback_roles,
    }
    records: list[dict[str, Any]] = []
    measurements, errors, abort_reason = 0, 0, None
    try:
        with (run_dir / RECORDS).open("w") as sink:
            for index, seed, point_index, point, repetition in experiment.measurements():
                elapsed_min = (backend.clock() - t0) / 60
                if elapsed_min > cap_minutes:
                    abort_reason = f"wall clock {elapsed_min:.2f} min > cap {cap_minutes:g} min before measurement {index}"
                    break
                measurements += 1
                base = {**common, "index": index, "seed": seed, "point": point, "repetition": repetition}
                try:
                    results = backend.measure(experiment, index, seed, point_index, point, repetition, kernels)
                except MeasurementError as exc:
                    errors += 1
                    results = [{"status": "error", "error": str(exc)}]
                for result in results:
                    record = {**base, **EMPTY_MEASUREMENT, "status": "ok", "error": None, **result}
                    if experiment.abort.on_nan and record["status"] == "ok" and (record["has_nan"] or not record["finite"]):
                        record["status"] = "abort"
                        abort_reason = f"non-finite output at measurement {index} ({record['candidate']})"
                    limit = experiment.abort.max_peak_hbm_gb
                    peak = record.get("peak_hbm_bytes")
                    if limit is not None and peak is not None and peak > limit * 1e9 and record["status"] == "ok":
                        record["status"] = "abort"
                        abort_reason = f"peak HBM {peak / 1e9:.1f} GB > {limit:g} GB at measurement {index}"
                    records.append(record)
                    sink.write(json.dumps(record, sort_keys=True) + "\n")
                if errors > experiment.abort.max_errors:
                    abort_reason = f"{errors} failed measurements > max_errors {experiment.abort.max_errors}: {results[-1]['error']}"
                if abort_reason:
                    break
    finally:
        backend.close()
    elapsed_min = (backend.clock() - t0) / 60
    evaluations = ([R.evaluate(rule, [r for r in records if r["point"].get("arm") == arm]) | {"arm": arm}
                    for arm in experiment.arms for rule in experiment.rules] if experiment.arms
                   else [R.evaluate(rule, records) for rule in experiment.rules])
    arms = ablation.evaluate(experiment, records) if experiment.arms else None
    drafts = R.evaluate_drafts(experiment.rules, records, experiment.sweep[DRAFT_AXIS]) if DRAFT_AXIS in experiment.sweep else None
    summary = {
        **{k: v for k, v in common.items() if k != "kernels"},
        "config": str(experiment.path), "kind": experiment.kind, "step": experiment.step, "gpus": experiment.gpus,
        # What lab/compare.py --rows checks before it sets runs side by side.
        "engine": getattr(backend, "engine", None) or experiment.engine, "model_revision": experiment.model_revision, "driver": facts.get("driver"),
        "node": socket.gethostname(), "load": _load(experiment),
        "hypothesis": experiment.hypothesis, "decision": experiment.decision, "source": experiment.source,
        "kernels": {role: {"kernel": k.kernel, "probe": k.probe, "fallback": k.fallback, "overridden": k.overridden,
                           "options": list(k.options)} for role, k in kernels.items()},
        "roles_under_test": list(experiment.roles_under_test), "device": facts,
        "capabilities": sorted(capabilities) if capabilities is not None else None,  # None: the platform row's
        "started_utc": started.isoformat(timespec="seconds"),
        "status": "aborted" if abort_reason else "complete", "abort_reason": abort_reason,
        "measurements_planned": sum(1 for _ in experiment.measurements()), "measurements": measurements,
        "records": len(records), "errors": errors,
        "elapsed_minutes": elapsed_min, "gpu_minutes_used": elapsed_min * experiment.gpus, "cap_minutes": cap_minutes,
        "estimate": estimate(experiment),
        "rules": [{"name": r.name, "metric": r.metric, "aggregate": r.aggregate, "better": r.better, "question": r.question,
                   "threshold": r.threshold, "min_effect": r.min_effect, "consistency": r.consistency} for r in experiment.rules],
        "evaluations": evaluations,
    }
    if drafts is not None:
        summary |= {"draft_evaluations": drafts["rows"], "decision_draft": drafts["decision"],
                    "server_env": {d: experiment.server_env(d) for d in experiment.sweep[DRAFT_AXIS]}}
    if arms is not None:
        summary |= {"arm_evaluations": arms["rows"], "passing_arms": arms["passing_arms"],
                    "protocol_status": "pre-registered; native measurement backend unavailable"}
    (run_dir / SUMMARY).write_text(json.dumps(summary, indent=2, sort_keys=True, default=_json_default) + "\n")
    return run_dir, summary


def _load(experiment: Experiment) -> dict[str, Any]:
    """What every measurement sends and how often: lab/compare.py sets runs side by side only when equal."""
    return {"kind": experiment.kind, "step": experiment.step, "sweep": {k: list(v) for k, v in experiment.sweep.items()},
            "request": {k: dict(v) for k, v in experiment.request.items()}, "repetitions": experiment.repetitions,
            "warmups": experiment.warmups, "seeds": list(experiment.seeds)}


def _json_default(value: Any) -> Any:
    return str(value)


def exit_code(summary: dict[str, Any]) -> int:
    if summary["status"] == "aborted":
        return EXIT_ABORT
    if "draft_evaluations" in summary:
        return EXIT_OK if summary["decision_draft"] is not None else EXIT_FAIL
    if "arm_evaluations" in summary:
        return EXIT_OK if summary["passing_arms"] else EXIT_FAIL
    return EXIT_FAIL if any(e["status"] in ("FAIL", "NO-DATA", "NON-FINITE") for e in summary["evaluations"]) else EXIT_OK


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return "nan" if math.isnan(value) else f"{value:.4g}"
    return str(value)


def summary_table(run_dir: Path, summary: dict[str, Any]) -> str:
    synthetic = " SYNTHETIC (fake backend)" if summary["synthetic"] else ""
    lines = [
        f"RUN {summary['experiment']} ({summary['experiment_id']}) -> {run_dir}",
        f"  git {summary['git_sha'][:12]}{' DIRTY' if summary['git_dirty'] else ''}  backend {summary['backend']}{synthetic}  "
        f"arch {summary['device'].get('arch')}  measurements {summary['measurements']}/{summary['measurements_planned']}  "
        f"records {summary['records']}  "
        f"errors {summary['errors']}  {summary['elapsed_minutes']:.2f} min x {summary['gpus']} GPU",
        f"  engine {summary['engine']}  model revision {summary['model_revision']}  driver {summary['driver']}",
        ("  kernels: " if summary["engine"] == "deepinfer" else f"  kernels (DeepInfer's profile, not what engine {summary['engine']} runs): ")
        + ", ".join(f"{role}={k['kernel']}{' (fallback)' if k['fallback'] else ''}"
                                  for role, k in summary["kernels"].items() if role in summary["roles_under_test"])
        + f"  fallback_hits={summary['fallback_hits']} ({', '.join(summary['fallback_roles'])})",
    ]
    paired = "draft_evaluations" in summary or "arm_evaluations" in summary
    if not paired:  # pooled over arms a rule means nothing; see the paired table
        lines += ["", f"  {'rule':<28} {'metric':<32} {'value':>10} {'threshold':>12} {'n':>5}  status"]
    for e in summary["evaluations"] if not paired else ():
        threshold = f"{e['op']} {e['threshold']:g}" if e["threshold"] is not None else "-"
        lines.append(f"  {e['rule']:<28} {e['aggregate'] + '(' + e['metric'] + ')':<32} {_fmt(e['value']):>10} "
                     f"{threshold:>12} {e['n']:>5}  {e['status']}")
    if "draft_evaluations" in summary:
        lines += ["", f"  {'draft vs ' + str(summary['draft_evaluations'][0]['baseline_draft']):<10} {'rule':<20} "
                      f"{'metric':<28} {'value':>10} {'threshold':>12} {'n':>5}  status"]
        for e in summary["draft_evaluations"]:
            threshold = f"{e['op']} {e['threshold']:g}" if e["threshold"] is not None else e["verdict"]
            lines.append(f"  {e['draft']:<10} {e['rule']:<20} {e['aggregate'] + '(' + e['metric'] + ')':<28} "
                         f"{_fmt(e['value']):>10} {threshold:>12} {e['n']:>5}  {e['status']}")
        lines.append(f"  decision: draft length {summary['decision_draft']}" if summary["decision_draft"] is not None
                     else "  decision: no draft length passed every rule")
    if "arm_evaluations" in summary:
        lines += ["", f"  {summary['protocol_status']}",
                  f"  {'arm vs baseline':<22} {'rule':<24} {'value':>10}  status / reason"]
        for e in summary["arm_evaluations"]:
            pair = f"{e['arm']} vs {e['baseline_arm']}"
            lines.append(f"  {pair:<22} {e['rule']:<24} {_fmt(e['value']):>10}  {e['status']}"
                         + (f" / {e['reason']}" if e["reason"] else ""))
        lines.append(f"  passing arms: {', '.join(summary['passing_arms']) or 'none'}")
    status = summary["status"].upper() + (f": {summary['abort_reason']}" if summary["abort_reason"] else "")
    lines += ["", f"  {status}", f"  artifacts: {run_dir / RECORDS}  {run_dir / SUMMARY}"]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="lab/run.py", description=__doc__.split("\n\n")[0])
    p.add_argument("config", type=Path)
    p.add_argument("--dry-run", action="store_true", help="fake backend: synthetic, deterministic numbers, no GPU")
    p.add_argument("--backend", choices=("fake", "cuda", "cpu", "serve", "ref"),
                   help="default: cuda for kernel configs, serve for serve configs; ref: an external OpenAI-compatible "
                        "server (vLLM/SGLang) at --url, /v1/completions only")
    p.add_argument("--model", type=Path, help="checkpoint directory (config.json) overriding model.config")
    p.add_argument("--url", action="append", help="serve backend: base URL of the running server; with a "
                   "draft_lengths sweep, K=URL once per draft length")
    p.add_argument("--out", type=Path, default=REPO / "lab" / "runs", help="parent of the run directory (default lab/runs)")
    p.add_argument("--allow-dirty", action="store_true", help="run on a dirty git tree (recorded as git_dirty)")
    p.add_argument("--allow-arch", action="store_true", help="cuda backend: run on a non-SM90 GPU (labelled)")
    return p


def _urls(experiment: Experiment, given: Sequence[str]) -> str | dict[int, str]:
    if not given:
        raise ConfigError("--backend serve needs --url")
    if DRAFT_AXIS not in experiment.sweep:
        if len(given) != 1:
            raise ConfigError(f"{experiment.name} measures one server; give one --url")
        return given[0]
    urls = {}
    for item in given:
        draft, sep, url = item.partition("=")
        if not sep or not draft.isdigit():
            raise ConfigError(f"--url {item!r}: {experiment.name} sweeps {DRAFT_AXIS}; expected K=URL")
        urls[int(draft)] = url
    return urls


def main(argv: Sequence[str] | None = None, stdout: TextIO = sys.stdout) -> int:
    args = build_parser().parse_args(argv)
    try:
        experiment = load(args.config, model_config=args.model)
        backend_name = "fake" if args.dry_run else args.backend or ("serve" if experiment.kind == "serve" else "cuda")
        if backend_name == "fake":
            backend: Any = FakeBackend()
        elif backend_name == "ref":
            if len(args.url or []) != 1:
                raise ConfigError("--backend ref needs exactly one --url")
            backend = RefBackend(args.url[0])
        elif backend_name == "serve":
            backend = ServeBackend(_urls(experiment, args.url or []))
        else:
            backend = KernelBackend(device=backend_name, allow_arch=args.allow_arch)
        run_dir, summary = run_experiment(experiment, backend, args.out, allow_dirty=args.allow_dirty)
    except (ConfigError, DirtyTree, Refused) as exc:
        print(f"REFUSED: {exc}", file=stdout)
        return EXIT_REFUSED
    print(summary_table(run_dir, summary), file=stdout)
    return exit_code(summary)


if __name__ == "__main__":
    raise SystemExit(main())
