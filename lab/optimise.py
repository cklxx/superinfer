"""One iteration of the MPK optimisation loop (docs/GOAL-mpk-v41.md T8), and the run ledger's stop rules (T12).

    lab/optimise.py top <mpk run dir>                 # the 3 roles with the largest total_us, each with its candidate
    lab/optimise.py judge <before dir> <after dir>    # KEEP or REVERT one change; appends a ledger row
    lab/optimise.py ledger-check --kind smoke|full [--after-fix COMMIT]   # refuses a device run a stop rule forbids
    lab/optimise.py ledger-add --kind K --stamp S ...                      # one row per run (scripts/run-v41-mpk.sh)

`top` reads the run log's `kernel` records (docs/log-schema.md) and groups them by matrix role: the record's plan
`op` mapped through `OP_ROLES` (docs/mpk-v41-run.md §10 I-7; an op missing from it is an error naming it, exit 3),
or the op itself for ops with `no matrix role`. A run on cpu (the CPU adapter), or whose `total_us` are null,
prints `pending device` and ranks nothing. Candidates come from the first table of docs/kernel-matrix-v41.md;
a matrix role absent there is `no candidate`.

`judge` sets two run logs of the same engine side by side with lab/compare.py's loaders and refusals (model, load,
dirty tree). KEEP only if p95 inter-token latency improves and the first 32 token ids are identical in every
request; otherwise REVERT. Unmeasured numbers give `pending device`, which is neither.

The ledger is `lab/runs/ledger.jsonl`, one JSON row per run: time, stamp, kind (`dry`, `smoke`, `full`, `judge`),
commit, step reached, failed step and failure line, GPU-minutes charged at the caps, verdict. `ledger-check`
refuses (exit 3), naming the rule, when:
  (a) the last two smoke rows failed with the same failure line;
  (b) the last full run failed before /health;
  (c) the last two judge rows are both REVERT.
`--after-fix COMMIT` lifts a rule when COMMIT is HEAD or an ancestor of it and is not already in the history of the
row that triggered the rule: a fix landed since.

Exit codes: top 0 (3 on an unknown op); judge 0 KEEP, 1 REVERT, 2 pending device, 3 refused; ledger-check 0 allowed, 3 refused.
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):  # run as a script: import from the repo root, not from lab/
    sys.path[0] = str(Path(__file__).resolve().parents[1])

import argparse
import json
import math
import re
import subprocess
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any, TextIO

from lab.compare import TOKENS, RunError, _facts, _log_num, _token_diff
from superinfer.logs import run_log as L

ROOT = Path(__file__).resolve().parents[1]
MATRIX = ROOT / "docs" / "kernel-matrix-v41.md"
LEDGER = ROOT / "lab" / "runs" / "ledger.jsonl"
TOP = 3
# docs/mpk-v41-run.md §10 I-7: a kernel record's plan `op` -> its docs/kernel-matrix-v41.md role (None: no matrix
# role). The record's own `role` is the plan stage (attn/embed/head/moe) and is not used. An op missing here is an
# error naming it.
OP_ROLES: dict[str, str | None] = {
    "attend_split": "attention", "attend_merge": "attention",
    "kv_gather": "attention",  # DeepInfer reads the window and top-k records inside decode_mla_mqa_sparse
    "index_logits": "decode_index",  # the MPK plan is decode-only
    "index_topk": "index_topk",
    "attn_inverse_rope": "rope_cast",
    "router_gate": "gate", "router_topk": "gate",
    **dict.fromkeys(("experts_w13", "experts_act", "experts_w2", "moe_combine", "shared_w13", "shared_act", "shared_w2"),
                    "moe"),
    "wv_group": "absorb_einsum",
    **dict.fromkeys(("q_a_kv_proj", "q_b_proj", "o_proj", "lm_head", "attn_norm", "q_a_norm", "ffn_norm", "final_norm",
                     "embedding", "argmax_partial", "argmax_reduce"), None),
    # the KV and indexer front end: projections, and fused_norm_rope_hadamard_cast_store_kvcache, which no
    # kernels.toml role chooses
    **dict.fromkeys(("kv_compress_proj", "index_k_proj", "index_q_proj", "index_weights_proj", "swa_kv_store",
                     "kv_compress", "index_k_store", "index_q_prep"), None),
}
NO_MATRIX_ROLE = "no matrix role"
EXIT_KEEP, EXIT_REVERT, EXIT_PENDING, EXIT_REFUSED = 0, 1, 2, 3


def candidates(matrix: Path = MATRIX) -> dict[str, str]:
    """role -> its implementations cell, from the first table whose header starts `| role | implementations`."""
    out, in_table = {}, False
    for line in matrix.read_text().splitlines():
        if line.startswith("| role | implementations"):
            in_table = True
            continue
        if in_table:
            if not line.startswith("|"):
                break
            cells = [c.strip() for c in line.strip("|").split("|")]
            if cells and not set(cells[0]) <= {"-", ":"}:
                out[cells[0].strip("`")] = cells[1]
    return out


def _load(path: Path) -> dict[str, Any]:
    try:
        return L.read_run(path)
    except L.SchemaError as exc:
        raise RunError(str(exc)) from exc


def top(path: Path, matrix: Path = MATRIX) -> str:
    run = _load(path)
    head = f"{path}: engine {run['run']['engine']}, runtime {run['run']['runtime']}, {len(run['kernels'])} kernel records"
    by_role: dict[str, dict[str, Any]] = {}
    for k in run["kernels"]:
        if k["op"] is None:  # a DeepInfer probe row: its role is already a matrix role
            key, matrix_role = k["role"] or "-", k["role"]
        elif k["op"] not in OP_ROLES:
            raise RunError(f"kernel record op {k['op']!r} is not in lab/optimise.py OP_ROLES (docs/mpk-v41-run.md §10 I-7)")
        else:
            matrix_role = OP_ROLES[k["op"]]
            key = matrix_role or k["op"]
        row = by_role.setdefault(key, {"total_us": 0.0, "launches": 0, "kernels": set(), "timed": True,
                                       "matrix_role": matrix_role})
        row["kernels"].add(k["kernel"] or "no SM90 task")
        row["launches"] += k["launches"] or 0
        if k["total_us"] is None:
            row["timed"] = False
        else:
            row["total_us"] += k["total_us"]
    if not by_role:
        return f"{head}\n{L.PENDING}: no kernel records"
    if L.pending(run["run"]) or not all(r["timed"] for r in by_role.values()):
        why = "cpu" if L.pending(run["run"]) else "total_us is null"
        roles = ", ".join(f"{role} ({r['launches']} launches)" for role, r in sorted(by_role.items()))
        return f"{head}\n{L.PENDING} ({why}): no ranking. Roles recorded: {roles}"
    known = candidates(matrix)
    ranked = sorted(by_role.items(), key=lambda item: item[1]["total_us"], reverse=True)[:TOP]
    lines = [head, "", "| rank | role (op if none) | total_us | launches | kernels | candidate (docs/kernel-matrix-v41.md) |",
             "|---:|---|---:|---:|---|---|"]
    lines += [f"| {i} | {role} | {r['total_us']:.4g} | {r['launches']} | {', '.join(sorted(r['kernels']))} | "
              f"{NO_MATRIX_ROLE if r['matrix_role'] is None else known.get(r['matrix_role'], 'no candidate')} |"
              for i, (role, r) in enumerate(ranked, 1)]
    return "\n".join(lines)


def judge(before: Path, after: Path) -> dict[str, Any]:
    a, b = _load(before), _load(after)
    if a["run"]["engine"] != b["run"]["engine"]:
        raise RunError(f"engine differs: before {a['run']['engine']!r} vs after {b['run']['engine']!r}")
    for (field, va), (_, vb) in zip(_facts(a), _facts(b), strict=True):
        if va != vb:
            raise RunError(f"{field} differs: before {va!r} vs after {vb!r}")
    for name, run in (("before", a), ("after", b)):
        if run["run"]["commit"]["dirty"]:
            raise RunError(f"commit.dirty: {name} ran on a dirty tree ({run['dir']})")
    values = {name: {f: (run["summary"] or {}).get(f) if not L.pending(run["run"]) else None for f in L.SUMMARY_FIELDS}
              for name, run in (("before", a), ("after", b))}
    ta, tb = L.client_tokens(a["steps"]), L.client_tokens(b["steps"])
    diffs = [(rid, _token_diff(ta.get(rid), tb.get(rid))) for rid in list(ta) + [r for r in tb if r not in ta]]
    p95 = (values["before"]["itl_p95_ms"], values["after"]["itl_p95_ms"])
    if any(v is None or (isinstance(v, float) and math.isnan(v)) for v in p95) or any(d == L.PENDING for _, d in diffs) or not diffs:
        verdict, reason = L.PENDING, "a p95 or a token id was not measured on a device"
    elif not all(d == "identical" for _, d in diffs):
        verdict, reason = "REVERT", f"first {TOKENS} token ids differ in {sum(d != 'identical' for _, d in diffs)} of {len(diffs)} requests"
    elif p95[1] >= p95[0]:
        verdict, reason = "REVERT", f"p95 {p95[1]:.4g} ms is not below {p95[0]:.4g} ms"
    else:
        verdict, reason = "KEEP", f"p95 {p95[0]:.4g} -> {p95[1]:.4g} ms ({p95[1] / p95[0] - 1:+.1%}), first {TOKENS} ids identical in {len(diffs)} requests"
    return {"before": str(before), "after": str(after), "values": values, "diffs": diffs, "verdict": verdict,
            "reason": reason, "commits": (a["run"]["commit"]["sha"], b["run"]["commit"]["sha"])}


def render_judge(result: dict[str, Any]) -> str:
    out = [f"before {result['before']} (commit {str(result['commits'][0])[:12]})",
           f"after  {result['after']} (commit {str(result['commits'][1])[:12]})", "",
           "| run | " + " | ".join(L.SUMMARY_FIELDS) + " |", "|---|" + "---:|" * len(L.SUMMARY_FIELDS)]
    out += [f"| {name} | " + " | ".join(_log_num(v[f]) for f in L.SUMMARY_FIELDS) + " |" for name, v in result["values"].items()]
    out += ["", f"first {TOKENS} token ids, before vs after:"] + [f"  {rid}: {d}" for rid, d in result["diffs"]]
    out += ["", f"JUDGE: {result['verdict']} ({result['reason']})"]
    return "\n".join(out)


# --- the ledger -------------------------------------------------------------------------------------------------

_STAMP = re.compile(r"\d{4}-\d\d-\d\dT[\d:.]+Z?|\d{8}T\d{6}Z")


def failure_key(line: str | None) -> str | None:
    """A failure line without timestamps, so two runs failing the same way compare equal."""
    return None if line is None else _STAMP.sub("<time>", line).strip()


def read_ledger(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.is_file() else []


def append_ledger(path: Path, row: dict[str, Any]) -> dict[str, Any]:
    row = {"time": datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z"), **row}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as sink:
        sink.write(json.dumps(row, sort_keys=True) + "\n")
    return row


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=30)


def _fix_landed(after_fix: str | None, row: dict[str, Any]) -> bool:
    """after_fix is HEAD or its ancestor, and not in the history of the commit the triggering row ran."""
    if not after_fix or _git("rev-parse", "--verify", f"{after_fix}^{{commit}}").returncode != 0:
        return False
    if _git("merge-base", "--is-ancestor", after_fix, "HEAD").returncode != 0:
        return False
    commit = row.get("commit")
    return not commit or _git("merge-base", "--is-ancestor", after_fix, commit).returncode != 0


def check_ledger(rows: Sequence[dict[str, Any]], kind: str, after_fix: str | None = None) -> str | None:
    """The refusal for a `kind` device run, or None when no stop rule applies (dry runs are never refused)."""
    if kind not in ("smoke", "full"):
        return None
    smoke = [r for r in rows if r["kind"] == "smoke"][-2:]
    if (len(smoke) == 2 and all(r["verdict"] == "FAIL" for r in smoke)
            and failure_key(smoke[0].get("failure")) == failure_key(smoke[1].get("failure"))
            and not _fix_landed(after_fix, smoke[1])):
        return (f"stop rule (a): the last two smoke runs ({smoke[0]['stamp']}, {smoke[1]['stamp']}) failed the same way: "
                f"{smoke[1].get('failure')!r}. Fix it, then pass --after-fix <commit>")
    full = [r for r in rows if r["kind"] == "full"][-1:]
    if full and full[0].get("before_health") and not _fix_landed(after_fix, full[0]):
        return (f"stop rule (b): the full run {full[0]['stamp']} failed before /health at step {full[0].get('failed_step')}: "
                f"{full[0].get('failure')!r}. Pass --after-fix <commit> naming the fix (HEAD or an ancestor, newer than "
                f"{str(full[0].get('commit'))[:12]})")
    judged = [r for r in rows if r["kind"] == "judge"][-2:]
    if len(judged) == 2 and all(r["verdict"] == "REVERT" for r in judged) and not _fix_landed(after_fix, judged[1]):
        return (f"stop rule (c): the last two optimisation iterations ({judged[0]['stamp']}, {judged[1]['stamp']}) were "
                f"both REVERT. Report instead of spending more; pass --after-fix <commit> once a new change is chosen")
    return None


def main(argv: Sequence[str] | None = None, stdout: TextIO = sys.stdout) -> int:
    p = argparse.ArgumentParser(prog="lab/optimise.py", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("top", help="the roles with the largest total_us and their candidates")
    t.add_argument("run", type=Path)
    j = sub.add_parser("judge", help="KEEP or REVERT one change")
    j.add_argument("before", type=Path)
    j.add_argument("after", type=Path)
    j.add_argument("--ledger", type=Path, default=LEDGER)
    c = sub.add_parser("ledger-check", help="refuse a device run a stop rule forbids")
    c.add_argument("--kind", required=True, choices=("dry", "smoke", "full"))
    c.add_argument("--after-fix")
    c.add_argument("--ledger", type=Path, default=LEDGER)
    a = sub.add_parser("ledger-add", help="append one run row")
    a.add_argument("--ledger", type=Path, default=LEDGER)
    for name in ("kind", "stamp", "commit", "step-reached", "failed-step", "failure", "verdict", "after-fix"):
        a.add_argument(f"--{name}")
    a.add_argument("--gpu-min", type=float, default=0.0)
    a.add_argument("--before-health", action="store_true")
    args = p.parse_args(argv)
    try:
        if args.command == "top":
            print(top(args.run), file=stdout)
            return 0
        if args.command == "judge":
            result = judge(args.before, args.after)
            print(render_judge(result), file=stdout)
            append_ledger(args.ledger, {"kind": "judge", "stamp": Path(args.after).name, "commit": result["commits"][1],
                                        "before": result["before"], "after": result["after"], "verdict": result["verdict"],
                                        "reason": result["reason"], "gpu_min": 0.0})
            return {"KEEP": EXIT_KEEP, "REVERT": EXIT_REVERT}.get(result["verdict"], EXIT_PENDING)
    except RunError as exc:
        print(f"REFUSED: {exc}", file=stdout)
        return EXIT_REFUSED
    if args.command == "ledger-check":
        refusal = check_ledger(read_ledger(args.ledger), args.kind, args.after_fix)
        print(f"REFUSED: {refusal}" if refusal else f"ledger: no stop rule applies ({args.ledger})", file=stdout)
        return EXIT_REFUSED if refusal else 0
    row = {k: getattr(args, k) for k in ("kind", "stamp", "commit", "step_reached", "failed_step", "failure", "verdict",
                                         "after_fix", "gpu_min", "before_health")}
    print(json.dumps(append_ledger(args.ledger, row), sort_keys=True), file=stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
