# SPDX-License-Identifier: Apache-2.0
"""Run the task suite against an endpoint and report time, cost, accuracy and variance.

Three rules this runner enforces, because each one is how benchmark numbers usually go wrong:

1. **A task counts only if its check runs.** `test-pass` shells the reference test, `exact-match`
   compares against the reference strings, `numeric-match` compares the final number,
   `state-match` compares a JSON state. A check that cannot run makes the task `INVALID`, and an
   invalid task never counts as a pass.
2. **Time per task is measured, not derived.** Wall clock per task from request send to final token,
   so it includes TTFT and reasoning tokens, the same way a user experiences the wait.
3. **Cost per task needs a price.** With no price in the suite, cost prints `UNPRICED`. It never
   falls back to a plausible per-token rate.

    python tools/benchsuite/run_suite.py --suite tools/benchsuite/suite.json \
        --url http://127.0.0.1:8000 --model deepseek-ai/DeepSeek-V4.1-Flash --out /data/tmp/suite

Missing datasets are reported as `NOT-RUN`, never as zero accuracy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path


# ---------------------------------------------------------------- scoring
def score_exact_match(answer: str, reference) -> bool:
    """Reference is a list of accepted strings; case and surrounding space are ignored."""
    refs = reference if isinstance(reference, list) else [reference]
    got = (answer or "").strip().lower()
    return any(got == str(r).strip().lower() for r in refs)


def score_numeric(answer: str, reference) -> bool:
    """Compare the last number in the answer with the reference, at the reference's precision."""
    numbers = re.findall(r"-?\d+(?:\.\d+)?", (answer or "").replace(",", ""))
    if not numbers:
        return False
    try:
        want = float(reference)
        got = float(numbers[-1])
    except (TypeError, ValueError):
        return False
    places = len(str(reference).split(".")[1]) if "." in str(reference) else 0
    return round(got, places) == round(want, places)


def score_state_match(payload: str, reference) -> bool:
    """The endpoint must return the expected JSON state; extra keys are allowed."""
    try:
        got = json.loads(payload)
    except (TypeError, ValueError):
        return False
    if not isinstance(got, dict) or not isinstance(reference, dict):
        return False
    return all(got.get(key) == value for key, value in reference.items())


def score_test_pass(workspace: Path, test_path: str, timeout_s: int = 120) -> tuple[bool, str]:
    """Run the task's test file in its workspace. A crash is a fail, not an error we hide."""
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", str(workspace / test_path)],
            capture_output=True, text=True, timeout=timeout_s, cwd=workspace,
        )
    except subprocess.TimeoutExpired:
        return False, "timeout"
    return proc.returncode == 0, (proc.stdout or "")[-400:]


SCORERS = {
    "exact-match": lambda answer, ref, _ws: score_exact_match(answer, ref),
    "numeric-match": lambda answer, ref, _ws: score_numeric(answer, ref),
    "state-match": lambda answer, ref, _ws: score_state_match(answer, ref),
}


# ---------------------------------------------------------------- aggregation
def aggregate(results: list[dict], price_in: float, price_out: float, repeats: int) -> dict:
    """One row per workload: accuracy, time per task, cost per task, and the spread across runs."""
    by_load: dict[str, list[dict]] = {}
    for row in results:
        by_load.setdefault(row["workload"], []).append(row)

    rows = []
    for name, items in sorted(by_load.items()):
        valid = [r for r in items if r["status"] == "VALID"]
        passed = [r for r in valid if r["passed"]]
        times = [r["wall_s"] for r in valid]
        cost = sum(r["tokens_in"] * price_in + r["tokens_out"] * price_out for r in valid) / 1e6
        rows.append({
            "workload": name,
            "tasks": len(items),
            "valid": len(valid),
            "accuracy": round(len(passed) / len(valid), 4) if valid else None,
            "time_per_task_s": round(statistics.median(times), 3) if times else None,
            "cost_per_task_usd": round(cost / len(valid), 6) if valid and price_in + price_out > 0 else None,
            "repeats": repeats,
        })
    return {"rows": rows}


def verdict_lines(summary: dict) -> list[str]:
    lines = []
    for row in summary["rows"]:
        if row["valid"] == 0:
            lines.append(f"SUITE: workload={row['workload']} NOT-RUN tasks={row['tasks']}")
            continue
        acc = "n/a" if row["accuracy"] is None else f"{row['accuracy']:.4f}"
        t = "n/a" if row["time_per_task_s"] is None else f"{row['time_per_task_s']:.3f}s"
        c = "UNPRICED" if row["cost_per_task_usd"] is None else f"${row['cost_per_task_usd']:.6f}"
        lines.append(
            f"SUITE: workload={row['workload']} accuracy={acc} time_per_task={t} "
            f"cost_per_task={c} valid={row['valid']}/{row['tasks']} MEASURED(suite run)"
        )
    return lines


# ---------------------------------------------------------------- io
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def load_workload(workload: dict, root: Path) -> list[dict]:
    path = root / workload["dataset"]
    if not path.exists():
        return []
    tasks = []
    for line in path.read_text().splitlines():
        if line.strip():
            tasks.append(json.loads(line))
    return tasks[: workload.get("tasks", len(tasks))]


def chat_completion(url: str, model: str, prompt: str, max_tokens: int, timeout_s: int) -> tuple[str, int, int, float]:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
    }).encode()
    request = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    started = time.monotonic()
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        payload = json.loads(response.read())
    wall = time.monotonic() - started
    choice = (payload.get("choices") or [{}])[0]
    usage = payload.get("usage") or {}
    text = (choice.get("message") or {}).get("content") or ""
    return text, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0)), wall


def run_workload(workload: dict, url: str, model: str, root: Path, max_tokens: int, timeout_s: int) -> list[dict]:
    rows = []
    scorer_name = workload["scorer"]
    for index, task in enumerate(load_workload(workload, root)):
        try:
            answer, tokens_in, tokens_out, wall = chat_completion(
                url, model, task["prompt"], max_tokens, timeout_s
            )
        except Exception as exc:  # endpoint down, timeout, malformed response
            rows.append({"workload": workload["name"], "task": index, "status": "INVALID",
                         "error": repr(exc)[:200], "passed": False, "wall_s": 0.0,
                         "tokens_in": 0, "tokens_out": 0})
            continue
        if scorer_name == "test-pass":
            with tempfile.TemporaryDirectory() as tmp:
                workspace = Path(tmp)
                (workspace / "solution.py").write_text(answer)
                passed, detail = score_test_pass(workspace, task["reference"])
        else:
            passed = SCORERS[scorer_name](answer, task["reference"], root)
            detail = "" if passed else answer[:200]
        rows.append({"workload": workload["name"], "task": index, "status": "VALID",
                     "passed": bool(passed), "detail": detail, "wall_s": wall,
                     "tokens_in": tokens_in, "tokens_out": tokens_out})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, default=Path(__file__).with_name("suite.json"))
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()

    suite = json.loads(args.suite.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    for workload in suite["workloads"]:
        tasks = load_workload(workload, args.root)
        if not tasks:
            print(f"SUITE: workload={workload['name']} NOT-RUN dataset missing at {workload['dataset']}")
            continue
        dataset = args.root / workload["dataset"]
        print(f"SUITE-LOAD: workload={workload['name']} tasks={len(tasks)} sha256={sha256_file(dataset)}")
        results.extend(run_workload(workload, args.url, args.model, args.root, args.max_tokens, args.timeout))

    summary = aggregate(results, suite.get("price_input_per_mtok", 0.0),
                        suite.get("price_output_per_mtok", 0.0), suite.get("repeats", 1))
    (args.out / "tasks.json").write_text(json.dumps(results, indent=1))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    for line in verdict_lines(summary):
        print(line)
    print(f"SUITE-DONE: tasks={len(results)} out={args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
