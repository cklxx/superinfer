# SPDX-License-Identifier: Apache-2.0
"""Run the task suite against an endpoint and report time, cost, accuracy and variance.

Three rules this runner enforces, because each one is how benchmark numbers usually
go wrong:

1. **A task counts only if its check runs.** `test-pass` writes the task's files into a
   fresh workspace, puts the answer in `solution.py`, and shells the reference test;
   `exact-match` compares against the reference strings, `numeric-match` compares the
   final number, `state-match` compares a JSON state. A check that cannot run makes the
   task `INVALID`, and an invalid task never counts as a pass.
2. **Time per task is measured, not derived.** Wall clock per task from request send to
   final token, so it includes TTFT and reasoning tokens, the same way a user
   experiences the wait. An Artificial-Analysis-v3-style derived time is reported next
   to it, labelled `DERIVED(AA-v3)`; that speed covers the whole request (including
   TTFT), while `decode_tok_s` is kept separately as a decode-only diagnostic.
   Token counts are never guessed: a response without usage is counted as
   `usage_missing` and excluded from derived time and cost.
3. **Cost per task needs a price.** With no price in the suite, cost prints `UNPRICED`.
   It never falls back to a plausible per-token rate.

Requests are streamed so TTFT is observable. Every task is attempted `repeats` times
(suite setting); the report includes the spread across repeats and the endpoint error
rate, both of which are how a single lucky or unlucky run is kept from posing as a
result.

    python tools/benchsuite/run_suite.py --suite tools/benchsuite/suite.json \
        --url http://127.0.0.1:8000 --model deepseek-ai/DeepSeek-V4.1-Flash \
        --out /data/tmp/suite

Missing datasets are reported as `NOT-RUN`, never as zero accuracy.

Code-edit answers run on the client. The workspace gets a guard conftest that blocks
sockets, process creation and writes outside the temporary directory, and gives each
test a five-second deadline. This is a guardrail, not a sandbox: a determined answer can
still escape it, so untrusted models should be run in a container.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from functools import cache
from pathlib import Path
from typing import NamedTuple

from packaging.requirements import InvalidRequirement, Requirement


# ---------------------------------------------------------------- scoring
def score_exact_match(answer: str, reference) -> bool:
    """Reference is a list of accepted strings; case and padding are ignored."""
    refs = reference if isinstance(reference, list) else [reference]
    got = (answer or "").strip().lower()
    return any(got == str(r).strip().lower() for r in refs)


def score_numeric(answer: str, reference) -> bool:
    """Compare the last number in the answer with the reference.

    Precision follows the reference string.
    """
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


_FENCE = re.compile(r"^\s*```(?:python|py)?[ \t]*\r?\n(.*?)\r?\n?```\s*$", re.DOTALL)


def strip_code_fence(text: str) -> str:
    """Return the body of a single ```python fence, or the text unchanged."""
    match = _FENCE.match(text or "")
    return match.group(1) if match else (text or "")


@cache
def requirement_problem(spec: str) -> str | None:
    """Return why `spec` is not satisfied by this interpreter, or None when it is."""
    try:
        requirement = Requirement(spec)
    except InvalidRequirement as exc:
        return f"invalid requirement: {exc}"
    try:
        installed = importlib.metadata.version(requirement.name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"
    if requirement.specifier and installed not in requirement.specifier:
        return f"installed {installed}"
    return None


def workload_requirements(tasks: list[dict]) -> list[str]:
    return sorted({spec for task in tasks for spec in task.get("requires") or []})


def _write_relative(workspace: Path, relpath: str, content: str) -> Path:
    """Write `content` under the workspace, refusing paths that escape it."""
    root = workspace.resolve()
    target = (root / relpath).resolve()
    if target != root and root not in target.parents:
        raise ValueError(f"path escapes workspace: {relpath}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content)
    return target


# Loaded by pytest before collection, including the import of solution.py. The same
# guard shape as tools/benchsuite/build/build_code.py, shared here so the runner applies
# it to every code-edit task rather than trusting the dataset to provide it.
WORKSPACE_GUARD = '''"""Guard: no network, no processes, workspace-only writes."""

import os
import signal
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent


def _inside(path):
    if isinstance(path, int):
        return False
    try:
        return Path(os.fsdecode(path)).resolve().is_relative_to(ROOT)
    except (TypeError, ValueError):
        return False


def _audit(event, args):
    if event.startswith("socket.") or event in {
        "subprocess.Popen", "os.system", "os.exec", "os.posix_spawn",
        "os.fork", "os.forkpty", "os.link", "os.symlink",
    }:
        raise PermissionError("network/process/escape operations are disabled")
    paths = ()
    if event == "open":
        _, mode, flags = args
        if (mode and any(c in mode for c in "wax+")) or (
            flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
        ):
            paths = args[:1]
    elif event in {"os.remove", "os.rmdir", "os.mkdir", "os.chmod", "os.utime"}:
        paths = args[:1]
    elif event == "os.rename":
        paths = args[:2]
    if any(not _inside(path) for path in paths):
        raise PermissionError("writes outside the task workspace are disabled")


def pytest_sessionstart(session):
    sys.addaudithook(_audit)


@pytest.fixture(autouse=True)
def _bounded_test():
    def expired(signum, frame):
        raise TimeoutError("coding test exceeded five seconds")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, 5)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
'''

# -I keeps the workspace out of the import path until dependencies are loaded; only
# the workspace is inserted, deliberately, after pytest itself has been imported.
PYTEST_BOOTSTRAP = """import sys
import pytest
sys.path.insert(0, sys.argv[1])
raise SystemExit(pytest.main([
    '-q', '-p', 'no:cacheprovider', '--confcutdir=' + sys.argv[1],
    sys.argv[1] + '/' + sys.argv[2],
]))
"""


def score_test_pass(
    workspace: Path, test_path: str, timeout_s: int = 120
) -> tuple[bool, bool, str]:
    """Run the task's test file in a guarded, bounded subprocess.

    Returns (ran, passed, detail). `ran` is False when pytest could not run the check
    at all (missing file, collection or usage error, timeout); that makes the task
    INVALID rather than failed. A normal test failure (exit code 1) is
    `ran=True, passed=False`.
    """
    root = workspace.resolve()
    test = (root / test_path).resolve()
    if test == root or root not in test.parents:
        return False, False, f"test path escapes workspace: {test_path}"
    if not test.exists():
        return False, False, f"missing test file {test_path}"
    env = {
        **os.environ,
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        "HOME": str(root),
        "TMPDIR": str(root),
        "TMP": str(root),
        "TEMP": str(root),
    }
    env.pop("PYTEST_ADDOPTS", None)
    proc = subprocess.Popen(
        [sys.executable, "-I", "-B", "-c", PYTEST_BOOTSTRAP, str(root), test_path],
        cwd=root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        output, _ = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        return False, False, "timeout"
    detail = (output or "")[-400:]
    if proc.returncode < 0 or proc.returncode in (2, 3, 4, 5):
        return False, False, f"pytest rc={proc.returncode}: {detail}"
    return True, proc.returncode == 0, detail


def check_test_pass(task: dict, answer: str) -> tuple[bool, bool, str]:
    """Build a temporary workspace from the task's files and run its reference test."""
    with tempfile.TemporaryDirectory() as tmp:
        workspace = Path(tmp)
        task_files = dict(task.get("files") or {})
        existing_conftest = task_files.pop("conftest.py", None)
        try:
            for relpath, content in task_files.items():
                _write_relative(workspace, relpath, content)
            guard = WORKSPACE_GUARD
            if existing_conftest:
                guard = f"{existing_conftest}\n\n{WORKSPACE_GUARD}"
            _write_relative(workspace, "conftest.py", guard)
            _write_relative(workspace, "solution.py", strip_code_fence(answer))
        except (ValueError, OSError) as exc:
            return False, False, f"workspace error: {exc}"
        reference = task.get("reference")
        if not reference:
            return False, False, "task has no reference test"
        return score_test_pass(workspace, reference)


SCORERS = {
    "exact-match": lambda answer, ref, _ws: score_exact_match(answer, ref),
    "numeric-match": lambda answer, ref, _ws: score_numeric(answer, ref),
    "state-match": lambda answer, ref, _ws: score_state_match(answer, ref),
}


# ---------------------------------------------------------------- aggregation
def _spread(per_repeat: dict[int, float | None]) -> float | None:
    values = [v for v in per_repeat.values() if v is not None]
    if len(values) < 2:
        return None
    return max(values) - min(values)


def _rounded(value: float | None, places: int) -> float | None:
    return None if value is None else round(value, places)


def aggregate(
    results: list[dict], price_in: float, price_out: float, repeats: int
) -> dict:
    """Per-workload accuracy, time, cost, repeat spread and endpoint error rate."""
    by_load: dict[str, list[dict]] = {}
    for row in results:
        by_load.setdefault(row["workload"], []).append(row)

    rows = []
    for name, items in sorted(by_load.items()):
        valid = [r for r in items if r["status"] == "VALID"]
        passed = [r for r in valid if r["passed"]]
        endpoint_errors = [
            r
            for r in items
            if r["status"] != "VALID" and r.get("invalid_reason") == "endpoint"
        ]
        attempted = len(items)
        times = [r["wall_s"] for r in valid]
        with_usage = [
            r
            for r in valid
            if r.get("tokens_in") is not None and r.get("tokens_out") is not None
        ]
        usage_missing = len(valid) - len(with_usage)
        truncated = sum(1 for r in valid if r.get("finish_reason") == "length")

        # AA v3 output speed covers the whole request, including the TTFT wait.
        aa_speeds = [
            r["tokens_out"] / r["wall_s"]
            for r in with_usage
            if r["tokens_out"] > 0 and r["wall_s"] > 0
        ]
        derived = None
        if aa_speeds:
            speed = statistics.median(aa_speeds)
            if speed > 0:
                tokens = [r["tokens_out"] for r in with_usage]
                derived = statistics.median(tokens) / speed

        decode_speeds = []
        for row in with_usage:
            ttft = row.get("ttft_s")
            decode_s = row["wall_s"] - ttft if ttft is not None else 0.0
            if decode_s > 0 and row["tokens_out"] > 0:
                decode_speeds.append(row["tokens_out"] / decode_s)
        decode_tok_s = statistics.median(decode_speeds) if decode_speeds else None

        by_repeat_acc: dict[int, float | None] = {}
        by_repeat_time: dict[int, float | None] = {}
        for repeat in {r.get("repeat", 0) for r in items}:
            in_repeat = [r for r in valid if r.get("repeat", 0) == repeat]
            if not in_repeat:
                by_repeat_acc[repeat] = None
                by_repeat_time[repeat] = None
                continue
            by_repeat_acc[repeat] = sum(r["passed"] for r in in_repeat) / len(in_repeat)
            by_repeat_time[repeat] = statistics.median(r["wall_s"] for r in in_repeat)

        repeats_seen = {r.get("repeat") for r in items}
        observed_repeats = repeats if None in repeats_seen else len(repeats_seen)
        task_ids = {r["task"] for r in items if "task" in r}
        priced = price_in + price_out > 0
        cost = (
            sum(
                r["tokens_in"] * price_in + r["tokens_out"] * price_out
                for r in with_usage
            )
            / 1e6
        )

        rows.append(
            {
                "workload": name,
                "tasks": len(task_ids) if task_ids else attempted,
                "attempts": attempted,
                "valid": len(valid),
                "accuracy": round(len(passed) / len(valid), 4) if valid else None,
                "accuracy_spread": _rounded(_spread(by_repeat_acc), 4),
                "time_per_task_s": round(statistics.median(times), 3)
                if times
                else None,
                "time_per_task_spread_s": _rounded(_spread(by_repeat_time), 3),
                "derived_time_per_task_s": round(derived, 3)
                if derived is not None
                else None,
                "decode_tok_s": round(decode_tok_s, 3)
                if decode_tok_s is not None
                else None,
                "endpoint_error_rate": round(len(endpoint_errors) / attempted, 4)
                if attempted
                else None,
                "cost_per_task_usd": (
                    round(cost / len(with_usage), 6) if priced and with_usage else None
                ),
                "priced": priced,
                "usage_missing": usage_missing,
                "truncated": truncated,
                "repeats": observed_repeats,
            }
        )
    return {"rows": rows}


def verdict_lines(summary: dict) -> list[str]:
    lines = []
    for row in summary["rows"]:
        rate = row.get("endpoint_error_rate")
        rate_text = "n/a" if rate is None else f"{rate:.4f}"
        if row["valid"] == 0:
            lines.append(
                f"SUITE: workload={row['workload']} NOT-RUN tasks={row['tasks']} "
                f"attempts={row['attempts']} error_rate={rate_text}"
            )
            continue
        acc = "n/a" if row["accuracy"] is None else f"{row['accuracy']:.4f}"
        acc_spread = row.get("accuracy_spread")
        acc_spread_text = "n/a" if acc_spread is None else f"{acc_spread:.4f}"
        t = (
            "n/a"
            if row["time_per_task_s"] is None
            else f"{row['time_per_task_s']:.3f}s"
        )
        t_spread = row.get("time_per_task_spread_s")
        t_spread_text = "n/a" if t_spread is None else f"{t_spread:.3f}s"
        d = row.get("derived_time_per_task_s")
        d_text = "n/a" if d is None else f"{d:.3f}s"
        decode = row.get("decode_tok_s")
        decode_text = "n/a" if decode is None else f"{decode:.1f}tok/s"
        if not row.get("priced"):
            c = "UNPRICED"
        elif row["cost_per_task_usd"] is None:
            c = "NO-USAGE"
        else:
            c = f"${row['cost_per_task_usd']:.6f}"
        lines.append(
            f"SUITE: workload={row['workload']} accuracy={acc} "
            f"acc_spread={acc_spread_text} time_per_task={t} MEASURED(wall-clock) "
            f"derived_time_per_task={d_text} DERIVED(AA-v3) "
            f"decode_tok_s={decode_text} time_spread={t_spread_text} "
            f"error_rate={rate_text} usage_missing={row.get('usage_missing', 0)} "
            f"truncated={row.get('truncated', 0)} cost_per_task={c} "
            f"valid={row['valid']}/{row['attempts']} tasks={row['tasks']} "
            f"repeats={row['repeats']}"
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


def _token_count(usage: dict | None, key: str) -> int | None:
    """Return the reported count, or None when usage left it out rather than guess."""
    if usage is None or usage.get(key) is None:
        return None
    return int(usage[key])


class Completion(NamedTuple):
    text: str
    tokens_in: int | None
    tokens_out: int | None
    wall_s: float
    ttft_s: float | None
    finish_reason: str | None


def chat_completion(
    url: str, model: str, messages: list[dict], max_tokens: int, timeout_s: int
) -> Completion:
    """Stream one completion and capture TTFT from the first token-bearing chunk."""
    body = json.dumps(
        {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode()
    request = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    started = time.monotonic()
    parts: list[str] = []
    raw: list[str] = []
    usage: dict | None = None
    ttft = None
    finish_reason = None
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        for raw_line in response:
            line = raw_line.decode("utf-8", "replace").strip()
            if not line:
                continue
            if not line.startswith("data:"):
                raw.append(line)
                continue
            data = line[len("data:") :].strip()
            if data == "[DONE]":
                break
            try:
                payload = json.loads(data)
            except ValueError:
                continue
            if payload.get("usage") is not None:
                usage = payload["usage"]
            for choice in payload.get("choices") or []:
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
                delta = choice.get("delta") or {}
                if (
                    delta.get("content") or delta.get("reasoning_content")
                ) and ttft is None:
                    ttft = time.monotonic() - started
                if delta.get("content"):
                    parts.append(delta["content"])
    wall = time.monotonic() - started

    if not parts and raw:
        payload = json.loads("".join(raw))
        choice = (payload.get("choices") or [{}])[0]
        if payload.get("usage") is not None:
            usage = payload["usage"]
        finish_reason = choice.get("finish_reason") or finish_reason
        parts = [(choice.get("message") or {}).get("content") or ""]
        ttft = None

    return Completion(
        text="".join(parts),
        tokens_in=_token_count(usage, "prompt_tokens"),
        tokens_out=_token_count(usage, "completion_tokens"),
        wall_s=wall,
        ttft_s=ttft,
        finish_reason=finish_reason,
    )


def _messages(task: dict) -> list[dict]:
    if task.get("messages") is not None:
        return task["messages"]
    return [{"role": "user", "content": task["prompt"]}]


def run_workload(
    workload: dict,
    tasks: list[dict],
    url: str,
    model: str,
    root: Path,
    default_max_tokens: int,
    timeout_s: int,
    repeats: int,
) -> list[dict]:
    """Attempt every task `repeats` times; one row per attempt."""
    rows = []
    scorer_name = workload["scorer"]
    for repeat in range(repeats):
        for index, task in enumerate(tasks):
            max_tokens = task.get("max_tokens", default_max_tokens)
            row = {
                "workload": workload["name"],
                "task": index,
                "repeat": repeat,
                "status": "VALID",
                "passed": False,
                "wall_s": 0.0,
                "ttft_s": None,
                "tokens_in": None,
                "tokens_out": None,
                "finish_reason": None,
            }
            problems = [
                f"{spec}: {problem}"
                for spec in task.get("requires") or []
                if (problem := requirement_problem(spec)) is not None
            ]
            if problems:
                row.update(
                    status="INVALID",
                    invalid_reason="check",
                    detail="requires: " + "; ".join(problems),
                )
                rows.append(row)
                continue
            try:
                completion = chat_completion(
                    url, model, _messages(task), max_tokens, timeout_s
                )
            except Exception as exc:  # endpoint down, timeout, malformed response
                row.update(
                    status="INVALID", invalid_reason="endpoint", error=repr(exc)[:200]
                )
                rows.append(row)
                continue
            row.update(
                wall_s=completion.wall_s,
                ttft_s=completion.ttft_s,
                tokens_in=completion.tokens_in,
                tokens_out=completion.tokens_out,
                finish_reason=completion.finish_reason,
            )

            if scorer_name == "test-pass":
                ran, passed, detail = check_test_pass(task, completion.text)
                if not ran:
                    row.update(status="INVALID", invalid_reason="check", detail=detail)
                    rows.append(row)
                    continue
            else:
                passed = SCORERS[scorer_name](completion.text, task["reference"], root)
                detail = "" if passed else completion.text[:200]
            row.update(passed=bool(passed), detail=detail)
            rows.append(row)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite", type=Path, default=Path(__file__).with_name("suite.json")
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=32768,
        help="default per-completion cap; a workload or task may override it",
    )
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()

    suite = json.loads(args.suite.read_text())
    suite_repeats = int(suite.get("repeats", 1))
    args.out.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    for workload in suite["workloads"]:
        tasks = load_workload(workload, args.root)
        if not tasks:
            print(
                f"SUITE: workload={workload['name']} NOT-RUN "
                f"dataset missing at {workload['dataset']}"
            )
            continue
        requires = workload_requirements(tasks)
        problems = {spec: requirement_problem(spec) for spec in requires}
        missing = {spec: problem for spec, problem in problems.items() if problem}
        if requires:
            status = f"ok={len(requires) - len(missing)}/{len(requires)}"
            if missing:
                status += " missing=" + "; ".join(
                    f"{spec} ({problem})" for spec, problem in missing.items()
                )
        else:
            status = "none"
        print(f"SUITE-REQUIRES: workload={workload['name']} {status}")
        repeats = max(1, int(workload.get("repeats", suite_repeats)))
        max_tokens = int(workload.get("max_tokens", args.max_tokens))
        dataset = args.root / workload["dataset"]
        print(
            f"SUITE-LOAD: workload={workload['name']} tasks={len(tasks)} "
            f"repeats={repeats} sha256={sha256_file(dataset)}"
        )
        results.extend(
            run_workload(
                workload,
                tasks,
                args.url,
                args.model,
                args.root,
                max_tokens,
                args.timeout,
                repeats,
            )
        )

    summary = aggregate(
        results,
        suite.get("price_input_per_mtok", 0.0),
        suite.get("price_output_per_mtok", 0.0),
        suite_repeats,
    )
    (args.out / "tasks.json").write_text(json.dumps(results, indent=1))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    for line in verdict_lines(summary):
        print(line)
    print(f"SUITE-DONE: tasks={len(results)} out={args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
