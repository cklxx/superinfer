# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the task suite against an endpoint and report time, cost, accuracy and variance.

Three rules this runner enforces, because each one is how benchmark numbers usually
go wrong:

1. **A task counts only if its check runs.** `test-pass` writes the task's files into a
   fresh workspace, puts the answer in `solution.py`, and shells the reference test;
   `exact-match` compares against the reference strings, `numeric-match` compares the
   final number, `state-match` compares a JSON state. A check that cannot run makes the
   task `INVALID`, and an invalid task never counts as a pass.
2. **Latency and throughput are different measurements.** Task latency covers the
   request sequence, including TTFT and local tools; cell throughput uses completed
   output tokens over cell wall time. Endpoint failures contribute zero request speed
   and measured/censored task time instead of disappearing from the sample.
3. **Cost per task needs model-token prices.** Unknown prices print `UNPRICED`;
   incomplete usage never produces an exact-looking cost. Node rental cost remains
   separate from uncached/cached input and reasoning-inclusive completion billing.

Requests are streamed so TTFT is observable. TTFT is the first output token, including a
reasoning token, which is AA's definition; vLLM streams reasoning as `delta.reasoning`.
Every task is attempted `repeats` times (suite setting); the report includes the spread
across repeats and the endpoint error rate, both of which are how a single lucky or
unlucky run is kept from posing as a result. `accuracy_all` counts every attempted task,
including endpoint failures and timed-out tasks, while `accuracy_valid` excludes them;
the SUITE line leads with `accuracy_all` because AA counts endpoint failures against the
endpoint.

Multi-step workloads (`kind: multi-step`) send the task's `tools` and drive a
deterministic in-process environment with no network or filesystem: each returned tool
call is executed, its result appended, and the loop repeats until the model stops
calling tools or `max_turns` is reached. A rejected tool call returns an error
observation to the model and does not end the task; the final environment state is
scored even when the turn budget is exhausted. Only an endpoint error is INVALID.

    python tools/benchsuite/run_suite.py --suite tools/benchsuite/suite.json \
        --url http://127.0.0.1:8000 --model deepseek-ai/DeepSeek-V4.1-Flash \
        --out /data/tmp/suite

Missing datasets are reported as `NOT-RUN`, never as zero accuracy.

Code-edit answers run on the client. The workspace gets a guard conftest that blocks
sockets, process creation and writes outside the temporary directory, gives each test a
thirty-second deadline, and writes a result file from `pytest_sessionfinish`. A pass
requires pytest exit code 0 and a result file showing more than zero collected tests
that all passed, so `os._exit(0)` and other ways of skipping the session cannot pass.
This is a guardrail, not a sandbox: a determined answer can still escape it, so
untrusted models should be run in a container.
"""

from __future__ import annotations

import argparse
import atexit
import contextlib
import gzip
import hashlib
import http.client
import json
import math
import os
import secrets
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from decimal import Decimal, InvalidOperation
from functools import cache
from pathlib import Path
from typing import NamedTuple

import regex as re
from packaging.requirements import InvalidRequirement, Requirement

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sse_delta import delta_has_output  # noqa: E402, I001


# ---------------------------------------------------------------- scoring
_MINUS = str.maketrans({"\u2212": "-", "\u2013": "-", "\u2014": "-"})
_ANSWER_LINE = re.compile(
    r"^[ \t>*_`~#-]*ANSWER[ \t*_`~]*:[ \t*_`~]*(?P<answer>.+?)[ \t*_`~]*$",
    re.IGNORECASE | re.MULTILINE,
)
_BOXED = re.compile(r"\\boxed\s*\{([^{}]*)\}")


def answer_lines(text: str) -> list[str]:
    """The text after each `ANSWER:` line, markdown decoration stripped."""
    return [match.group("answer") for match in _ANSWER_LINE.finditer(text or "")]


def _plain_answer(text: str) -> str:
    """Drop markdown, quotes and trailing punctuation from an exact-match answer."""
    text = (text or "").strip()
    for _ in range(2):
        text = text.strip().strip("*_`~").strip("\"'“”‘’")
        text = text.rstrip(".,;:!?").strip()
    return text


_DIGIT_GROUPS = re.compile(
    r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+(?:_\d+)+)(?:\.\d+)?(?:e[+-]?\d+)?"
)


def _numeric_literal(text: str) -> Decimal | None:
    """A plain decimal literal; `12_000` (as source code writes it) and `12,000`
    are the integer 12000, and `0xffffffff` is 4294967295."""
    if re.fullmatch(r"[+-]?0x[0-9a-f]+(?:_[0-9a-f]+)*", text):
        return Decimal(int(text.replace("_", ""), 16))
    if _DIGIT_GROUPS.fullmatch(text):
        text = text.replace(",", "").replace("_", "")
    if (
        re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:e[+-]?[0-9]+)?", text)
        is None
    ):
        return None
    try:
        value = Decimal(text)
    except InvalidOperation:
        return None
    return value if value.is_finite() else None


def score_exact_match(answer: str, reference) -> bool:
    """Score the last ANSWER line when present, else the whole stripped response.

    Case and padding are ignored, as are markdown emphasis, backticks, quotes and
    trailing punctuation: `**ANSWER:** Paris.` matches `paris`.
    """
    refs = reference if isinstance(reference, list) else [reference]
    marked = answer_lines(answer)
    got = _plain_answer(marked[-1] if marked else answer).lower()
    numeric = _numeric_literal(got)
    for ref in refs:
        expected = _plain_answer(str(ref)).lower()
        if got == expected or (
            numeric is not None and numeric == _numeric_literal(expected)
        ):
            return True
    return False


_NUM_BODY = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+"
_PLAIN_NUMBER = re.compile(rf"(?<![\d.])[+-]?(?:{_NUM_BODY})(?:[eE][+-]?\d+)?")
_SCI_NUMBER = re.compile(
    rf"(?<![\d.])(?P<base>[+-]?(?:{_NUM_BODY}))\s*"
    rf"(?:×|\*|\\times)\s*10\s*(?:\^|\*\*)?\s*\{{?\s*(?P<exp>[+-]?\d+)\s*\}}?"
)
_FRACTION = re.compile(
    r"(?<![\d.])(?P<num>[+-]?\d+(?:\.\d+)?)\s*/\s*"
    r"(?P<den>\d+(?:\.\d+)?)(?![\d.])"
)


def _number_values(text: str) -> list[float]:
    """Numbers in order, including fractions and `1.27 × 10^6`/`\\times 10^{6}`."""
    spans: list[tuple[int, int, float]] = []
    for match in _SCI_NUMBER.finditer(text):
        base = float(match.group("base").replace(",", ""))
        spans.append((match.start(), match.end(), base * 10 ** int(match.group("exp"))))
    for match in _FRACTION.finditer(text):
        if any(match.start() < end and start < match.end() for start, end, _ in spans):
            continue
        denominator = float(match.group("den"))
        if denominator == 0:
            continue
        spans.append(
            (
                match.start(),
                match.end(),
                float(match.group("num")) / denominator,
            )
        )
    for match in _PLAIN_NUMBER.finditer(text):
        if any(match.start() < end and start < match.end() for start, end, _ in spans):
            continue
        value = float(match.group(0).replace(",", ""))
        spans.append((match.start(), match.end(), value))
    spans.sort(key=lambda span: span[0])
    return [value for _, _, value in spans]


def score_numeric(answer: str, reference, rel_tol=None, finish_reason=None) -> bool:
    """Compare the final number with the reference.

    The last number on the last `ANSWER:` line wins; a `\\boxed{...}` value is used
    next; otherwise the last number in the whole response is used. A response truncated
    by the token limit without an ANSWER line is a failure, never a last-number guess.
    An integer reference (with no `rel_tol`) requires that integer within 1e-9
    relative rounding error, so `1.13 × 10^2` matches `113` while `901.5` does not
    match `902`. With `rel_tol`, the relative error must be within it (absolute
    error when the reference is zero); otherwise precision follows the reference text.
    """
    text = (answer or "").translate(_MINUS)
    marked = answer_lines(text)
    boxed = _BOXED.findall(text)
    if marked:
        values = _number_values(marked[-1])
    elif boxed:
        values = _number_values(boxed[-1])
    elif finish_reason == "length":
        return False
    else:
        values = _number_values(text)
    if not values:
        return False
    got = values[-1]
    try:
        want = float(reference)
    except (TypeError, ValueError):
        return False
    if rel_tol is not None:
        try:
            tolerance = float(rel_tol)
        except (TypeError, ValueError):
            return False
        if want == 0:
            return abs(got - want) <= tolerance
        return abs(got - want) <= tolerance * abs(want)
    integer_reference = isinstance(reference, int) and not isinstance(reference, bool)
    if isinstance(reference, str):
        integer_reference = bool(re.fullmatch(r"[+-]?\d+", reference.strip()))
    if integer_reference:
        # mantissa x 10^k carries float noise: 1.13 * 10**2 == 112.99999999999999
        return abs(got - want) <= 1e-9 * max(1.0, abs(want))
    reference_text = str(reference).strip()
    if "." in reference_text and "e" not in reference_text.lower():
        places = len(reference_text.split(".")[1])
        return round(got, places) == round(want, places)
    return got == want


def score_state_match(payload: str, reference) -> bool:
    """The endpoint must return the expected JSON state; extra keys are allowed."""
    try:
        got = json.loads(payload)
    except (TypeError, ValueError):
        return False
    if not isinstance(got, dict) or not isinstance(reference, dict):
        return False
    return all(key in got and got[key] == value for key, value in reference.items())


_FENCE = re.compile(
    r"```[ \t]*(?:python3|python|py)?[ \t]*\r?\n(.*?)\r?\n?```",
    re.IGNORECASE | re.DOTALL,
)


def strip_code_fence(text: str, entry_point: str | None = None) -> str:
    """Return one ```python fence found anywhere in the reply, never a concatenation.

    With several blocks, prefer the last one that defines `entry_point`; otherwise use
    the last block. With no fence, return the text unchanged.
    """
    text = text or ""
    blocks = [match.group(1) for match in _FENCE.finditer(text)]
    if not blocks:
        return text
    if entry_point:
        defines = re.compile(
            rf"^[ \t]*(?:async[ \t]+)?(?:def|class)[ \t]+"
            rf"{re.escape(entry_point)}\b",
            re.MULTILINE,
        )
        for block in reversed(blocks):
            if defines.search(block):
                return block
    return blocks[-1]


@cache
def requirement_problem(spec: str, grader_python: str = sys.executable) -> str | None:
    """Return why `spec` is not satisfied by the grading interpreter."""
    try:
        requirement = Requirement(spec)
    except InvalidRequirement as exc:
        return f"invalid requirement: {exc}"
    probe = """import importlib.metadata, json, sys
try:
    version = importlib.metadata.version(sys.argv[1])
except importlib.metadata.PackageNotFoundError:
    version = None
print(json.dumps(version))
"""
    try:
        result = subprocess.run(
            [grader_python, "-I", "-B", "-c", probe, requirement.name],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        installed = json.loads(result.stdout)
        if installed is not None and not isinstance(installed, str):
            return "invalid grader metadata"
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return f"grader probe failed: {exc}"
    if installed is None:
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
WORKSPACE_GUARD = '''"""Guard: no network/processes, workspace writes, result file."""

import json
import os
import signal
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
RESULT = ROOT / ".guard-result.json"
TOKEN = "__GUARD_TOKEN__"
TEST_TIMEOUT_S = float(os.environ.get("SUPERINFER_GUARD_TEST_TIMEOUT_S", "30"))
REAL_SIGNAL = signal.signal
REAL_SETITIMER = signal.setitimer
COUNTS = {"collected": 0, "passed": 0, "failed": 0}


def _blocked_exit(code=0):
    raise PermissionError("os._exit is disabled during the task check")


os._exit = _blocked_exit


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
        "os.kill", "os.killpg", "signal.pthread_kill",
    }:
        raise PermissionError("network/process/signal operations are disabled")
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
    try:
        RESULT.unlink()
    except OSError:
        pass
    sys.addaudithook(_audit)


def pytest_collection_finish(session):
    COUNTS["collected"] = len(session.items)


def pytest_runtest_logreport(report):
    if report.failed:
        COUNTS["failed"] += 1
    elif report.when == "call" and report.passed:
        COUNTS["passed"] += 1


def pytest_sessionfinish(session, exitstatus):
    try:
        RESULT.write_text(json.dumps({**COUNTS, "token": TOKEN}))
    except OSError:
        pass


def _blocked_signal(signum, handler):
    raise PermissionError("signal handlers cannot be changed during the check")


def _blocked_timer(*args, **kwargs):
    raise PermissionError("timers cannot be changed during the check")


@pytest.fixture(autouse=True)
def _bounded_test():
    def expired(signum, frame):
        raise TimeoutError(f"coding test exceeded {TEST_TIMEOUT_S:g} seconds")

    previous = REAL_SIGNAL(signal.SIGALRM, expired)
    REAL_SETITIMER(signal.ITIMER_REAL, TEST_TIMEOUT_S)
    signal.signal = _blocked_signal
    signal.setitimer = _blocked_timer
    try:
        yield
    finally:
        signal.signal = REAL_SIGNAL
        signal.setitimer = REAL_SETITIMER
        REAL_SETITIMER(signal.ITIMER_REAL, 0)
        REAL_SIGNAL(signal.SIGALRM, previous)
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
    workspace: Path,
    test_path: str,
    timeout_s: int = 120,
    token: str | None = None,
    grader_python: str = sys.executable,
) -> tuple[bool, bool, str]:
    """Run the task's test file in a guarded, bounded subprocess.

    DATASETS: a code-edit test file must import `solution` inside each test function.
    A module-level import turns a missing function into a collection error (pytest
    rc 2), which is correctly reported as INVALID(check) — a harness bug rather than
    a model failure. When more than 10% of a workload is INVALID(check) the runner
    prints a SUITE-WARN.

    A pass requires pytest exit code 0 and the guard's session result showing more than
    zero collected tests, all passed. That makes `os._exit(0)` and any exit that skips
    `pytest_sessionfinish` a failure rather than a pass. A killed process, a missing
    result file, a failed test or a timeout is a model failure; only a check that could
    not collect or start (pytest rc 2-5) is INVALID.

    Returns (ran, passed, detail). `ran` is False only when pytest could not run the
    check at all; that makes the task INVALID rather than failed.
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
        [grader_python, "-I", "-B", "-c", PYTEST_BOOTSTRAP, str(root), test_path],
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
        return True, False, f"timeout after {timeout_s}s"
    output = output or ""
    result = None
    with contextlib.suppress(OSError, ValueError):
        result = json.loads((root / ".guard-result.json").read_text())
    valid = (
        isinstance(result, dict)
        and all(isinstance(result.get(key), int) for key in ("collected", "passed"))
        and (token is None or result.get("token") == token)
    )
    collected = result["collected"] if valid else 0
    passed_count = result["passed"] if valid else 0
    failed_count = result.get("failed", 0) if valid else 0
    counts = (
        f"collected={collected} passed={passed_count} failed={failed_count} "
        f"rc={proc.returncode}"
    )
    tail = output[-400:]
    if proc.returncode < 0:
        return True, False, f"test process killed: {counts}: {tail}"
    if proc.returncode in (2, 3, 4, 5):
        return False, False, f"pytest rc={proc.returncode}: {tail}"
    if not valid:
        return True, False, f"no guard result: {counts}: {tail}"
    if collected <= 0:
        return False, False, f"no tests collected: {counts}"
    ok = proc.returncode == 0 and failed_count == 0 and passed_count == collected
    return True, ok, counts if ok else f"{counts}: {tail}"


def _reference_entry_point(task: dict) -> str | None:
    """The function the hidden test imports from solution, when it is discoverable."""
    reference = (task.get("files") or {}).get(task.get("reference") or "", "")
    match = re.search(r"from\s+solution\s+import\s+([A-Za-z_]\w*)", reference)
    if match:
        return match.group(1)
    match = re.search(r"\bsolution\.([A-Za-z_]\w*)", reference)
    return match.group(1) if match else None


# DATASETS: test files must import `solution` inside each test function, never at
# module level; otherwise a missing symbol is a pytest collection error (INVALID),
# and a high check-invalid rate means the harness is being measured, not the model.
def check_test_pass(
    task: dict, answer: str, grader_python: str = sys.executable
) -> tuple[bool, bool, str]:
    """Build a temporary workspace from the task's files and run its reference test."""
    with tempfile.TemporaryDirectory() as tmp:
        workspace = Path(tmp)
        token = secrets.token_hex(8)
        task_files = dict(task.get("files") or {})
        existing_conftest = task_files.pop("conftest.py", None)
        try:
            for relpath, content in task_files.items():
                _write_relative(workspace, relpath, content)
            guard = WORKSPACE_GUARD.replace("__GUARD_TOKEN__", token)
            if existing_conftest:
                guard = f"{existing_conftest}\n\n{guard}"
            _write_relative(workspace, "conftest.py", guard)
            entry_point = task.get("entry_point") or _reference_entry_point(task)
            _write_relative(
                workspace, "solution.py", strip_code_fence(answer, entry_point)
            )
        except (ValueError, OSError) as exc:
            return False, False, f"workspace error: {exc}"
        reference = task.get("reference")
        if not reference:
            return False, False, "task has no reference test"
        return score_test_pass(
            workspace, reference, token=token, grader_python=grader_python
        )


SCORERS = {
    "exact-match": lambda answer, ref, _ws, _task=None, finish_reason=None: (
        score_exact_match(answer, ref)
    ),
    "numeric-match": lambda answer, ref, _ws, task=None, finish_reason=None: (
        score_numeric(
            answer,
            ref,
            (task or {}).get("rel_tol"),
            finish_reason=finish_reason,
        )
    ),
    "state-match": lambda answer, ref, _ws, _task=None, finish_reason=None: (
        score_state_match(answer, ref)
    ),
}


# ---------------------------------------------------------------- environments
class ToolError(Exception):
    """A tool call the simulated environment rejects (unknown tool or bad arguments)."""


def _required(args: dict, name: str):
    if not isinstance(args, dict):
        raise ToolError("arguments must be a JSON object")
    if name not in args:
        raise ToolError(f"missing argument: {name}")
    return args[name]


def _as_str(args: dict, name: str) -> str:
    value = _required(args, name)
    if not isinstance(value, str):
        raise ToolError(f"{name} must be a string")
    return value


def _as_int(args: dict, name: str) -> int:
    value = _required(args, name)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ToolError(f"{name} must be an integer")
    return value


class InventoryEnv:
    def __init__(self, state: dict):
        self.items = {str(k): int(v) for k, v in (state.get("items") or {}).items()}

    def state(self) -> dict:
        return {"items": dict(sorted(self.items.items()))}

    def execute(self, name: str, args: dict) -> dict:
        if name == "list_items":
            return {"items": dict(sorted(self.items.items()))}
        if name == "get_item":
            key = _as_str(args, "key")
            return {"key": key, "qty": self.items.get(key)}
        if name == "set_item":
            key = _as_str(args, "key")
            qty = _as_int(args, "qty")
            if qty < 0:
                raise ToolError("qty must be non-negative")
            self.items[key] = qty
            return {"key": key, "qty": qty}
        if name == "add_item":
            key = _as_str(args, "key")
            qty = self.items.get(key, 0) + _as_int(args, "delta")
            if qty < 0:
                raise ToolError("resulting qty must be non-negative")
            self.items[key] = qty
            return {"key": key, "qty": qty}
        if name == "delete_item":
            key = _as_str(args, "key")
            return {"key": key, "deleted": self.items.pop(key, None) is not None}
        raise ToolError(f"unknown tool: {name}")


_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TIME = re.compile(r"^\d{2}:\d{2}$")


def _as_date(args: dict, name: str = "date") -> str:
    value = _as_str(args, name)
    if not _DATE.match(value):
        raise ToolError(f"{name} must be YYYY-MM-DD")
    return value


def _as_time(args: dict, name: str) -> str:
    value = _as_str(args, name)
    if not _TIME.match(value):
        raise ToolError(f"{name} must be HH:MM")
    return value


class CalendarEnv:
    def __init__(self, state: dict):
        self.events = {
            str(key): {
                "title": str(value["title"]),
                "date": str(value["date"]),
                "time": str(value["time"]),
            }
            for key, value in (state.get("events") or {}).items()
        }

    def state(self) -> dict:
        return {"events": {key: dict(self.events[key]) for key in sorted(self.events)}}

    def _event(self, event_id: str) -> dict:
        if event_id not in self.events:
            raise ToolError(f"no such event: {event_id}")
        return self.events[event_id]

    def execute(self, name: str, args: dict) -> dict:
        if name == "list_events":
            date = _as_date(args)
            events = [
                {"event_id": key, **event}
                for key, event in sorted(self.events.items())
                if event["date"] == date
            ]
            events.sort(key=lambda event: (event["time"], event["event_id"]))
            return {"date": date, "events": events}
        if name == "get_event":
            event_id = _as_str(args, "event_id")
            return {"event_id": event_id, **self._event(event_id)}
        if name == "create_event":
            event_id = _as_str(args, "event_id")
            if event_id in self.events:
                raise ToolError(f"event already exists: {event_id}")
            self.events[event_id] = {
                "title": _as_str(args, "title"),
                "date": _as_date(args),
                "time": _as_time(args, "time"),
            }
            return {"event_id": event_id, **self.events[event_id]}
        if name == "delete_event":
            event_id = _as_str(args, "event_id")
            self._event(event_id)
            del self.events[event_id]
            return {"event_id": event_id, "deleted": True}
        if name == "move_event":
            event_id = _as_str(args, "event_id")
            event = self._event(event_id)
            event["date"] = _as_date(args)
            event["time"] = _as_time(args, "time")
            return {"event_id": event_id, **event}
        raise ToolError(f"unknown tool: {name}")


def _clean_path(path: str) -> str:
    if not isinstance(path, str):
        raise ToolError("path must be a string")
    parts = [part for part in path.strip("/").split("/") if part not in ("", ".")]
    if any(part == ".." for part in parts):
        raise ToolError("path escapes the tree")
    return "/".join(parts)


class FileTreeEnv:
    def __init__(self, state: dict):
        self.tree = {str(k): str(v) for k, v in (state.get("tree") or {}).items()}

    def state(self) -> dict:
        return {"tree": dict(sorted(self.tree.items()))}

    def execute(self, name: str, args: dict) -> dict:
        if name == "ls":
            path = _clean_path(_as_str(args, "path"))
            prefix = f"{path}/" if path else ""
            entries = {
                prefix + key[len(prefix) :].split("/")[0]
                for key in self.tree
                if key.startswith(prefix)
            }
            return {"path": path, "entries": sorted(entries)}
        if name == "read":
            path = _clean_path(_as_str(args, "path"))
            if path not in self.tree:
                raise ToolError(f"no such file: {path}")
            return {"path": path, "content": self.tree[path]}
        if name == "write":
            path = _clean_path(_as_str(args, "path"))
            if not path:
                raise ToolError("path must name a file")
            content = _as_str(args, "content")
            self.tree[path] = content
            return {"path": path, "bytes": len(content)}
        if name == "move":
            src = _clean_path(_as_str(args, "src"))
            raw_dst = _as_str(args, "dst")
            dst = _clean_path(raw_dst)
            if raw_dst.rstrip().endswith("/"):
                dst = f"{dst}/{src.rsplit('/', 1)[-1]}" if dst else src
            if src not in self.tree:
                raise ToolError(f"no such file: {src}")
            if dst in self.tree:
                raise ToolError(f"destination exists: {dst}")
            self.tree[dst] = self.tree.pop(src)
            return {"src": src, "dst": dst}
        if name == "delete":
            path = _clean_path(_as_str(args, "path"))
            return {"path": path, "deleted": self.tree.pop(path, None) is not None}
        raise ToolError(f"unknown tool: {name}")


class TicketEnv:
    def __init__(self, state: dict):
        self.tickets = {
            str(key): {
                "summary": str(value["summary"]),
                "status": str(value.get("status", "open")),
                "owner": value.get("owner"),
                "notes": [str(note) for note in value.get("notes") or []],
            }
            for key, value in (state.get("tickets") or {}).items()
        }

    def state(self) -> dict:
        return {
            "tickets": {
                key: {
                    **self.tickets[key],
                    "notes": list(self.tickets[key]["notes"]),
                }
                for key in sorted(self.tickets)
            }
        }

    def _ticket(self, ticket_id: str) -> dict:
        if ticket_id not in self.tickets:
            raise ToolError(f"no such ticket: {ticket_id}")
        return self.tickets[ticket_id]

    def execute(self, name: str, args: dict) -> dict:
        if name == "list_tickets":
            status = args.get("status") if isinstance(args, dict) else None
            if status is not None and status not in ("open", "closed"):
                raise ToolError("status must be 'open' or 'closed'")
            return {
                "tickets": [
                    {"ticket_id": key, **self.tickets[key]}
                    for key in sorted(self.tickets)
                    if status is None or self.tickets[key]["status"] == status
                ]
            }
        if name == "get_ticket":
            ticket_id = _as_str(args, "ticket_id")
            return {"ticket_id": ticket_id, **self._ticket(ticket_id)}
        if name == "assign":
            ticket_id = _as_str(args, "ticket_id")
            ticket = self._ticket(ticket_id)
            ticket["owner"] = _as_str(args, "owner")
            return {"ticket_id": ticket_id, **ticket}
        if name == "close":
            ticket_id = _as_str(args, "ticket_id")
            ticket = self._ticket(ticket_id)
            ticket["status"] = "closed"
            return {"ticket_id": ticket_id, **ticket}
        if name == "add_note":
            ticket_id = _as_str(args, "ticket_id")
            ticket = self._ticket(ticket_id)
            ticket["notes"] = [*ticket["notes"], _as_str(args, "note")]
            return {"ticket_id": ticket_id, **ticket}
        raise ToolError(f"unknown tool: {name}")


ENVIRONMENTS = {
    "inventory": InventoryEnv,
    "calendar": CalendarEnv,
    "filetree": FileTreeEnv,
    "tickets": TicketEnv,
}


def new_environment(kind: str, state: dict):
    environment = ENVIRONMENTS.get(kind)
    if environment is None:
        raise ToolError(f"unknown environment: {kind}")
    return environment(state)


def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


_STRING = {"type": "string"}
_INTEGER = {"type": "integer"}

TOOL_SCHEMAS = {
    "inventory": [
        _tool("list_items", "List every item and its quantity.", {}, []),
        _tool("get_item", "Read one item's quantity.", {"key": _STRING}, ["key"]),
        _tool(
            "set_item",
            "Set one item's quantity.",
            {"key": _STRING, "qty": _INTEGER},
            ["key", "qty"],
        ),
        _tool(
            "add_item",
            "Add a signed delta to one item's quantity.",
            {"key": _STRING, "delta": _INTEGER},
            ["key", "delta"],
        ),
        _tool("delete_item", "Remove one item.", {"key": _STRING}, ["key"]),
    ],
    "calendar": [
        _tool(
            "list_events",
            "List the events on one date.",
            {"date": _STRING},
            ["date"],
        ),
        _tool("get_event", "Read one event.", {"event_id": _STRING}, ["event_id"]),
        _tool(
            "create_event",
            "Create an event with an explicit id.",
            {"event_id": _STRING, "title": _STRING, "date": _STRING, "time": _STRING},
            ["event_id", "title", "date", "time"],
        ),
        _tool("delete_event", "Delete one event.", {"event_id": _STRING}, ["event_id"]),
        _tool(
            "move_event",
            "Move an event to a new date and time.",
            {"event_id": _STRING, "date": _STRING, "time": _STRING},
            ["event_id", "date", "time"],
        ),
    ],
    "filetree": [
        _tool(
            "ls",
            "List immediate entries under a directory.",
            {"path": _STRING},
            ["path"],
        ),
        _tool("read", "Read a file.", {"path": _STRING}, ["path"]),
        _tool(
            "write",
            "Create or overwrite a file.",
            {"path": _STRING, "content": _STRING},
            ["path", "content"],
        ),
        _tool("move", "Move a file.", {"src": _STRING, "dst": _STRING}, ["src", "dst"]),
        _tool("delete", "Delete a file.", {"path": _STRING}, ["path"]),
    ],
    "tickets": [
        _tool(
            "list_tickets",
            "List tickets, optionally filtered by status.",
            {"status": _STRING},
            [],
        ),
        _tool("get_ticket", "Read one ticket.", {"ticket_id": _STRING}, ["ticket_id"]),
        _tool(
            "assign",
            "Assign a ticket to an owner.",
            {"ticket_id": _STRING, "owner": _STRING},
            ["ticket_id", "owner"],
        ),
        _tool("close", "Close a ticket.", {"ticket_id": _STRING}, ["ticket_id"]),
        _tool(
            "add_note",
            "Append a note to a ticket.",
            {"ticket_id": _STRING, "note": _STRING},
            ["ticket_id", "note"],
        ),
    ],
}


# ---------------------------------------------------------------- aggregation
def _spread(per_repeat: dict[int, float | None]) -> float | None:
    values = [v for v in per_repeat.values() if v is not None]
    if len(values) < 2:
        return None
    return max(values) - min(values)


def _rounded(value: float | None, places: int) -> float | None:
    return None if value is None else round(value, places)


def _endpoint_failure(row: dict) -> bool:
    return bool(
        row.get("endpoint_failure")
        or row.get("invalid_reason") == "endpoint"
        or row.get("timed_out")
        or row.get("http_status") == 429
    )


def aggregate(
    results: list[dict],
    price_in: float | None = None,
    price_out: float | None = None,
    repeats: int = 1,
    concurrency: int = 1,
    price_node_per_hour: float = 0.0,
    workload_elapsed_s: dict[tuple[str, int] | str, float] | None = None,
    aa_output_speed: float | None = None,
    *,
    price_cached: float | None = None,
    price_cache_write: float | None = None,
) -> dict:
    """Aggregate attempted tasks independently for each workload/concurrency cell."""
    by_load: dict[tuple[str, int], list[dict]] = {}
    for row in results:
        key = (row["workload"], row.get("concurrency", concurrency))
        by_load.setdefault(key, []).append(row)

    elapsed_by_load = workload_elapsed_s or {}
    rows = []
    for (name, cell_concurrency), scheduled in sorted(by_load.items()):
        not_dispatched = sum(r["status"] == "NOT-DISPATCHED" for r in scheduled)
        deadline_truncated = sum(r["status"] == "TRUNCATED" for r in scheduled)
        items = [
            r for r in scheduled if r["status"] not in ("NOT-DISPATCHED", "TRUNCATED")
        ]
        valid = [r for r in items if r["status"] == "VALID"]
        passed = [r for r in valid if r["passed"]]
        attempted = len(items)
        divisor = attempted or 1
        endpoint_errors = 0
        speed_excluded = 0
        speed_missing = 0
        speeds = []
        completed = []
        for row in items:
            if _endpoint_failure(row):
                endpoint_errors += 1
                speeds.append(0.0)
            elif row["status"] != "VALID":
                speed_excluded += 1
            else:
                completed.append(row)
                duration = row.get("request_wall_s", row.get("wall_s"))
                if (
                    row.get("tokens_out") is None
                    or duration is None
                    or not 0 < duration < float("inf")
                ):
                    speed_missing += 1
                else:
                    speeds.append(row["tokens_out"] / duration)
        speed_mean = statistics.mean(speeds) if speeds and not speed_missing else None
        speed_p50 = statistics.median(speeds) if speeds and not speed_missing else None
        times = [
            r["wall_s"]
            for r in completed
            if r.get("wall_s") is not None and 0 <= r["wall_s"] < float("inf")
        ]
        failed_times = [
            r["wall_s"]
            for r in items
            if _endpoint_failure(r)
            and r.get("wall_s") is not None
            and 0 <= r["wall_s"] < float("inf")
        ]
        time_missing = len(completed) - len(times)
        usage_missing = sum(
            not r.get(
                "usage_complete",
                r.get("tokens_in") is not None and r.get("tokens_out") is not None,
            )
            or r.get("tokens_in") is None
            or r.get("tokens_out") is None
            for r in completed
        )
        failed_unreported = sum(
            _endpoint_failure(r)
            and r.get("tokens_in") is None
            and r.get("tokens_out") is None
            and not r.get("known_tokens_in")
            and not r.get("known_tokens_out")
            for r in items
        )
        check_invalid = sum(
            r["status"] != "VALID" and r.get("invalid_reason") == "check" for r in items
        )
        http_429 = sum(r.get("http_status") == 429 for r in items)
        turn_counts = [r["turns"] for r in valid if r.get("turns") is not None]
        tokens = [r["tokens_out"] for r in completed]
        output_usage_missing = sum(t is None for t in tokens)
        derived = None
        derived_label = "NOT-AA(no usage)"
        if tokens and not output_usage_missing:
            if aa_output_speed is not None and aa_output_speed > 0:
                derived = statistics.mean(tokens) / aa_output_speed
                derived_label = (
                    "DERIVED(AA-v3 formula; ours, not AA-measured; "
                    f"speed={aa_output_speed:g}tok/s)"
                )
            else:
                derived_label = "NOT-AA(no external output speed)"

        decode_speeds = []
        for row in completed:
            if row.get("tokens_out") is None:
                continue
            turn_ttft = row.get("turn_ttft_s")
            if turn_ttft:
                if any(ttft is None for ttft in turn_ttft):
                    continue
                ttft_total = sum(turn_ttft)
            else:
                ttft_total = row.get("ttft_s")
                if ttft_total is None:
                    continue
            request_wall = row.get("request_wall_s", row.get("wall_s"))
            if request_wall is None:
                continue
            decode_s = request_wall - ttft_total
            if 0 < decode_s < float("inf") and row["tokens_out"] > 0:
                decode_speeds.append(row["tokens_out"] / decode_s)

        by_repeat_acc: dict[int, float | None] = {}
        by_repeat_time: dict[int, float | None] = {}
        for repeat in {r.get("repeat", 0) for r in items}:
            in_repeat = [r for r in items if r.get("repeat", 0) == repeat]
            timed_in_repeat = [
                r["wall_s"]
                for r in in_repeat
                if r["status"] == "VALID"
                and r.get("wall_s") is not None
                and 0 <= r["wall_s"] < float("inf")
            ]
            by_repeat_acc[repeat] = sum(
                r["status"] == "VALID" and r["passed"] for r in in_repeat
            ) / len(in_repeat)
            by_repeat_time[repeat] = (
                statistics.median(timed_in_repeat) if timed_in_repeat else None
            )

        repeats_seen = {r.get("repeat") for r in scheduled}
        observed_repeats = repeats if None in repeats_seen else len(repeats_seen)
        task_ids = {r["task"] for r in scheduled if "task" in r}
        elapsed_s = elapsed_by_load.get(
            (name, cell_concurrency), elapsed_by_load.get(name)
        )
        compute_cost = (
            elapsed_s / 3600.0 * price_node_per_hour / divisor
            if attempted and price_node_per_hour > 0 and elapsed_s is not None
            else None
        )
        known_cost = 0.0
        known_tokens = 0
        cached_price_missing = False
        cache_write_price_missing = False
        cache_assumptions = 0
        for row in items:
            tin = row.get("known_tokens_in", row.get("tokens_in")) or 0
            tout = row.get("known_tokens_out", row.get("tokens_out")) or 0
            cached = row.get("known_cached_tokens", row.get("cached_tokens")) or 0
            written = (
                row.get("known_cache_write_tokens", row.get("cache_write_tokens")) or 0
            )
            cached_price_missing |= cached > 0 and price_cached is None
            cache_write_price_missing |= written > 0 and price_cache_write is None
            cache_assumptions += bool(
                row.get(
                    "cached_tokens_assumed_uncached", row.get("cached_tokens") is None
                )
            )
            known_cost += (
                max(0, tin - cached - written) * (price_in or 0)
                + cached * (price_cached or 0)
                + written * (price_cache_write or 0)
                + tout * (price_out or 0)
            ) / 1e6
            known_tokens += tin + tout
        rates = (price_in, price_out, price_cached, price_cache_write)
        any_price = any(rate is not None for rate in rates)
        token_priced = (
            price_in is not None
            and price_out is not None
            and not cached_price_missing
            and not cache_write_price_missing
        )
        cost_status = (
            "NO-COMPLETED-TASKS"
            if not completed
            else "UNPRICED"
            if not any_price
            else "INCOMPLETE_USAGE"
            if usage_missing
            else "INCOMPLETE_PRICING"
            if not token_priced
            else "PRICED"
        )
        cost_per_task = known_cost / attempted if cost_status == "PRICED" else None
        throughput = (
            sum(tokens) / elapsed_s
            if attempted
            and not output_usage_missing
            and elapsed_s is not None
            and elapsed_s > 0
            else None
        )
        rows.append(
            {
                "workload": name,
                "tasks": len(task_ids) if task_ids else attempted,
                "attempts": attempted,
                "scheduled": len(scheduled),
                "not_dispatched": not_dispatched,
                "deadline_truncated": deadline_truncated,
                "requirement_invalid": sum(
                    bool(r.get("requirement_invalid")) for r in items
                ),
                "valid": len(valid),
                "accuracy_all": round(len(passed) / divisor, 4) if attempted else None,
                "accuracy_valid": round(len(passed) / len(valid), 4) if valid else None,
                "accuracy_spread": _rounded(_spread(by_repeat_acc), 4),
                "time_per_task_s": (
                    _rounded(statistics.median(times), 3)
                    if times and not time_missing
                    else None
                ),
                "time_per_task_mean_s": (
                    _rounded(statistics.mean(times), 3)
                    if times and not time_missing
                    else None
                ),
                "completed": len(completed),
                "failed": attempted - len(completed),
                "failed_attempt_time_mean_s": _rounded(statistics.mean(failed_times), 3)
                if failed_times
                else None,
                "failed_attempt_time_p50_s": _rounded(
                    statistics.median(failed_times), 3
                )
                if failed_times
                else None,
                "time_missing": time_missing,
                "time_per_task_spread_s": _rounded(_spread(by_repeat_time), 3),
                "censored": sum(bool(r.get("timed_out")) for r in items),
                "derived_time_per_task_s": _rounded(derived, 3),
                "derived_label": derived_label,
                "output_speed_mean_tok_s": _rounded(speed_mean, 3),
                "output_speed_p50_tok_s": _rounded(speed_p50, 3),
                "task_level_output_speed_tok_s": _rounded(speed_mean, 3),
                "known_output_speed_mean_tok_s": (
                    _rounded(statistics.mean(speeds), 3) if speeds else None
                ),
                "known_output_speed_p50_tok_s": (
                    _rounded(statistics.median(speeds), 3) if speeds else None
                ),
                "speed_missing": speed_missing,
                "speed_excluded": speed_excluded,
                "throughput_tok_s": _rounded(throughput, 3),
                "throughput_usage_missing": output_usage_missing,
                "aa_output_speed_tok_s": aa_output_speed,
                "decode_tok_s": (
                    _rounded(statistics.median(decode_speeds), 3)
                    if decode_speeds
                    else None
                ),
                "endpoint_failures": endpoint_errors,
                "endpoint_error_rate": round(endpoint_errors / divisor, 4)
                if attempted
                else None,
                "error_rate": round(endpoint_errors / divisor, 4)
                if attempted
                else None,
                "http_429": http_429,
                "http_429_rate": round(http_429 / divisor, 4) if attempted else None,
                "check_invalid": check_invalid,
                "cost_per_task_usd": _rounded(cost_per_task, 12),
                "cost_label": "TOKEN_USAGE",
                "cost_status": cost_status,
                "time_per_task_kind": "DIAGNOSTIC-NOT-AA(clean-request-spans)",
                "cost_denominator": "attempted (AA unspecified)",
                "priced": cost_status == "PRICED",
                "known_cost_per_task_usd": (
                    _rounded(known_cost / divisor, 12)
                    if any_price and attempted
                    else None
                ),
                "known_cost_label": "LOWER_BOUND(token usage)",
                "compute_cost_per_task_usd": _rounded(compute_cost, 12),
                "compute_cost_label": "NOT-AA(compute cost)",
                "cost_per_mtok_usd": (
                    _rounded(known_cost / known_tokens * 1e6, 9)
                    if cost_status == "PRICED" and known_tokens
                    else None
                ),
                "token_priced": token_priced,
                "usage_missing": usage_missing,
                "failed_requests_priced_at": 0,
                "failed_requests_without_usage": failed_unreported,
                "cached_tokens_assumed_uncached": cache_assumptions,
                "truncated": sum(r.get("finish_reason") == "length" for r in valid),
                "cap_hits": sum(r.get("cap_hit") is True for r in valid),
                "cap_hit_missing": sum(r.get("cap_hit") is None for r in valid),
                "cap_hit_rate": (
                    sum(r.get("cap_hit") is True for r in valid)
                    / sum(r.get("cap_hit") is not None for r in valid)
                    if any(r.get("cap_hit") is not None for r in valid)
                    else None
                ),
                "short_answer": sum(r.get("short_answer") is True for r in items),
                "turns_per_task": (
                    _rounded(statistics.median(turn_counts), 2) if turn_counts else None
                ),
                "repeats": observed_repeats,
                "concurrency": cell_concurrency,
                "workload_elapsed_s": _rounded(elapsed_s, 3),
            }
        )
    concurrencies = sorted({r["concurrency"] for r in rows}) or [concurrency]
    return {
        "concurrency": concurrencies[0] if len(concurrencies) == 1 else concurrencies,
        "concurrencies": concurrencies,
        "rows": rows,
    }


def verdict_lines(summary: dict) -> list[str]:
    lines = []
    for row in summary["rows"]:
        if row.get("not_run"):
            lines.append(
                f"SUITE: workload={row['workload']} concurrency={row['concurrency']} "
                f"NOT-RUN status={row['status']} dataset={row['dataset']}"
            )
            continue
        check_invalid = row.get("check_invalid", 0)
        if check_invalid * 10 > row["attempts"]:
            lines.append(
                f"SUITE-WARN: workload={row['workload']} "
                f"check_invalid={check_invalid}/{row['attempts']} "
                f"concurrency={row.get('concurrency')}"
            )
        rate = row.get("endpoint_error_rate")
        rate_text = "n/a" if rate is None else f"{rate:.4f}"
        acc_all = "n/a" if row["accuracy_all"] is None else f"{row['accuracy_all']:.4f}"
        acc_valid = (
            "n/a" if row["accuracy_valid"] is None else f"{row['accuracy_valid']:.4f}"
        )
        acc_spread = row.get("accuracy_spread")
        acc_spread_text = "n/a" if acc_spread is None else f"{acc_spread:.4f}"
        t = (
            "n/a"
            if row["time_per_task_s"] is None
            else f"{row['time_per_task_s']:.3f}s"
        )
        t_mean = row.get("time_per_task_mean_s")
        t_mean_text = "n/a" if t_mean is None else f"{t_mean:.3f}s"
        t_spread = row.get("time_per_task_spread_s")
        t_spread_text = "n/a" if t_spread is None else f"{t_spread:.3f}s"
        speed_mean = row.get("output_speed_mean_tok_s")
        speed_mean_text = "n/a" if speed_mean is None else f"{speed_mean:.3f}"
        speed_p50 = row.get("output_speed_p50_tok_s")
        speed_p50_text = "n/a" if speed_p50 is None else f"{speed_p50:.3f}"
        throughput = row.get("throughput_tok_s")
        throughput_text = "n/a" if throughput is None else f"{throughput:.3f}"
        d = row.get("derived_time_per_task_s")
        d_text = "n/a" if d is None else f"{d:.3f}s"
        derived_label = row.get("derived_label") or "NOT-AA(no usage)"
        decode = row.get("decode_tok_s")
        decode_text = "n/a" if decode is None else f"{decode:.1f}tok/s"
        turns = row.get("turns_per_task")
        turns_text = "n/a" if turns is None else f"{turns:.2f}"
        c = (
            row.get("cost_status", "UNPRICED")
            if row.get("cost_per_task_usd") is None
            else f"${row['cost_per_task_usd']:.12f}"
        )
        cap_rate = row.get("cap_hit_rate")
        cap_rate_text = "n/a" if cap_rate is None else f"{cap_rate:.4f}"
        cost_denominator = row.get("cost_denominator", "attempted (AA unspecified)")
        measured = (
            "NO-COMPLETED-TASKS"
            if not row.get("completed", row["valid"])
            else "PARTIAL-CELL-DIAGNOSTIC-NOT-AA(clean-request-spans)"
            if row.get("status") == "TRUNCATED-BY-DEADLINE"
            else "FAILED-CELL-DIAGNOSTIC-NOT-AA(clean-request-spans)"
            if row.get("status") == "FAILED"
            else "DIAGNOSTIC-NOT-AA(clean-request-spans)"
        )
        lines.append(
            f"SUITE: workload={row['workload']} "
            f"status={row.get('status', 'DIAGNOSTIC')} "
            f"accuracy_all={acc_all} "
            f"accuracy_valid={acc_valid} acc_spread={acc_spread_text} "
            f"time_per_task={t} time_per_task_p50={t} "
            f"time_per_task_mean={t_mean_text} {measured} "
            f"completed={row.get('completed', row['valid'])} "
            f"failed={row.get('failed', row['attempts'] - row['valid'])} "
            f"cost_per_task={c} {row.get('cost_label')} "
            f"cost_denominator={cost_denominator} "
            f"failed_requests_priced_at={row.get('failed_requests_priced_at', 0)} "
            f"error_rate={rate_text} http_429={row.get('http_429', 0)} "
            f"throughput_tok_s={throughput_text} "
            f"output_speed_p50_tok_s={speed_p50_text} "
            f"output_speed_mean_tok_s={speed_mean_text} "
            f"speed_missing={row.get('speed_missing', 0)} "
            f"speed_excluded={row.get('speed_excluded', 0)} "
            f"time_missing={row.get('time_missing', 0)} "
            f"usage_missing={row.get('usage_missing', 0)} "
            f"throughput_usage_missing={row.get('throughput_usage_missing', 0)} "
            f"cached_tokens_assumed_uncached="
            f"{row.get('cached_tokens_assumed_uncached', 0)} "
            f"censored={row.get('censored', 0)} "
            f"short_answer={row.get('short_answer', 0)} "
            f"derived_time_per_task={d_text} {derived_label} "
            f"decode_tok_s={decode_text} time_spread={t_spread_text} "
            f"truncated={row.get('truncated', 0)} turns_per_task={turns_text} "
            f"valid={row['valid']}/{row['attempts']} tasks={row['tasks']} "
            f"repeats={row['repeats']} "
            f"not_dispatched={row.get('not_dispatched', 0)} "
            f"deadline_truncated={row.get('deadline_truncated', 0)} "
            f"requirement_invalid={row.get('requirement_invalid', 0)} "
            f"cap_hit_rate={cap_rate_text} "
            f"cap_hit_missing={row.get('cap_hit_missing', 0)} "
            f"concurrency={row.get('concurrency')}"
        )
        if row.get("token_priced") and row.get("cost_per_mtok_usd") is not None:
            lines.append(
                f"SUITE-COST: workload={row['workload']} "
                f"cost_per_mtok=${row['cost_per_mtok_usd']:.9f} TOKEN_USAGE "
                f"concurrency={row.get('concurrency')}"
            )
        if row.get("compute_cost_per_task_usd") is not None:
            lines.append(
                f"SUITE-COMPUTE: workload={row['workload']} "
                f"cost_per_task=${row['compute_cost_per_task_usd']:.12f} "
                f"NOT-AA(compute cost) concurrency={row.get('concurrency')}"
            )
    return lines


# ---------------------------------------------------------------- io
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def sha256_gzip_content(path: Path) -> str:
    """SHA256 of the uncompressed stream, alongside the compressed-file hash."""
    digest = hashlib.sha256()
    with gzip.open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def resolve_dataset_path(
    workload: dict, root: Path, suite_path: Path | None = None
) -> Path:
    """Anchor repository paths at the checkout; allow suite-local custom datasets."""
    path = Path(workload["dataset"])
    if path.is_absolute():
        return path
    if path.parts[:2] == ("tools", "benchsuite"):
        starts = [suite_path.resolve().parent] if suite_path is not None else []
        starts.extend([root.resolve(), Path(__file__).resolve().parents[2]])
        for start in starts:
            for parent in (start, *start.parents):
                if (parent / "tools/benchsuite").is_dir():
                    return parent / path
    candidate = root / path
    if candidate.exists() or suite_path is None:
        return candidate
    local = suite_path.resolve().parent / path
    return local if local.exists() else candidate


def load_workload(
    workload: dict, root: Path, suite_path: Path | None = None
) -> list[dict]:
    path = resolve_dataset_path(workload, root, suite_path)
    if not path.exists():
        return []
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            lines = handle.read().splitlines()
    else:
        lines = path.read_text().splitlines()
    tasks = [json.loads(line) for line in lines if line.strip()]
    return tasks[: workload.get("tasks", len(tasks))]


def _token_count(usage: dict | None, key: str) -> int | None:
    """Return the reported count, or None when usage left it out rather than guess."""
    if usage is None or usage.get(key) is None:
        return None
    return int(usage[key])


class EndpointError(RuntimeError):
    """A failed request with its observed timing and any reported usage."""

    def __init__(
        self,
        message: str,
        *,
        completion=None,
        timed_out=False,
        client_timed_out=None,
        http_status=None,
        endpoint_failure=True,
        http_error_body=None,
        http_error_body_truncated=False,
    ):
        super().__init__(message)
        self.completion = completion
        self.timed_out = timed_out
        self.client_timed_out = (
            timed_out and http_status != 408
            if client_timed_out is None
            else client_timed_out
        )
        self.http_status = http_status
        self.endpoint_failure = endpoint_failure
        self.http_error_body = http_error_body
        self.http_error_body_truncated = http_error_body_truncated


class Completion(NamedTuple):
    text: str
    tokens_in: int | None
    tokens_out: int | None
    wall_s: float
    ttft_s: float | None
    finish_reason: str | None
    tool_calls: list[dict]
    cached_tokens: int | None = None
    reasoning_tokens: int | None = None
    cache_write_tokens: int | None = None
    cached_tokens_assumed_uncached: bool = True
    usage_complete: bool = True
    reasoning_text: str = ""


def _usage_count(value) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        number = int(value)
        if number < 0 or float(value) != number:
            return None
        return number
    except (ValueError, TypeError, OverflowError):
        return None


def _completion(text, usage, wall_s, ttft_s, finish_reason, tool_calls) -> Completion:
    usage = usage or {}
    details = usage.get("prompt_tokens_details") or {}
    output_details = usage.get("completion_tokens_details") or {}
    tin = _usage_count(usage.get("prompt_tokens"))
    tout = _usage_count(usage.get("completion_tokens"))
    assumed = details.get("cached_tokens") is None
    cached = 0 if assumed else _usage_count(details.get("cached_tokens"))
    written = _usage_count(
        details.get("cache_write_tokens", details.get("created_cache_tokens"))
    )
    reasoning = _usage_count(output_details.get("reasoning_tokens"))
    valid_cache = cached is not None and (tin is None or cached <= tin)
    valid_write = (
        written is None
        or tin is None
        or (cached is not None and cached + written <= tin)
    )
    valid_reasoning = reasoning is None or tout is None or reasoning <= tout
    return Completion(
        text,
        tin if valid_cache and valid_write else None,
        tout,
        wall_s,
        ttft_s,
        finish_reason,
        tool_calls,
        cached if valid_cache else None,
        reasoning if valid_reasoning else None,
        written,
        assumed,
        tin is not None
        and tout is not None
        and valid_cache
        and valid_write
        and valid_reasoning,
    )


def _usage_row(completion: Completion) -> dict:
    complete = (
        completion.usage_complete
        and completion.tokens_in is not None
        and completion.tokens_out is not None
    )
    answer = completion.tokens_out
    verified = completion.reasoning_tokens is not None and answer is not None
    if verified:
        answer -= completion.reasoning_tokens
    return {
        "tokens_in": completion.tokens_in,
        "tokens_out": completion.tokens_out,
        "cached_tokens": completion.cached_tokens,
        "cache_write_tokens": completion.cache_write_tokens,
        "reasoning_tokens": completion.reasoning_tokens,
        "known_tokens_in": completion.tokens_in or 0,
        "known_tokens_out": completion.tokens_out or 0,
        "known_cached_tokens": completion.cached_tokens or 0,
        "known_cache_write_tokens": completion.cache_write_tokens or 0,
        "cached_tokens_assumed_uncached": completion.cached_tokens_assumed_uncached,
        "usage_complete": complete,
        "answer_tokens": answer,
        "answer_tokens_verified": verified,
        "answer_tokens_verification": "verified" if verified else "unverified",
    }


def _mark_short_answer(row: dict, settings: dict) -> None:
    minimum = settings.get("min_answer_tokens", 0)
    answer = row.get("answer_tokens")
    row["short_answer"] = answer < minimum if answer is not None else None


def _failure_fields(exc: BaseException, timeout_s: float) -> dict:
    timed_out = _is_timeout(exc)
    client_timed_out = getattr(exc, "client_timed_out", timed_out)
    completion = getattr(exc, "completion", None)
    observed = completion.wall_s if completion else 0.0
    duration = max(observed, timeout_s) if client_timed_out else observed
    fields = _usage_row(completion) if completion else {"usage_complete": False}
    endpoint_failure = getattr(exc, "endpoint_failure", True)
    fields.update(
        status="INVALID",
        passed=False,
        invalid_reason="endpoint" if endpoint_failure else "client",
        endpoint_failure=endpoint_failure,
        timed_out=timed_out,
        client_timed_out=client_timed_out,
        http_status=getattr(exc, "http_status", None),
        wall_s=observed,
        request_wall_s=observed,
        request_spans_s=[observed] if completion is not None else [],
        censored_wall_s=duration,
        observed_wall_s=observed,
        finish_reason=completion.finish_reason if completion else None,
        ttft_s=completion.ttft_s if completion else None,
        error=repr(exc)[:200],
        detail=getattr(exc, "http_error_body", None),
        http_error_body=getattr(exc, "http_error_body", None),
        http_error_body_truncated=getattr(exc, "http_error_body_truncated", False),
    )
    return fields


def _merge_tool_call(calls: dict[int, dict], delta: dict) -> None:
    """Accumulate one streamed tool-call delta, whose arguments arrive in pieces."""
    index = delta.get("index", 0)
    slot = calls.setdefault(
        index,
        {"id": None, "type": "function", "function": {"name": None, "arguments": ""}},
    )
    if delta.get("id"):
        slot["id"] = delta["id"]
    if delta.get("type"):
        slot["type"] = delta["type"]
    function = delta.get("function") or {}
    if function.get("name"):
        slot["function"]["name"] = function["name"]
    if function.get("arguments"):
        slot["function"]["arguments"] += function["arguments"]


def _normalise_tool_calls(calls) -> list[dict]:
    normalised = []
    for call in calls or []:
        if isinstance(call, dict):
            function = call.get("function")
            if isinstance(function, dict) and isinstance(
                function.get("arguments"), dict
            ):
                call = {
                    **call,
                    "function": {
                        **function,
                        "arguments": json.dumps(function["arguments"]),
                    },
                }
        normalised.append(call)
    return normalised


class _RequestClock:
    def __init__(self, on_send=None):
        self.on_send = on_send
        self.started = None
        self.last_byte = None
        self.failed_at = None

    def elapsed(self, failed=False):
        if self.started is None:
            return 0.0
        end = (
            (self.failed_at or time.monotonic())
            if failed
            else (self.last_byte or time.monotonic())
        )
        return max(0.0, end - self.started)


def _timed_opener(clock: _RequestClock):
    class TimedConnection:
        def send(self, data):
            if self.sock is None:
                self._establishing = True
                try:
                    self.connect()
                finally:
                    self._establishing = False
            if not getattr(self, "_establishing", False) and clock.started is None:
                if clock.on_send is not None:
                    clock.on_send(time.monotonic())
                clock.started = time.monotonic()
            return super().send(data)

    class HTTPConnection(TimedConnection, http.client.HTTPConnection):
        pass

    class HTTPSConnection(TimedConnection, http.client.HTTPSConnection):
        pass

    class HTTPHandler(urllib.request.HTTPHandler):
        def http_open(self, request):
            return self.do_open(HTTPConnection, request)

    class HTTPSHandler(urllib.request.HTTPSHandler):
        def https_open(self, request):
            return self.do_open(HTTPSConnection, request, context=self._context)

    return urllib.request.build_opener(HTTPHandler(), HTTPSHandler())


def _deadline_lines(response, deadline: float, clock: _RequestClock | None = None):
    """Read bounded chunks so partial lines cannot evade the request deadline."""
    pending = b""
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("whole-request deadline exceeded")
        raw = getattr(getattr(response, "fp", None), "raw", None)
        connection = getattr(raw, "_sock", None)
        if connection is not None:
            connection.settimeout(remaining)
        chunk = response.read1(65536)
        if chunk and clock is not None:
            clock.last_byte = time.monotonic()
        if time.monotonic() >= deadline:
            raise TimeoutError("whole-request deadline exceeded")
        if not chunk:
            if pending:
                yield pending
            return
        pending += chunk
        while b"\n" in pending:
            line, pending = pending.split(b"\n", 1)
            yield line


class RunBudget(NamedTuple):
    """Absolute dispatch and transport-stop times shared by every suite cell."""

    cutoff: float
    hard_stop: float

    def expired(self) -> bool:
        return time.monotonic() >= self.cutoff


class DeadlineTruncated(RuntimeError):
    def __init__(self, completion=None, dispatched=True):
        super().__init__("run deadline reached")
        self.completion = completion
        self.dispatched = dispatched


def _deadline_row(row: dict, status: str, completion=None) -> dict:
    row.update(status=status, passed=None, invalid_reason="deadline")
    if completion is not None:
        row["request_spans_s"] = [completion.wall_s]
        row.update(
            _usage_row(completion),
            wall_s=completion.wall_s,
            request_wall_s=completion.wall_s,
        )
    return row


def _isolated_completion(arguments: dict, budget: RunBudget) -> Completion:
    """Bound DNS/header waits too: a running thread cannot be cancelled safely."""
    if budget.expired():
        raise DeadlineTruncated(dispatched=False)
    process = subprocess.Popen(
        [sys.executable, "-I", "-B", str(Path(__file__).absolute()), "--_http-worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    cancelled = False
    try:
        try:
            output, error = process.communicate(
                json.dumps(arguments),
                timeout=max(0, budget.hard_stop - time.monotonic()),
            )
        except subprocess.TimeoutExpired:
            cancelled = True
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            output, error = process.communicate()
    finally:
        if process.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
    partial = None
    terminal = None
    admitted = False
    started = None
    for line in output.splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if record["kind"] == "admitted":
            admitted = True
        elif record["kind"] == "started":
            started = record["value"]
        elif record["kind"] == "snapshot":
            partial = Completion(**record["value"])
        else:
            terminal = record
    if cancelled:
        elapsed = max(0, time.monotonic() - started) if started is not None else 0
        partial = (partial or _completion("", None, elapsed, None, None, []))._replace(
            wall_s=elapsed
        )
        raise DeadlineTruncated(partial, dispatched=admitted)
    if terminal is None:
        raise EndpointError(
            f"HTTP worker failed: {error[-200:]}", endpoint_failure=False
        )
    if terminal["kind"] == "undispatched":
        raise DeadlineTruncated(dispatched=False)
    if terminal["kind"] == "completion":
        return Completion(**terminal["value"])
    raise EndpointError(
        terminal["message"],
        completion=Completion(**terminal["value"]),
        **terminal["error"],
    )


def _http_worker() -> int:
    arguments = json.load(sys.stdin)

    def emit(kind, value, **fields):
        print(json.dumps({"kind": kind, "value": value, **fields}), flush=True)

    emit("admitted", None)
    try:
        result = chat_completion(
            **arguments,
            _progress=lambda c: emit("snapshot", c._asdict()),
            _on_dispatch=lambda started: emit("started", started),
        )
        emit("completion", result._asdict())
    except DeadlineTruncated:
        emit("undispatched", None)
    except EndpointError as exc:
        emit(
            "error",
            exc.completion._asdict(),
            message=str(exc),
            error={
                "timed_out": exc.timed_out,
                "client_timed_out": exc.client_timed_out,
                "http_status": exc.http_status,
                "endpoint_failure": exc.endpoint_failure,
                "http_error_body": exc.http_error_body,
                "http_error_body_truncated": exc.http_error_body_truncated,
            },
        )
    return 0


def _api_key(name: str | None) -> str | None:
    if name is None:
        return None
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) is None:
        raise ValueError("--api-key-env must name an environment variable")
    key = os.environ.get(name)
    if key is None or not key.strip():
        raise ValueError(f"missing or empty API key environment variable: {name}")
    if "\r" in key or "\n" in key:
        raise ValueError("API key environment value contains a line break")
    return key


def _redact_secret(value, key):
    if key is None:
        return value
    if isinstance(value, str):
        forms = {key, json.dumps(key)[1:-1], json.dumps(key, ensure_ascii=False)[1:-1]}
        for form in sorted(forms, key=len, reverse=True):
            value = value.replace(form, "[REDACTED]")
        return value
    if isinstance(value, list):
        return [_redact_secret(v, key) for v in value]
    if isinstance(value, dict):
        return {
            _redact_secret(k, key): _redact_secret(v, key) for k, v in value.items()
        }
    return value


def _http_error_diagnostic(response, deadline, clock, key):
    payload = bytearray()
    incomplete = False
    try:
        while len(payload) < 65536:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("error-body deadline exceeded")
            connection = getattr(
                getattr(getattr(response, "fp", None), "raw", None), "_sock", None
            )
            if connection is not None:
                connection.settimeout(remaining)
            chunk = response.read1(min(4096, 65536 - len(payload)))
            if not chunk:
                break
            clock.last_byte = time.monotonic()
            payload.extend(chunk)
        else:
            incomplete = True
    except (OSError, http.client.HTTPException):
        incomplete = True
    finally:
        response.close()
    try:
        body = json.loads(payload)
    except ValueError:
        body = None
    text = (
        json.dumps(_redact_secret(body, key), ensure_ascii=False)
        if body is not None
        else _redact_secret(payload.decode("utf-8", "replace"), key)
    )
    encoded = text.encode("utf-8")
    diagnostic = encoded[:1024].decode("utf-8", "ignore")
    usage = body.get("usage") if isinstance(body, dict) else None
    return diagnostic, incomplete or len(encoded) > 1024, usage


def chat_completion(
    url: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    timeout_s: float,
    tools: list[dict] | None = None,
    settings: dict | None = None,
    budget: RunBudget | None = None,
    api_key_env: str | None = None,
    _progress=None,
    _on_dispatch=None,
    _dispatch_cutoff: float | None = None,
) -> Completion:
    """Stream one completion, preserving failure timing and reported token usage."""
    if budget is not None:
        return _isolated_completion(
            dict(
                url=url,
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                timeout_s=timeout_s,
                tools=tools,
                settings=settings,
                api_key_env=api_key_env,
                _dispatch_cutoff=budget.cutoff,
            ),
            budget,
        )
    settings = settings or {}
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": settings.get("temperature", 0),
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if settings.get("top_p") is not None:
        payload["top_p"] = settings["top_p"]
    if settings.get("reasoning_effort", "default") != "default":
        payload["reasoning_effort"] = settings["reasoning_effort"]
    if tools:
        payload["tools"] = tools
    key = _api_key(api_key_env)
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "superinfer-benchsuite/1.0",
    }
    if key is not None:
        headers["Authorization"] = "Bearer " + key
    request = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers=headers,
    )
    clock = _RequestClock(_on_dispatch)
    opener = _timed_opener(clock)
    started = time.monotonic()
    parts: list[str] = []
    reasoning_parts: list[str] = []
    raw: list[str] = []
    usage: dict | None = None
    ttft = None
    finish_reason = None
    streamed_calls: dict[int, dict] = {}
    calls = []

    def snapshot(failed=False) -> Completion:
        return _completion(
            "".join(parts),
            usage,
            clock.elapsed(failed),
            ttft,
            finish_reason,
            calls or [streamed_calls[i] for i in sorted(streamed_calls)],
        )._replace(reasoning_text="".join(reasoning_parts))

    if _dispatch_cutoff is not None and time.monotonic() >= _dispatch_cutoff:
        raise DeadlineTruncated(dispatched=False)
    try:
        with opener.open(request, timeout=timeout_s) as response:
            received_lines = []
            read_error = None
            try:
                for raw_line in _deadline_lines(response, started + timeout_s, clock):
                    received_lines.append((raw_line, clock.last_byte))
                    if raw_line.strip() == b"data: [DONE]":
                        break
            except Exception as exc:
                clock.failed_at = time.monotonic()
                read_error = exc
            for raw_line, received_at in received_lines:
                line = raw_line.decode("utf-8", "replace").strip()
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    raw.append(line)
                    continue
                data = line[len("data:") :].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = _redact_secret(json.loads(data), key)
                except ValueError:
                    continue
                if chunk.get("usage") is not None:
                    usage = chunk["usage"]
                    if _progress is not None:
                        _progress(
                            snapshot()._replace(
                                text="", tool_calls=[], reasoning_text=""
                            )
                        )
                if chunk.get("error") is not None:
                    raise EndpointError(f"stream error: {chunk['error']}")
                for choice in chunk.get("choices") or []:
                    if choice.get("finish_reason"):
                        finish_reason = choice["finish_reason"]
                    delta = choice.get("delta") or {}
                    if delta_has_output(delta) and ttft is None:
                        ttft = (received_at or time.monotonic()) - (
                            clock.started or started
                        )
                        if _progress is not None:
                            _progress(
                                snapshot()._replace(
                                    text="", tool_calls=[], reasoning_text=""
                                )
                            )
                    if delta.get("content"):
                        parts.append(delta["content"])
                    reason = delta.get("reasoning_content") or delta.get("reasoning")
                    if isinstance(reason, str):
                        reasoning_parts.append(reason)
                    for call in delta.get("tool_calls") or []:
                        if isinstance(call, dict):
                            _merge_tool_call(streamed_calls, call)
            if read_error is not None:
                raise read_error
        calls = [streamed_calls[i] for i in sorted(streamed_calls)]
        if not parts and not calls and raw:
            body = _redact_secret(json.loads("".join(raw)), key)
            if body.get("usage") is not None:
                usage = body["usage"]
            if body.get("error") is not None:
                raise EndpointError(f"endpoint error: {body['error']}")
            choice = (body.get("choices") or [{}])[0]
            finish_reason = choice.get("finish_reason") or finish_reason
            message = choice.get("message") or {}
            parts = [message.get("content") or ""]
            reason = message.get("reasoning_content") or message.get("reasoning")
            if isinstance(reason, str):
                reasoning_parts = [reason]
            calls = _normalise_tool_calls(message.get("tool_calls"))
            ttft = None
        return snapshot()
    except Exception as exc:
        status = exc.code if isinstance(exc, urllib.error.HTTPError) else None
        error_body = None
        error_body_truncated = False
        if isinstance(exc, urllib.error.HTTPError):
            error_body, error_body_truncated, error_usage = _http_error_diagnostic(
                exc, started + timeout_s, clock, key
            )
            if error_usage is not None:
                usage = error_usage
        endpoint_failure = status is None or status in (408, 429) or status >= 500
        raise EndpointError(
            _redact_secret(f"{type(exc).__name__}: {exc}", key),
            completion=snapshot(failed=_is_timeout(exc)),
            timed_out=_is_timeout(exc) or status == 408,
            client_timed_out=_is_timeout(exc),
            http_status=status,
            endpoint_failure=endpoint_failure,
            http_error_body=error_body,
            http_error_body_truncated=error_body_truncated,
        ) from exc


def _messages(task: dict) -> list[dict]:
    if task.get("messages") is not None:
        return task["messages"]
    return [{"role": "user", "content": task["prompt"]}]


def _record_completion(
    row: dict, completion: Completion, max_tokens: int, complete=True
):
    cap_hit = (
        True
        if completion.finish_reason == "length"
        else completion.tokens_out >= max_tokens
        if completion.tokens_out is not None
        else None
    )
    row["request_cap_hits"].append(cap_hit)
    row["_answers"].append(
        dict(
            answer_text=completion.text,
            reasoning_text=completion.reasoning_text,
            tool_calls=completion.tool_calls,
            finish_reason=completion.finish_reason,
            max_tokens=max_tokens,
            cap_hit=cap_hit,
            capture_complete=complete,
            prompt_tokens=completion.tokens_in,
            cached_tokens=completion.cached_tokens,
            completion_tokens=completion.tokens_out,
            reasoning_tokens=completion.reasoning_tokens,
        )
    )


def _new_row(workload: dict, index: int, repeat: int) -> dict:
    return {
        "workload": workload["name"],
        "task": index,
        "repeat": repeat,
        "status": "VALID",
        "passed": False,
        "wall_s": 0.0,
        "request_wall_s": 0.0,
        "request_spans_s": [],
        "request_cap_hits": [],
        "cap_hit": None,
        "_answers": [],
        "tool_time_s": 0.0,
        "parent_wall_s": 0.0,
        "reasoning_tokens": None,
        "cached_tokens": None,
        "usage_complete": False,
        "endpoint_failure": False,
        "http_status": None,
        "known_tokens_in": 0,
        "known_tokens_out": 0,
        "known_cached_tokens": 0,
        "known_cache_write_tokens": 0,
        "cached_tokens_assumed_uncached": True,
        "answer_tokens": None,
        "answer_tokens_verified": False,
        "short_answer": None,
        "ttft_s": None,
        "tokens_in": None,
        "tokens_out": None,
        "finish_reason": None,
    }


def _requirement_problems(task: dict, grader_python: str = sys.executable) -> list[str]:
    return [
        f"{spec}: {problem}"
        for spec in task.get("requires") or []
        if (problem := requirement_problem(spec, grader_python)) is not None
    ]


def _is_timeout(exc: BaseException) -> bool:
    if getattr(exc, "timed_out", False) or isinstance(
        exc, (TimeoutError, socket.timeout)
    ):
        return True
    reason = getattr(exc, "reason", None)
    return isinstance(reason, (TimeoutError, socket.timeout))


def _parse_tool_call(call) -> tuple[str, dict]:
    """Validate a returned tool call; ToolError means the model produced junk."""
    if not isinstance(call, dict):
        raise ToolError("tool call is not an object")
    function = call.get("function")
    if not isinstance(function, dict):
        raise ToolError("tool call has no function")
    name = function.get("name")
    arguments = function.get("arguments", "")
    if not isinstance(name, str) or not name:
        raise ToolError("tool call has no function name")
    if not isinstance(arguments, str):
        raise ToolError("tool arguments are not a string")
    try:
        parsed = json.loads(arguments or "{}")
    except ValueError as exc:
        raise ToolError(f"arguments are not JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ToolError("arguments must be a JSON object")
    return name, parsed


def run_tool_task(
    workload: dict,
    task: dict,
    index: int,
    repeat: int,
    url: str,
    model: str,
    max_tokens: int,
    timeout_s: int,
    max_turns: int,
    settings: dict | None = None,
    stop_event: threading.Event | None = None,
    budget: RunBudget | None = None,
    api_key_env: str | None = None,
) -> dict:
    """Drive a tool loop against a simulated environment and score the final state."""
    settings = settings or {}
    row = _new_row(workload, index, repeat)
    row.update(turns=0, turn_ttft_s=[])
    expected = task.get("expected_state")
    if not isinstance(expected, dict):
        row.update(
            status="INVALID",
            invalid_reason="check",
            detail="task has no expected_state",
        )
        return row
    try:
        environment = new_environment(
            task["environment"]["kind"], task["environment"].get("state") or {}
        )
    except (KeyError, ToolError) as exc:
        row.update(
            status="INVALID", invalid_reason="check", detail=f"environment: {exc}"
        )
        return row

    messages = _messages(task)
    tools = task.get("tools") or []
    wall_total = 0.0
    task_started = time.monotonic()
    request_spans = []
    tool_time = 0.0
    reasoning_total = 0
    reasoning_complete = True
    totals = {
        key: 0
        for key in (
            "known_tokens_in",
            "known_tokens_out",
            "known_cached_tokens",
            "known_cache_write_tokens",
        )
    }
    usage_complete = True
    cached_assumed = False
    last_completion = None
    turn_ttft = []
    finish_reasons = []
    turns = 0

    def add_usage(completion):
        nonlocal usage_complete, cached_assumed, last_completion
        nonlocal reasoning_total, reasoning_complete
        reasoning_complete = (
            reasoning_complete and completion.reasoning_tokens is not None
        )
        reasoning_total += completion.reasoning_tokens or 0
        last_completion = completion
        values = _usage_row(completion)
        usage_complete = usage_complete and values["usage_complete"]
        cached_assumed = cached_assumed or values["cached_tokens_assumed_uncached"]
        for key in totals:
            totals[key] += values[key]

    def finish_row(**fields) -> None:
        final = (
            _usage_row(last_completion)
            if last_completion and not last_completion.tool_calls
            else {}
        )
        row.update(
            wall_s=wall_total,
            request_wall_s=wall_total,
            request_spans_s=list(request_spans),
            tool_time_s=tool_time,
            parent_wall_s=max(0.0, time.monotonic() - task_started),
            reasoning_tokens=reasoning_total
            if reasoning_complete and last_completion
            else None,
            ttft_s=turn_ttft[0] if turn_ttft else None,
            turns=turns,
            turn_ttft_s=turn_ttft,
            tokens_in=totals["known_tokens_in"]
            if usage_complete and last_completion
            else None,
            tokens_out=totals["known_tokens_out"]
            if usage_complete and last_completion
            else None,
            cached_tokens=totals["known_cached_tokens"],
            cache_write_tokens=totals["known_cache_write_tokens"],
            cached_tokens_assumed_uncached=cached_assumed,
            usage_complete=usage_complete and last_completion is not None,
            answer_tokens=final.get("answer_tokens"),
            answer_tokens_verified=final.get("answer_tokens_verified", False),
            answer_tokens_verification=final.get(
                "answer_tokens_verification", "unverified"
            ),
            finish_reason=(
                "length"
                if "length" in finish_reasons
                else finish_reasons[-1]
                if finish_reasons
                else None
            ),
            **totals,
            **fields,
        )
        _mark_short_answer(row, settings)

    hit_max_turns = False
    while True:
        if stop_event is not None and stop_event.is_set():
            finish_row(status="INVALID", invalid_reason="interrupted", passed=False)
            return row
        if budget is not None and budget.expired():
            finish_row(
                status="TRUNCATED" if turns else "NOT-DISPATCHED",
                invalid_reason="deadline",
                passed=None,
            )
            return row
        if turns >= max_turns:
            hit_max_turns = True
            break
        try:
            completion = chat_completion(
                url,
                model,
                messages,
                max_tokens,
                timeout_s,
                tools,
                settings=settings,
                **({"api_key_env": api_key_env} if api_key_env is not None else {}),
                **({"budget": budget} if budget is not None else {}),
            )
        except DeadlineTruncated as exc:
            if exc.completion is not None:
                _record_completion(row, exc.completion, max_tokens, complete=False)
                add_usage(exc.completion)
                wall_total += exc.completion.wall_s
                request_spans.append(exc.completion.wall_s)
            finish_row(
                status="TRUNCATED" if turns or exc.dispatched else "NOT-DISPATCHED",
                invalid_reason="deadline",
                passed=None,
            )
            return row
        except Exception as exc:  # Preserve prior turns and failed-request usage.
            failure = _failure_fields(exc, timeout_s)
            wall_total += failure["request_wall_s"]
            request_spans.append(failure["request_wall_s"])
            partial = getattr(exc, "completion", None)
            if partial is not None:
                _record_completion(row, partial, max_tokens, complete=False)
                add_usage(partial)
            else:
                usage_complete = False
            finish_row(
                status="INVALID",
                invalid_reason=failure["invalid_reason"],
                endpoint_failure=failure["endpoint_failure"],
                timed_out=failure["timed_out"],
                client_timed_out=failure["client_timed_out"],
                http_status=failure["http_status"],
                error=failure["error"],
                detail=failure["detail"],
                http_error_body=failure["http_error_body"],
                http_error_body_truncated=failure["http_error_body_truncated"],
            )
            return row
        turns += 1
        _record_completion(row, completion, max_tokens)
        wall_total += completion.wall_s
        request_spans.append(completion.wall_s)
        turn_ttft.append(completion.ttft_s)
        add_usage(completion)
        if completion.finish_reason:
            finish_reasons.append(completion.finish_reason)

        if not completion.tool_calls:
            break
        calls = []
        for position, call in enumerate(completion.tool_calls):
            if isinstance(call, dict) and not call.get("id"):
                call = {**call, "id": f"call_{turns}_{position}"}
            calls.append(call)
        messages = [
            *messages,
            {
                "role": "assistant",
                "content": completion.text or None,
                "tool_calls": calls,
            },
        ]
        for call in calls:
            try:
                name, arguments = _parse_tool_call(call)
                tool_started = time.monotonic()
                try:
                    observation = environment.execute(name, arguments)
                finally:
                    tool_time += time.monotonic() - tool_started
                content = json.dumps(observation, sort_keys=True)
            except ToolError as exc:
                content = json.dumps({"error": str(exc)}, sort_keys=True)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.get("id") if isinstance(call, dict) else None,
                    "content": content,
                }
            )

    final_state = environment.state()
    try:
        passed = score_state_match(json.dumps(final_state), expected)
    except Exception as exc:  # a bad check must not kill the run
        finish_row(
            status="INVALID",
            invalid_reason="check",
            detail=f"scorer error: {type(exc).__name__}: {exc}",
        )
        return row
    detail = ""
    if not passed:
        mismatch = f"state mismatch: {json.dumps(final_state, sort_keys=True)[:200]}"
        detail = f"max_turns ({max_turns}); {mismatch}" if hit_max_turns else mismatch
    finish_row(passed=bool(passed), detail=detail)
    return row


def run_workload(
    workload: dict,
    tasks: list[dict],
    url: str,
    model: str,
    root: Path,
    default_max_tokens: int,
    timeout_s: int,
    repeats: int,
    default_max_turns: int = 16,
    concurrency: int = 1,
    on_row=None,
    settings: dict | None = None,
    stop_event: threading.Event | None = None,
    budget: RunBudget | None = None,
    grader_python: str = sys.executable,
    on_answer=None,
    task_indices: list[int] | None = None,
    api_key_env: str | None = None,
) -> list[dict]:
    """Attempt tasks concurrently, returning rows in (repeat, task) order.

    `on_row` is called once per finished row in completion order, so a long run can
    write results as they arrive instead of losing them if it is interrupted.
    """
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    scorer_name = workload["scorer"]
    multi_step = workload.get("kind") == "multi-step"
    settings = {
        "temperature": workload.get("temperature", 0),
        "reasoning_effort": workload.get("reasoning_effort", "default"),
        "top_p": workload.get("top_p"),
        "min_answer_tokens": workload.get("min_answer_tokens", 0),
        **(settings or {}),
    }
    stop_event = stop_event or threading.Event()

    def run_attempt(repeat: int, index: int, task: dict) -> dict:
        max_tokens = task.get("max_tokens", default_max_tokens)
        row = _new_row(workload, index, repeat)
        parent_started = time.monotonic()
        if budget is not None and budget.expired():
            return _deadline_row(row, "NOT-DISPATCHED")
        problems = _requirement_problems(task, grader_python)
        if problems:
            row.update(
                status="INVALID",
                requirement_invalid=True,
                invalid_reason="check",
                detail="requires: " + "; ".join(problems),
            )
            return row
        if multi_step:
            max_turns = task.get("max_turns", default_max_turns)
            return run_tool_task(
                workload,
                task,
                index,
                repeat,
                url,
                model,
                max_tokens,
                timeout_s,
                max_turns,
                settings=settings,
                stop_event=stop_event,
                budget=budget,
                api_key_env=api_key_env,
            )

        try:
            completion = chat_completion(
                url,
                model,
                _messages(task),
                max_tokens,
                timeout_s,
                settings=settings,
                **({"api_key_env": api_key_env} if api_key_env is not None else {}),
                **({"budget": budget} if budget is not None else {}),
            )
        except DeadlineTruncated as exc:
            if exc.completion is not None:
                _record_completion(row, exc.completion, max_tokens, complete=False)
            return _deadline_row(
                row, "TRUNCATED" if exc.dispatched else "NOT-DISPATCHED", exc.completion
            )
        except Exception as exc:
            partial = getattr(exc, "completion", None)
            if partial is not None:
                _record_completion(row, partial, max_tokens, complete=False)
            row.update(_failure_fields(exc, timeout_s))
            row["parent_wall_s"] = time.monotonic() - parent_started
            return row
        _record_completion(row, completion, max_tokens)
        row.update(
            **_usage_row(completion),
            request_spans_s=[completion.wall_s],
            parent_wall_s=time.monotonic() - parent_started,
            wall_s=completion.wall_s,
            request_wall_s=completion.wall_s,
            ttft_s=completion.ttft_s,
            finish_reason=completion.finish_reason,
        )
        _mark_short_answer(row, settings)

        try:
            if scorer_name == "test-pass":
                ran, passed, detail = check_test_pass(
                    task, completion.text, grader_python
                )
                if not ran:
                    row.update(status="INVALID", invalid_reason="check", detail=detail)
                    return row
            else:
                passed = SCORERS[scorer_name](
                    completion.text,
                    task["reference"],
                    root,
                    task,
                    completion.finish_reason,
                )
                detail = "" if passed else completion.text[:200]
        except Exception as exc:  # a broken check is the harness's fault, not a hang
            row.update(
                status="INVALID",
                invalid_reason="check",
                detail=f"scorer error: {type(exc).__name__}: {exc}",
            )
            return row
        row.update(passed=bool(passed), detail=detail)
        return row

    results: dict[tuple[int, int], dict] = {}
    attempts = iter(
        (repeat, index, task)
        for repeat in range(repeats)
        for index, task in enumerate(tasks)
    )

    def record(repeat, index, row):
        row = _redact_secret(row, _api_key(api_key_env))
        row["concurrency"] = concurrency
        row["task"] = task_indices[index] if task_indices is not None else index
        row["task_id"] = tasks[index].get("id")
        hits = row["request_cap_hits"]
        row["cap_hit"] = (
            True
            if any(hit is True for hit in hits)
            else (False if hits and all(hit is False for hit in hits) else None)
        )
        row.update(
            c=concurrency,
            correct=None
            if row["status"] in ("NOT-DISPATCHED", "TRUNCATED")
            else bool(row["passed"]),
            prompt_tokens=row.get("tokens_in"),
            completion_tokens=row.get("tokens_out"),
        )
        row["wall_s"] = row["request_wall_s"] = sum(row["request_spans_s"])
        row["evaluation"] = {
            **settings,
            "max_tokens": tasks[index].get("max_tokens", default_max_tokens),
        }
        requests = row.pop("_answers")
        if on_answer is not None:
            on_answer(
                dict(
                    workload=row["workload"],
                    c=concurrency,
                    task=row["task"],
                    task_id=row["task_id"],
                    repeat=repeat,
                    status=row["status"],
                    correct=row["correct"],
                    requests=requests,
                    http_error_body=row.get("http_error_body"),
                    http_error_body_truncated=row.get(
                        "http_error_body_truncated", False
                    ),
                    capture_complete=(
                        row["status"] not in ("NOT-DISPATCHED", "TRUNCATED")
                        and bool(requests)
                        and all(r["capture_complete"] for r in requests)
                    ),
                )
            )
        results[(repeat, index)] = row
        if on_row is not None:
            on_row(row)

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = {}

        def replenish():
            while len(futures) < concurrency and not stop_event.is_set():
                if budget is not None and budget.expired():
                    for repeat, index, _task in attempts:
                        record(
                            repeat,
                            index,
                            _deadline_row(
                                _new_row(workload, index, repeat), "NOT-DISPATCHED"
                            ),
                        )
                    break
                attempt = next(attempts, None)
                if attempt is None:
                    break
                repeat, index, task = attempt
                futures[executor.submit(run_attempt, repeat, index, task)] = (
                    repeat,
                    index,
                )

        replenish()
        while futures:
            finished, _ = wait(futures, timeout=0.05, return_when=FIRST_COMPLETED)
            for future in finished:
                repeat, index = futures.pop(future)
                if future.cancelled():
                    continue
                try:
                    row = future.result()
                except Exception as exc:
                    row = _new_row(workload, index, repeat)
                    row.update(
                        status="INVALID",
                        invalid_reason="check",
                        detail=f"attempt error: {type(exc).__name__}: {exc}",
                    )
                record(repeat, index, row)
            if stop_event.is_set():
                for future in futures:
                    future.cancel()
            else:
                replenish()
    return [results[key] for key in sorted(results)]


def start_notify(out: Path, enabled: bool) -> subprocess.Popen | None:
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


_SETTING_DEFAULTS = {
    "temperature": 0,
    "top_p": None,
    "reasoning_effort": "default",
    "max_tokens": 32768,
    "min_answer_tokens": 0,
}
_PRICE_KEYS = (
    "price_input_per_mtok",
    "price_cached_input_per_mtok",
    "price_output_per_mtok",
    "price_cache_write_per_mtok",
)


def parse_concurrencies(text: str) -> list[int]:
    try:
        levels = [int(part.strip()) for part in text.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "concurrency must be positive integers"
        ) from exc
    if not levels or any(level < 1 for level in levels):
        raise argparse.ArgumentTypeError("concurrency must be at least 1")
    if len(set(levels)) != len(levels):
        raise argparse.ArgumentTypeError("concurrency levels must be distinct")
    return levels


def resolve_settings(suite: dict, workload: dict, args) -> dict:
    profile_name = args.profile or suite.get("profile", "default")
    profiles = suite.get("profiles") or {"default": {}}
    if profile_name not in profiles:
        raise ValueError(f"unknown evaluation profile: {profile_name}")
    profile = profiles[profile_name]
    resolved = dict(_SETTING_DEFAULTS)
    sources = dict.fromkeys(resolved, "legacy")
    layers = [("profile", profile), ("suite", suite), ("workload", workload)]
    if args.profile is not None:
        layers.append(("CLI profile", profile))
    layers.append(
        (
            "CLI",
            {
                key: value
                for key in resolved
                if (value := getattr(args, key, None)) is not None
            },
        )
    )
    for source, layer in layers:
        for key in resolved:
            if key in layer and (layer[key] is not None or key == "top_p"):
                resolved[key] = layer[key]
                sources[key] = source
    temperature = resolved["temperature"]
    top_p = resolved["top_p"]
    if (
        not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or not 0 <= temperature <= 2
    ):
        raise ValueError("temperature must be finite and between 0 and 2")
    if top_p is not None and (
        not isinstance(top_p, (int, float))
        or not math.isfinite(top_p)
        or not 0 < top_p <= 1
    ):
        raise ValueError("top_p must be finite and in (0, 1]")
    if resolved["reasoning_effort"] not in ("default", "high", "max"):
        raise ValueError("reasoning_effort must be default, high, or max")
    for key, minimum in (("max_tokens", 1), ("min_answer_tokens", 0)):
        value = resolved[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    verification = dict(profile.get("verification") or {})
    for key, value in resolved.items():
        if key not in profile or value != profile.get(key):
            verification[key] = "unverified override or local diagnostic"
    return {
        **resolved,
        "profile": profile_name,
        "aa_verified": False,
        "verification": verification,
        "provenance": sources,
    }


def resolve_prices(suite: dict, selected: str | None) -> dict:
    name = selected or suite.get("price_profile")
    prices = {key: suite.get(key) for key in _PRICE_KEYS}
    metadata = {}
    if name is not None:
        profiles = suite.get("price_profiles") or {}
        if name not in profiles:
            raise ValueError(f"unknown price profile: {name}")
        metadata = dict(profiles[name])
        prices.update({key: metadata.get(key) for key in _PRICE_KEYS})
    for key, value in prices.items():
        if value is not None and (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"{key} must be a finite nonnegative price or null")
    return {**metadata, **prices, "profile": name}


def load_task_subset(path: Path, suite: dict, root: Path, suite_path: Path) -> dict:
    subset = json.loads(path.read_text())
    if not isinstance(subset, dict):
        raise ValueError("task subset must be a JSON object")
    names = {w["name"] for w in suite["workloads"]}
    choices = subset.get("workloads")
    if (
        type(subset.get("schema_version")) is not int
        or subset.get("schema_version") != 1
        or not isinstance(choices, dict)
        or set(choices) != names
    ):
        raise ValueError(
            "task subset must name every workload exactly once with schema_version=1"
        )
    hashes = subset.get("dataset_hashes")
    if hashes is not None and (not isinstance(hashes, dict) or set(hashes) != names):
        raise ValueError("subset dataset_hashes must name every workload")
    selected = {}
    for workload in suite["workloads"]:
        name = workload["name"]
        ids = choices[name]
        if (
            not isinstance(ids, list)
            or any(not isinstance(i, str) or not i for i in ids)
            or len(set(ids)) != len(ids)
        ):
            raise ValueError(f"invalid or duplicate task IDs for {name}")
        dataset = resolve_dataset_path(workload, root, suite_path)
        if not dataset.is_file():
            raise ValueError(f"subset dataset missing: {dataset}")
        if (
            hashes is not None
            and hashlib.sha256(dataset.read_bytes()).hexdigest() != hashes[name]
        ):
            raise ValueError(f"subset dataset hash mismatch: {name}")
        tasks = load_workload(workload, root, suite_path)
        available = [t.get("id") for t in tasks]
        if any(not isinstance(i, str) or not i for i in available) or len(
            set(available)
        ) != len(available):
            raise ValueError(f"subset requires unique stable dataset IDs: {name}")
        if not set(ids) <= set(available):
            raise ValueError(
                f"unknown task IDs for {name}: {sorted(set(ids) - set(available))}"
            )
        selected[name] = [(i, t) for i, t in enumerate(tasks) if t["id"] in set(ids)]
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite", type=Path, default=Path(__file__).with_name("suite.json")
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--url", required=True)
    parser.add_argument(
        "--api-key-env",
        default=None,
        help="environment variable holding a bearer API key (never a key literal)",
    )
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--model-revision",
        default=None,
        help="immutable served-model revision for comparison provenance",
    )
    parser.add_argument(
        "--plan-hash",
        default=None,
        help="launcher plan identifier (default: hash resolved suite plan)",
    )
    parser.add_argument(
        "--task-subset",
        type=Path,
        default=None,
        help="strict stable-ID selection JSON for every workload",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="override the inherited completion cap",
    )
    parser.add_argument(
        "--deadline-min",
        type=float,
        default=None,
        help="global task-dispatch budget in minutes",
    )
    parser.add_argument(
        "--deadline-grace-s",
        type=float,
        default=120,
        help="in-flight HTTP grace after dispatch cutoff (default: 120)",
    )
    parser.add_argument(
        "--grader-python",
        type=Path,
        default=Path(sys.executable),
        help="Python interpreter for requirement probes and hidden pytest",
    )
    parser.add_argument("--max-turns", type=int, default=16)
    parser.add_argument(
        "--timeout",
        type=float,
        default=600,
        help="whole-request deadline in seconds, including streaming",
    )
    parser.add_argument(
        "--max-error-rate",
        type=float,
        default=0.0,
        help="maximum endpoint error fraction per cell (default: 0)",
    )
    parser.add_argument(
        "--concurrency",
        type=parse_concurrencies,
        default="1,10",
        help="comma-separated task concurrency levels (default: 1,10)",
    )
    parser.add_argument(
        "--profile", help="evaluation profile from the suite: default, max, or aa"
    )
    parser.add_argument(
        "--price-profile", help="explicit model-token pricing profile from the suite"
    )
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument(
        "--reasoning-effort", choices=("default", "high", "max"), default=None
    )
    parser.add_argument("--notify", action="store_true")
    parser.add_argument(
        "--aa-output-speed",
        type=float,
        default=None,
        help=(
            "externally measured c=1 output tok/s for the separate "
            "our AA-v3 formula diagnostic, not AA-measured latency"
        ),
    )
    args = parser.parse_args()
    try:
        _api_key(args.api_key_env)
        if args.deadline_min is not None and (
            not math.isfinite(args.deadline_min) or args.deadline_min <= 0
        ):
            raise ValueError("--deadline-min must be finite and positive")
        if not math.isfinite(args.deadline_grace_s) or args.deadline_grace_s < 0:
            raise ValueError("--deadline-grace-s must be finite and nonnegative")
        args.grader_python = str(args.grader_python.absolute())
        if not math.isfinite(args.max_error_rate) or not 0 <= args.max_error_rate <= 1:
            raise ValueError("--max-error-rate must be finite and between 0 and 1")
        if not math.isfinite(args.timeout) or args.timeout <= 0:
            raise ValueError("--timeout must be finite and positive")
        if args.max_turns < 1:
            raise ValueError("--max-turns must be positive")
        if args.aa_output_speed is not None and (
            not math.isfinite(args.aa_output_speed) or args.aa_output_speed <= 0
        ):
            raise ValueError("--aa-output-speed must be finite and positive")
        suite = json.loads(args.suite.read_text())
        task_selection = (
            load_task_subset(args.task_subset, suite, args.root, args.suite)
            if args.task_subset is not None
            else None
        )
        probe = "import sys; assert sys.version_info >= (3, 12)"
        if any(w.get("scorer") == "test-pass" for w in suite["workloads"]):
            probe += "; import pytest"
        try:
            subprocess.run(
                [args.grader_python, "-I", "-B", "-c", probe],
                capture_output=True,
                timeout=10,
                check=True,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise ValueError(f"unusable --grader-python: {exc}") from exc
        configurations = [
            resolve_settings(suite, workload, args) for workload in suite["workloads"]
        ]
        prices = resolve_prices(suite, args.price_profile)
        suite_repeats = int(suite.get("repeats", 1))
        price_node_per_hour = float(suite.get("price_node_per_hour", 0) or 0)
        if not math.isfinite(price_node_per_hour) or price_node_per_hour < 0:
            raise ValueError("price_node_per_hour must be finite and nonnegative")
    except (ValueError, TypeError, OSError) as exc:
        parser.error(str(exc))

    budget = None
    if args.deadline_min is not None:
        cutoff = time.monotonic() + args.deadline_min * 60
        budget = RunBudget(cutoff, cutoff + args.deadline_grace_s)
    args.out.mkdir(parents=True, exist_ok=True)
    datasets = {}
    for workload in suite["workloads"]:
        path = resolve_dataset_path(workload, args.root, args.suite)
        datasets[workload["name"]] = (
            hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        )
    suite_hash = hashlib.sha256(args.suite.read_bytes()).hexdigest()
    subset_hash = (
        hashlib.sha256(args.task_subset.read_bytes()).hexdigest()
        if args.task_subset is not None
        else None
    )
    execution_plan = dict(
        task_subset_hash=subset_hash,
        suite_hash=suite_hash,
        datasets=datasets,
        concurrencies=args.concurrency,
        settings=configurations,
    )
    execution_hash = hashlib.sha256(
        json.dumps(execution_plan, sort_keys=True).encode()
    ).hexdigest()
    manifest = dict(
        schema_version=1,
        run_id=secrets.token_hex(12),
        model=args.model,
        model_revision=args.model_revision,
        suite_hash=suite_hash,
        plan_hash=args.plan_hash or execution_hash,
        plan_hash_source="cli" if args.plan_hash else "resolved-suite-plan",
        execution_plan_hash=execution_hash,
        dataset_hashes=datasets,
        sampling_profile={
            "profile": args.profile or suite.get("profile", "default"),
            "workloads": {
                w["name"]: s for w, s in zip(suite["workloads"], configurations)
            },
        },
        task_rows="tasks.jsonl",
        answers="answers.jsonl.gz",
        task_subset_hash=subset_hash,
        task_subset=str(args.task_subset) if args.task_subset else None,
    )
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    stop_event = threading.Event()
    previous_sigint = None
    if threading.current_thread() is threading.main_thread():
        previous_sigint = signal.signal(
            signal.SIGINT, lambda _signum, _frame: stop_event.set()
        )
    notifier = None
    results: list[dict] = []
    elapsed_by_cell = {}
    cell_settings = {}
    not_run_cells = []
    current_cell = None
    summary = {}

    def summarize() -> dict:
        output = aggregate(
            results,
            price_in=prices["price_input_per_mtok"],
            price_out=prices["price_output_per_mtok"],
            price_cached=prices["price_cached_input_per_mtok"],
            price_cache_write=prices["price_cache_write_per_mtok"],
            repeats=suite_repeats,
            concurrency=args.concurrency[0],
            price_node_per_hour=price_node_per_hour,
            workload_elapsed_s=elapsed_by_cell,
            aa_output_speed=args.aa_output_speed,
        )
        output.update(
            profile=args.profile or suite.get("profile", "default"),
            price_profile=prices.get("profile"),
            pricing=prices,
            aa_verified=False,
            interrupted=stop_event.is_set(),
            deadline_min=args.deadline_min,
            deadline_grace_s=args.deadline_grace_s,
            transport_mode="isolated-http" if budget is not None else "direct-http",
            grader_python=args.grader_python,
            run_id=manifest["run_id"],
            manifest="manifest.json",
            concurrencies=args.concurrency,
            concurrency=args.concurrency[0]
            if len(args.concurrency) == 1
            else args.concurrency,
        )
        for row in output["rows"]:
            row["evaluation"] = cell_settings[(row["workload"], row["concurrency"])]
            failed = (
                row["completed"] == 0
                or row["requirement_invalid"] > 0
                or (
                    row["attempts"] > 0
                    and row["endpoint_failures"] / row["attempts"] > args.max_error_rate
                )
            )
            row["status"] = (
                "TRUNCATED-BY-DEADLINE"
                if row["not_dispatched"] or row["deadline_truncated"]
                else "FAILED"
                if failed
                else "PASSED"
            )
        output["rows"].extend(not_run_cells)
        output["max_error_rate"] = args.max_error_rate
        output["status"] = (
            "INTERRUPTED"
            if stop_event.is_set()
            else "TRUNCATED-BY-DEADLINE"
            if any(row["status"] == "TRUNCATED-BY-DEADLINE" for row in output["rows"])
            else "FAILED"
            if any(row["status"] == "FAILED" for row in output["rows"])
            else "PASSED"
        )
        return output

    try:
        notifier = start_notify(args.out, args.notify)
        if notifier is not None:
            atexit.register(stop_notify, notifier)
        with (
            (args.out / "tasks.jsonl").open("w", encoding="utf-8") as tasks_file,
            gzip.open(
                args.out / "answers.jsonl.gz", "wt", encoding="utf-8"
            ) as answers_file,
        ):

            def write_answer(record: dict) -> None:
                answers_file.write(json.dumps(record) + "\n")
                answers_file.flush()

            def write_row(row: dict) -> None:
                tasks_file.write(json.dumps(row) + "\n")
                tasks_file.flush()

            for workload, settings in zip(suite["workloads"], configurations):
                if stop_event.is_set():
                    break
                if task_selection is not None:
                    chosen = task_selection[workload["name"]]
                    task_indices = [i for i, _ in chosen]
                    tasks = [t for _, t in chosen]
                else:
                    task_indices = None
                    tasks = load_workload(workload, args.root, args.suite)
                if not tasks:
                    for concurrency in args.concurrency:
                        not_landed = workload.get("not_landed") is True
                        selected_empty = task_selection is not None
                        not_run_cells.append(
                            {
                                "workload": workload["name"],
                                "concurrency": concurrency,
                                "not_run": True,
                                "not_landed": not_landed,
                                "status": "SELECTED-EMPTY"
                                if selected_empty
                                else ("NOT-LANDED" if not_landed else "FAILED"),
                                "dataset": str(
                                    resolve_dataset_path(
                                        workload, args.root, args.suite
                                    )
                                ),
                                "attempts": 0,
                                "valid": 0,
                            }
                        )
                    continue
                requires = workload_requirements(tasks)
                missing = {
                    spec: problem
                    for spec in requires
                    if not (budget is not None and budget.expired())
                    and (problem := requirement_problem(spec, args.grader_python))
                }
                status = (
                    "NOT-CHECKED(deadline)"
                    if requires and budget is not None and budget.expired()
                    else f"ok={len(requires) - len(missing)}/{len(requires)}"
                    if requires
                    else "none"
                )
                if missing:
                    status += " missing=" + "; ".join(
                        f"{spec} ({problem})" for spec, problem in missing.items()
                    )
                print(
                    f"SUITE-REQUIRES: workload={workload['name']} {status}", flush=True
                )
                repeats = max(1, int(workload.get("repeats", suite_repeats)))
                max_turns = int(workload.get("max_turns", args.max_turns))
                dataset = resolve_dataset_path(workload, args.root, args.suite)
                hashes = f"sha256={sha256_file(dataset)}"
                if dataset.suffix == ".gz":
                    hashes += f" uncompressed_sha256={sha256_gzip_content(dataset)}"
                for concurrency in args.concurrency:
                    if stop_event.is_set():
                        break
                    current_cell = (workload["name"], concurrency)
                    cell_settings[current_cell] = settings
                    print(
                        f"SUITE-LOAD: workload={workload['name']} tasks={len(tasks)} "
                        f"repeats={repeats} concurrency={concurrency} "
                        f"profile={settings['profile']} {hashes}",
                        flush=True,
                    )
                    started = time.monotonic()
                    rows = run_workload(
                        workload,
                        tasks,
                        args.url,
                        args.model,
                        args.root,
                        settings["max_tokens"],
                        args.timeout,
                        repeats,
                        max_turns,
                        concurrency=concurrency,
                        on_row=write_row,
                        on_answer=write_answer,
                        task_indices=task_indices,
                        settings=settings,
                        stop_event=stop_event,
                        budget=budget,
                        grader_python=args.grader_python,
                        api_key_env=args.api_key_env,
                    )
                    elapsed_by_cell[current_cell] = time.monotonic() - started
                    results.extend(rows)
                    summary = summarize()
                    (args.out / "summary.json").write_text(
                        json.dumps(summary, indent=1) + "\n"
                    )
                    if stop_event.is_set():
                        break
            if any(r["status"] in ("NOT-DISPATCHED", "TRUNCATED") for r in results):
                write_row(
                    {
                        "status": "TRUNCATED-BY-DEADLINE",
                        "not_dispatched": sum(
                            r["status"] == "NOT-DISPATCHED" for r in results
                        ),
                        "deadline_truncated": sum(
                            r["status"] == "TRUNCATED" for r in results
                        ),
                        "deadline_min": args.deadline_min,
                        "deadline_grace_s": args.deadline_grace_s,
                    }
                )
            if stop_event.is_set():
                write_row(
                    {
                        "status": "INTERRUPTED",
                        "workload": current_cell[0] if current_cell else None,
                        "concurrency": current_cell[1] if current_cell else None,
                        "completed": len(results),
                    }
                )
        summary = summarize()
        (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
        for line in verdict_lines(summary):
            print(line, flush=True)
        if stop_event.is_set():
            print(f"SUITE-INTERRUPTED: tasks={len(results)} out={args.out}", flush=True)
            return 130
        if summary["status"] == "TRUNCATED-BY-DEADLINE":
            print(f"SUITE-TRUNCATED-BY-DEADLINE: out={args.out}", flush=True)
            return 4
        if summary["status"] == "FAILED":
            print(f"SUITE-FAILED: tasks={len(results)} out={args.out}", flush=True)
            return 3
        print(f"SUITE-DONE: tasks={len(results)} out={args.out}", flush=True)
        return 0
    finally:
        if previous_sigint is not None:
            signal.signal(signal.SIGINT, previous_sigint)
        stop_notify(notifier)


if __name__ == "__main__":
    sys.exit(_http_worker() if sys.argv[1:] == ["--_http-worker"] else main())
