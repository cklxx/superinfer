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

Multi-step workloads (`kind: multi-step`) send the task's `tools` and drive a
deterministic in-process environment with no network or filesystem: each returned tool
call is executed, its result appended, and the loop repeats until the model stops
calling tools or `max_turns` is reached. The final environment state is scored. A
malformed tool call or an exhausted turn budget is a failure; only an endpoint error is
INVALID.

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
import atexit
import contextlib
import hashlib
import importlib.metadata
import json
import os
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path
from typing import NamedTuple

import regex as re
from packaging.requirements import InvalidRequirement, Requirement


# ---------------------------------------------------------------- scoring
def score_exact_match(answer: str, reference) -> bool:
    """Reference is a list of accepted strings; case and padding are ignored."""
    refs = reference if isinstance(reference, list) else [reference]
    got = (answer or "").strip().lower()
    return any(got == str(r).strip().lower() for r in refs)


_NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")
_ANSWER_LINE = re.compile(r"^\s*ANSWER:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)


def score_numeric(answer: str, reference, rel_tol=None) -> bool:
    """Compare the final number in the answer with the reference.

    A final `ANSWER: <x>` line wins over the rest of the text. With `rel_tol`, pass when
    the relative error is within it (absolute error when the reference is zero);
    otherwise precision follows the reference string.
    """
    text = (answer or "").replace(",", "")
    marked = _ANSWER_LINE.findall(text)
    numbers = _NUMBER.findall(marked[-1]) if marked else []
    if not numbers:
        numbers = _NUMBER.findall(text)
        if not numbers:
            return False
        candidate = numbers[-1]
    else:
        candidate = numbers[0]
    try:
        want = float(reference)
        got = float(candidate)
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

    DATASETS: a code-edit test file must import `solution` inside each test function.
    A module-level import turns a missing function into a collection error (pytest
    rc 2), which is correctly reported as INVALID(check) — a harness bug rather than
    a model failure. When more than 10% of a workload is INVALID(check) the runner
    prints a SUITE-WARN.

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


# DATASETS: test files must import `solution` inside each test function, never at
# module level; otherwise a missing symbol is a pytest collection error (INVALID),
# and a high check-invalid rate means the harness is being measured, not the model.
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
    "exact-match": lambda answer, ref, _ws, _task=None: score_exact_match(answer, ref),
    "numeric-match": lambda answer, ref, _ws, task=None: score_numeric(
        answer, ref, (task or {}).get("rel_tol")
    ),
    "state-match": lambda answer, ref, _ws, _task=None: score_state_match(answer, ref),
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
            dst = _clean_path(_as_str(args, "dst"))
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


def aggregate(
    results: list[dict],
    price_in: float,
    price_out: float,
    repeats: int,
    concurrency: int = 1,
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
        check_invalid = sum(
            1
            for r in items
            if r["status"] != "VALID" and r.get("invalid_reason") == "check"
        )
        attempted = len(items)
        times = [r["wall_s"] for r in valid]
        with_usage = [
            r
            for r in valid
            if r.get("tokens_in") is not None and r.get("tokens_out") is not None
        ]
        usage_missing = len(valid) - len(with_usage)
        truncated = sum(1 for r in valid if r.get("finish_reason") == "length")
        turn_counts = [r["turns"] for r in valid if r.get("turns") is not None]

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
                "check_invalid": check_invalid,
                "cost_per_task_usd": (
                    round(cost / len(with_usage), 6) if priced and with_usage else None
                ),
                "priced": priced,
                "usage_missing": usage_missing,
                "truncated": truncated,
                "turns_per_task": round(statistics.median(turn_counts), 2)
                if turn_counts
                else None,
                "repeats": observed_repeats,
                "concurrency": concurrency,
            }
        )
    return {"concurrency": concurrency, "rows": rows}


def verdict_lines(summary: dict) -> list[str]:
    lines = []
    for row in summary["rows"]:
        check_invalid = row.get("check_invalid", 0)
        if check_invalid * 10 > row["attempts"]:
            lines.append(
                f"SUITE-WARN: workload={row['workload']} "
                f"check_invalid={check_invalid}/{row['attempts']}"
            )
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
        turns = row.get("turns_per_task")
        turns_text = "n/a" if turns is None else f"{turns:.2f}"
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
            f"truncated={row.get('truncated', 0)} turns_per_task={turns_text} "
            f"cost_per_task={c} "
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
    tool_calls: list[dict]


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


def chat_completion(
    url: str,
    model: str,
    messages: list[dict],
    max_tokens: int,
    timeout_s: int,
    tools: list[dict] | None = None,
) -> Completion:
    """Stream one completion and capture TTFT from the first output token."""
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if tools:
        payload["tools"] = tools
    request = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.monotonic()
    parts: list[str] = []
    raw: list[str] = []
    usage: dict | None = None
    ttft = None
    finish_reason = None
    streamed_calls: dict[int, dict] = {}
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
                first_output = (
                    delta.get("content")
                    or delta.get("reasoning_content")
                    or delta.get("tool_calls")
                )
                if first_output and ttft is None:
                    ttft = time.monotonic() - started
                if delta.get("content"):
                    parts.append(delta["content"])
                for call in delta.get("tool_calls") or []:
                    if isinstance(call, dict):
                        _merge_tool_call(streamed_calls, call)
    wall = time.monotonic() - started

    calls = [streamed_calls[index] for index in sorted(streamed_calls)]
    if not parts and not calls and raw:
        payload = json.loads("".join(raw))
        choice = (payload.get("choices") or [{}])[0]
        if payload.get("usage") is not None:
            usage = payload["usage"]
        finish_reason = choice.get("finish_reason") or finish_reason
        message = choice.get("message") or {}
        parts = [message.get("content") or ""]
        calls = _normalise_tool_calls(message.get("tool_calls"))
        ttft = None

    return Completion(
        text="".join(parts),
        tokens_in=_token_count(usage, "prompt_tokens"),
        tokens_out=_token_count(usage, "completion_tokens"),
        wall_s=wall,
        ttft_s=ttft,
        finish_reason=finish_reason,
        tool_calls=calls,
    )


def _messages(task: dict) -> list[dict]:
    if task.get("messages") is not None:
        return task["messages"]
    return [{"role": "user", "content": task["prompt"]}]


def _new_row(workload: dict, index: int, repeat: int) -> dict:
    return {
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


def _requirement_problems(task: dict) -> list[str]:
    return [
        f"{spec}: {problem}"
        for spec in task.get("requires") or []
        if (problem := requirement_problem(spec)) is not None
    ]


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
) -> dict:
    """Drive a tool loop against a simulated environment and score the final state."""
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
    tokens_in = 0
    tokens_out = 0
    usage_complete = True
    turn_ttft = []
    finish_reasons = []
    turns = 0

    def finish_row(**fields) -> None:
        row.update(
            wall_s=wall_total,
            ttft_s=turn_ttft[0] if turn_ttft else None,
            turns=turns,
            turn_ttft_s=turn_ttft,
            tokens_in=tokens_in if usage_complete and turns else None,
            tokens_out=tokens_out if usage_complete and turns else None,
            finish_reason=(
                "length"
                if "length" in finish_reasons
                else finish_reasons[-1]
                if finish_reasons
                else None
            ),
            **fields,
        )

    while True:
        if turns >= max_turns:
            finish_row(detail=f"max_turns ({max_turns})")
            return row
        try:
            completion = chat_completion(
                url, model, messages, max_tokens, timeout_s, tools
            )
        except Exception as exc:  # endpoint down, timeout, malformed response
            finish_row(
                status="INVALID", invalid_reason="endpoint", error=repr(exc)[:200]
            )
            return row
        turns += 1
        wall_total += completion.wall_s
        turn_ttft.append(completion.ttft_s)
        if completion.tokens_in is None or completion.tokens_out is None:
            usage_complete = False
        else:
            tokens_in += completion.tokens_in
            tokens_out += completion.tokens_out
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
                observation = environment.execute(name, arguments)
            except ToolError as exc:
                finish_row(detail=f"malformed tool call: {exc}")
                return row
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.get("id"),
                    "content": json.dumps(observation, sort_keys=True),
                }
            )

    final_state = environment.state()
    passed = score_state_match(json.dumps(final_state), expected)
    finish_row(
        passed=bool(passed),
        detail=""
        if passed
        else f"state mismatch: {json.dumps(final_state, sort_keys=True)[:200]}",
    )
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
) -> list[dict]:
    """Attempt tasks concurrently, returning rows in (repeat, task) order."""
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    scorer_name = workload["scorer"]
    multi_step = workload.get("kind") == "multi-step"

    def run_attempt(repeat: int, index: int, task: dict) -> dict:
        max_tokens = task.get("max_tokens", default_max_tokens)
        row = _new_row(workload, index, repeat)
        problems = _requirement_problems(task)
        if problems:
            row.update(
                status="INVALID",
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
            )

        try:
            completion = chat_completion(
                url, model, _messages(task), max_tokens, timeout_s
            )
        except Exception as exc:  # endpoint down, timeout, malformed response
            row.update(
                status="INVALID", invalid_reason="endpoint", error=repr(exc)[:200]
            )
            return row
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
                return row
        else:
            passed = SCORERS[scorer_name](
                completion.text, task["reference"], root, task
            )
            detail = "" if passed else completion.text[:200]
        row.update(passed=bool(passed), detail=detail)
        return row

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [
            executor.submit(run_attempt, repeat, index, task)
            for repeat in range(repeats)
            for index, task in enumerate(tasks)
        ]
        return [future.result() for future in futures]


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
    parser.add_argument(
        "--max-turns",
        type=int,
        default=16,
        help="default tool-use turn cap; a workload or task may override it",
    )
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="concurrent task attempts per workload",
    )
    parser.add_argument(
        "--notify",
        action="store_true",
        help="start the progress notifier even without SUPERINFER_NOTIFY_WEBHOOK",
    )
    args = parser.parse_args()
    if args.concurrency < 1:
        parser.error("--concurrency must be at least 1")

    suite = json.loads(args.suite.read_text())
    suite_repeats = int(suite.get("repeats", 1))
    args.out.mkdir(parents=True, exist_ok=True)
    notifier = start_notify(args.out, args.notify)
    if notifier is not None:
        atexit.register(stop_notify, notifier)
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
        max_turns = int(workload.get("max_turns", args.max_turns))
        dataset = args.root / workload["dataset"]
        print(
            f"SUITE-LOAD: workload={workload['name']} tasks={len(tasks)} "
            f"repeats={repeats} concurrency={args.concurrency} "
            f"sha256={sha256_file(dataset)}"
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
                max_turns,
                concurrency=args.concurrency,
            )
        )

    summary = aggregate(
        results,
        suite.get("price_input_per_mtok", 0.0),
        suite.get("price_output_per_mtok", 0.0),
        suite_repeats,
        concurrency=args.concurrency,
    )
    (args.out / "tasks.json").write_text(json.dumps(results, indent=1))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    for line in verdict_lines(summary):
        print(line)
    print(f"SUITE-DONE: tasks={len(results)} out={args.out}")
    stop_notify(notifier)
    return 0


if __name__ == "__main__":
    sys.exit(main())
