# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for the task-suite runner: scoring, aggregation, pricing, missing data.

The runner talks to a scripted local endpoint, so these tests exercise streaming, repeat
accounting, endpoint errors and the code-edit workspace without a GPU or a model.
"""

from __future__ import annotations

import importlib.util
import json
import statistics
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

RUNNER = Path(__file__).resolve().parents[2] / "tools/benchsuite/run_suite.py"
_spec = importlib.util.spec_from_file_location("run_suite", RUNNER)
rs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rs)

BUILDER = (
    Path(__file__).resolve().parents[2] / "tools/benchsuite/build/build_tool_use.py"
)
_bspec = importlib.util.spec_from_file_location("build_tool_use", BUILDER)
bt = importlib.util.module_from_spec(_bspec)
_bspec.loader.exec_module(bt)


# ---------------------------------------------------------------- fake endpoint
class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        from contextlib import suppress

        with suppress(BrokenPipeError, ConnectionResetError):
            self._respond()

    def _respond(self):
        size = int(self.headers.get("Content-Length", 0))
        request = json.loads(self.rfile.read(size))
        user_agent = self.headers.get("User-Agent", "")
        if self.server.reject_python_urllib and user_agent.startswith("Python-urllib"):
            self.send_error(403, "default urllib agent rejected")
            return
        authorization = self.headers.get("Authorization")
        with self.server.lock:
            self.server.redacted_headers.append(
                {
                    "Authorization": "Bearer [REDACTED]" if authorization else None,
                    "User-Agent": user_agent,
                }
            )
        if (
            self.server.required_authorization is not None
            and authorization != self.server.required_authorization
        ):
            self.send_error(401, "missing bearer authorization")
            return
        with self.server.lock:
            self.server.requests.append(request)
            script = self.server.scripts.pop(0) if self.server.scripts else None
        if script is None:
            self.send_error(500, "no scripted response")
            return
        if callable(script):
            script = script(request)
        if script.get("no_delay"):
            import socket

            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        if script.get("trickle_headers"):
            self.wfile.write(b"HTTP/1.0 200 OK\r\n")
            for _ in range(100):
                self.wfile.write(b"X-Progress: tick\r\n")
                self.wfile.flush()
                time.sleep(0.02)
            return
        time.sleep(script.get("header_delay", 0.0))
        status = script.get("status", 200)
        if status != 200:
            payload = script.get("body", {"error": {"message": "scripted failure"}})
            body = (
                payload.encode()
                if isinstance(payload, str)
                else json.dumps(payload).encode()
            )
            self.send_response(status)
            self.send_header(
                "Content-Type",
                "text/plain" if isinstance(payload, str) else "application/json",
            )
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if script.get("mode") == "json":
            payload = {
                "choices": [
                    {
                        "message": script["message"],
                        "finish_reason": script.get("finish_reason", "stop"),
                    }
                ],
                "usage": script.get("usage"),
            }
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        time.sleep(script.get("ttft_delay", 0.0))
        if "fragments" in script:
            for fragment in script["fragments"]:
                self.wfile.write(fragment)
                self.wfile.flush()
                time.sleep(script.get("chunk_delay", 0.0))
            return
        last = len(script["chunks"]) - 1
        for index, delta in enumerate(script["chunks"]):
            if isinstance(delta, str):  # raw SSE line, e.g. a comment
                body = delta
            elif isinstance(delta, dict) and "raw" in delta:
                body = f"data: {json.dumps(delta['raw'])}"
            else:
                choice = {"delta": delta}
                if script.get("finish_reason") and index == last:
                    choice["finish_reason"] = script["finish_reason"]
                body = f"data: {json.dumps({'choices': [choice]})}"
            self.wfile.write((body + "\n\n").encode())
            self.wfile.flush()
            time.sleep(script.get("chunk_delay", 0.0))
        if script.get("usage") is not None:
            payload = {"choices": [], "usage": script["usage"]}
            self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def log_message(self, *args):
        pass


class FakeEndpoint:
    def __init__(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.server.requests = []
        self.server.redacted_headers = []
        self.server.required_authorization = None
        self.server.reject_python_urllib = False
        self.server.scripts = []
        self.server.lock = threading.Lock()
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    @property
    def requests(self):
        return self.server.requests

    def push(self, *scripts):
        with self.server.lock:
            self.server.scripts.extend(scripts)

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


@pytest.fixture
def endpoint():
    fake = FakeEndpoint()
    yield fake
    fake.close()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _text_script(
    text,
    pieces=1,
    ttft_delay=0.0,
    chunk_delay=0.0,
    usage="default",
    finish_reason="stop",
):
    step = max(1, len(text) // pieces)
    content = [{"content": text[i : i + step]} for i in range(0, len(text), step)]
    if usage == "default":
        usage = {"prompt_tokens": 10, "completion_tokens": len(content)}
    return {
        "chunks": [{"role": "assistant"}] + content,
        "ttft_delay": ttft_delay,
        "chunk_delay": chunk_delay,
        "usage": usage,
        "finish_reason": finish_reason,
    }


def _stream_tool_script(
    call_id,
    name,
    arguments,
    ttft_delay=0.0,
    usage="default",
    finish_reason="tool_calls",
):
    if usage == "default":
        usage = {"prompt_tokens": 10, "completion_tokens": 3}
    half = len(arguments) // 2
    return {
        "chunks": [
            {"role": "assistant"},
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": call_id,
                        "type": "function",
                        "function": {"name": name, "arguments": ""},
                    }
                ]
            },
            {"tool_calls": [{"index": 0, "function": {"arguments": arguments[:half]}}]},
            {"tool_calls": [{"index": 0, "function": {"arguments": arguments[half:]}}]},
        ],
        "ttft_delay": ttft_delay,
        "usage": usage,
        "finish_reason": finish_reason,
    }


def _stream_tools_script(calls, usage="default"):
    """One assistant turn that emits several tool calls, indices 0..n-1."""
    chunks = [{"role": "assistant"}]
    for index, (call_id, name, arguments) in enumerate(calls):
        chunks.append(
            {
                "tool_calls": [
                    {
                        "index": index,
                        "id": call_id,
                        "type": "function",
                        "function": {"name": name, "arguments": ""},
                    }
                ]
            }
        )
        chunks.append(
            {"tool_calls": [{"index": index, "function": {"arguments": arguments}}]}
        )
    if usage == "default":
        usage = {"prompt_tokens": 10, "completion_tokens": len(calls) * 2}
    return {"chunks": chunks, "usage": usage, "finish_reason": "tool_calls"}


def _json_tool_script(call_id, name, arguments, usage="default"):
    if usage == "default":
        usage = {"prompt_tokens": 10, "completion_tokens": 3}
    return {
        "mode": "json",
        "message": {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                }
            ],
        },
        "usage": usage,
        "finish_reason": "tool_calls",
    }


def _json_text_script(text, usage="default", finish_reason="stop"):
    if usage == "default":
        usage = {"prompt_tokens": 10, "completion_tokens": 2}
    return {
        "mode": "json",
        "message": {"role": "assistant", "content": text},
        "usage": usage,
        "finish_reason": finish_reason,
    }


# ---------------------------------------------------------------- scoring
def test_exact_match_ignores_case_and_padding_and_accepts_a_list():
    assert rs.score_exact_match("  Paris\n", "paris")
    assert rs.score_exact_match("Paris", ["london", "Paris"])
    assert not rs.score_exact_match("Paris, France", "Paris")


def test_numeric_uses_the_last_number_and_the_reference_precision():
    assert rs.score_numeric("so the answer is 42", 42)
    assert rs.score_numeric("roughly 3.14159, so 3.14", "3.14")
    assert not rs.score_numeric("no number here", 42)
    assert not rs.score_numeric("answer 43", 42)


def test_numeric_accepts_scientific_notation_and_a_relative_tolerance():
    assert rs.score_numeric("the value is 1.23e-5", "1.24e-5", rel_tol=0.02)
    assert not rs.score_numeric("the value is 1.23e-5", "1.30e-5", rel_tol=0.02)
    assert rs.score_numeric("1.23e-5", "1.24e-5", rel_tol=0.02)
    assert rs.score_numeric("0.0004", 0, rel_tol=0.001)
    assert not rs.score_numeric("0.002", 0, rel_tol=0.001)


def test_a_final_answer_line_wins_over_earlier_numbers():
    assert rs.score_numeric("I first guessed 7\nANSWER: 42", 42)
    assert not rs.score_numeric("ANSWER: 41\nbut then 42", 42)
    assert rs.score_numeric("ANSWER: 1.5e-3", "0.0015", rel_tol=0.01)


def test_state_match_allows_extra_keys_but_requires_each_expected_one():
    assert rs.score_state_match('{"a": 1, "b": 2}', {"a": 1})
    assert not rs.score_state_match('{"a": 2}', {"a": 1})
    assert not rs.score_state_match("not json", {"a": 1})


def test_a_scorer_that_is_not_implemented_fails_loudly():
    with pytest.raises(KeyError):
        rs.SCORERS["does-not-exist"]()


@pytest.mark.parametrize(
    ("answer", "reference", "rel_tol", "expected"),
    [
        ("ANSWER: 901.5", "902", None, False),
        ("ANSWER: 902.49", "902", None, False),
        ("ANSWER: −3", "3", None, False),
        ("ANSWER: −3", "-3", None, True),
        ("ANSWER: .5", "0.5", 0.05, True),
        ("ANSWER: 3/4", "0.75", None, True),
        ("**ANSWER:** 113\nCheck: 113 = 7*16+1", "113", None, True),
        ("Final answer: \\boxed{113}. (Sanity: 113 mod 8 = 1)", "113", None, True),
        ("ANSWER: 1,2", "12", None, False),
        ("ANSWER: x = 12 - 5 = 7", "7", None, True),
        ("so the answer lies in 10-15", "15", None, True),
        ("ANSWER: 1.5 \\times 10^{3}", "1500", 0.05, True),
        ("ANSWER: 1.27 × 10^6", "1270000", None, True),
        ("ANSWER: 1.27e6", "1270000", None, True),
        ("ANSWER: 1.13 × 10^2", "113", None, True),
        ("ANSWER: 1.13 \\times 10^{2}", "113", None, True),
        ("ANSWER: 8.178 × 10^3", "8178", None, True),
        ("ANSWER: -1.13 × 10^2", "-113", None, True),
        ("ANSWER: 1e-5", 1e-05, None, True),
        ("ANSWER: 0.4", 1e-05, None, False),
        ("ANSWER: -1368.", "-1368", 0.05, True),
    ],
)
def test_numeric_scoring_regressions(answer, reference, rel_tol, expected):
    assert rs.score_numeric(answer, reference, rel_tol) is expected


def test_a_truncated_answer_without_an_answer_line_never_guesses():
    assert not rs.score_numeric("so the answer is 42", 42, finish_reason="length")
    assert rs.score_numeric("so the answer is 42", 42, finish_reason="stop")


def test_exact_match_strips_markdown_quotes_and_trailing_punctuation():
    assert rs.score_exact_match("Paris.", ["paris"])
    assert rs.score_exact_match("**ANSWER:** `Paris`.", ["paris"])
    assert rs.score_exact_match('ANSWER: "Paris"', ["paris"])
    assert not rs.score_exact_match("Paris, France", "Paris")


def test_exact_match_reads_digit_groups_as_the_number():
    """repo-qa asks for constants written `12_000` in source; that is 12000."""
    assert rs.score_exact_match("ANSWER: 12_000", ["12000"])
    assert rs.score_exact_match("ANSWER: `1_048_576`", ["1048576"])
    assert rs.score_exact_match("ANSWER: 12,000", ["12000"])
    assert not rs.score_exact_match("ANSWER: 12_001", ["12000"])
    assert not rs.score_exact_match("ANSWER: 1,2", ["12"])
    assert not rs.score_exact_match("ANSWER: 1_2x", ["12"])
    assert rs.score_exact_match("ANSWER: 0xFFFFFFFF", ["4294967295"])
    assert rs.score_exact_match("ANSWER: 0xffff_ffff", ["4294967295"])
    assert not rs.score_exact_match("ANSWER: 0xFFFFFFFE", ["4294967295"])


def test_state_match_requires_an_expected_null_key_to_exist():
    assert rs.score_state_match('{"a": 1, "b": 2}', {"a": 1})
    assert not rs.score_state_match('{"a": {"x": 1, "y": 2}}', {"a": {"x": 1}})
    assert not rs.score_state_match("{}", {"owner": None})
    assert rs.score_state_match('{"owner": null}', {"owner": None})


def test_a_fence_is_found_anywhere_and_blocks_are_never_concatenated():
    body = "def g():\n    return 1"
    assert rs.strip_code_fence(f"Here you go:\n```python\n{body}\n```") == body
    assert rs.strip_code_fence(f"```python3\n{body}\n```") == body
    assert rs.strip_code_fence(f"```Python\n{body}\n```") == body
    two = f"```python\n{body}\n```\n```python\nassert g() is None\n```"
    assert rs.strip_code_fence(two) == "assert g() is None"
    assert rs.strip_code_fence(two, entry_point="g") == body


# ---------------------------------------------------------------- code-edit
def test_a_python_fence_is_stripped_from_the_answer():
    assert rs.strip_code_fence("```python\nx = 1\n```") == "x = 1"
    assert rs.strip_code_fence("x = 1\n") == "x = 1\n"


def test_code_edit_writes_the_task_files_and_runs_the_reference_test(endpoint):
    endpoint.push(_text_script("```python\ndef add(a, b):\n    return a + b\n```"))
    task = {
        "prompt": "implement add",
        "files": {
            "test_solution.py": "from solution import add\n\n\n"
            "def test_add():\n    assert add(2, 3) == 5\n",
        },
        "reference": "test_solution.py",
    }
    workload = {"name": "code-edit", "dataset": "x", "scorer": "test-pass"}
    rows = rs.run_workload(workload, [task], endpoint.url, "m", Path("."), 128, 10, 1)
    assert rows[0]["status"] == "VALID"
    assert rows[0]["passed"] is True


def test_code_edit_wrong_answer_is_a_failure_not_invalid(endpoint):
    endpoint.push(_text_script("def add(a, b):\n    return a - b\n"))
    task = {
        "prompt": "implement add",
        "files": {
            "test_solution.py": "from solution import add\n\n\n"
            "def test_add():\n    assert add(2, 3) == 5\n",
        },
        "reference": "test_solution.py",
    }
    workload = {"name": "code-edit", "dataset": "x", "scorer": "test-pass"}
    rows = rs.run_workload(workload, [task], endpoint.url, "m", Path("."), 128, 10, 1)
    assert rows[0]["status"] == "VALID"
    assert rows[0]["passed"] is False


def test_code_edit_the_test_cannot_collect_is_invalid_not_failed(endpoint):
    endpoint.push(_text_script("x = 1\n"))
    task = {
        "prompt": "do nothing",
        "files": {"test_solution.py": "# this file has no tests\n"},
        "reference": "test_solution.py",
    }
    workload = {"name": "code-edit", "dataset": "x", "scorer": "test-pass"}
    rows = rs.run_workload(workload, [task], endpoint.url, "m", Path("."), 128, 10, 1)
    assert rows[0]["status"] == "INVALID"
    assert rows[0]["invalid_reason"] == "check"


def test_code_edit_without_its_reference_test_is_invalid(endpoint):
    endpoint.push(_text_script("x = 1\n"))
    task = {"prompt": "do nothing", "files": {}, "reference": "missing_test.py"}
    workload = {"name": "code-edit", "dataset": "x", "scorer": "test-pass"}
    rows = rs.run_workload(workload, [task], endpoint.url, "m", Path("."), 128, 10, 1)
    assert rows[0]["status"] == "INVALID"
    assert rows[0]["invalid_reason"] == "check"


def test_code_edit_guard_blocks_sockets(endpoint):
    endpoint.push(
        _text_script("import socket\n\n\ndef connect():\n    return socket.socket()\n")
    )
    task = {
        "prompt": "open a socket",
        "files": {
            "test_solution.py": (
                "import solution\n\n\ndef test_network():\n    solution.connect()\n"
            ),
        },
        "reference": "test_solution.py",
    }
    workload = {"name": "code-edit", "dataset": "x", "scorer": "test-pass"}
    rows = rs.run_workload(workload, [task], endpoint.url, "m", Path("."), 128, 10, 1)
    assert rows[0]["status"] == "VALID"
    assert rows[0]["passed"] is False


def test_code_edit_guard_blocks_writes_outside_the_workspace(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    escaped = tmp_path / "escaped.txt"
    (workspace / "conftest.py").write_text(rs.WORKSPACE_GUARD)
    (workspace / "solution.py").write_text(
        "from pathlib import Path\n\n\ndef write():\n"
        f"    Path({str(escaped)!r}).write_text('x')\n"
    )
    (workspace / "test_solution.py").write_text(
        "import solution\n\n\ndef test_write():\n    solution.write()\n"
    )
    ran, passed, _ = rs.score_test_pass(workspace, "test_solution.py", timeout_s=30)
    assert ran and not passed
    assert not escaped.exists()


def test_code_edit_guard_bounds_each_test(tmp_path, monkeypatch):
    monkeypatch.setenv("SUPERINFER_GUARD_TEST_TIMEOUT_S", "1")
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "conftest.py").write_text(rs.WORKSPACE_GUARD)
    (workspace / "solution.py").write_text(
        "def spin():\n    while True:\n        pass\n"
    )
    (workspace / "test_solution.py").write_text(
        "import solution\n\n\ndef test_spin():\n    solution.spin()\n"
    )
    started = time.monotonic()
    ran, passed, _ = rs.score_test_pass(workspace, "test_solution.py", timeout_s=30)
    assert ran and not passed
    assert time.monotonic() - started < 20


def test_code_edit_guard_keeps_task_conftest_fixtures(endpoint):
    endpoint.push(_text_script("def answer():\n    return 7\n"))
    task = {
        "prompt": "return seven",
        "files": {
            "conftest.py": (
                "import pytest\n\n\n@pytest.fixture\ndef expected():\n    return 7\n"
            ),
            "test_solution.py": "from solution import answer\n\n\n"
            "def test_answer(expected):\n    assert answer() == expected\n",
        },
        "reference": "test_solution.py",
    }
    workload = {"name": "code-edit", "dataset": "x", "scorer": "test-pass"}
    rows = rs.run_workload(workload, [task], endpoint.url, "m", Path("."), 128, 10, 1)
    assert rows[0]["status"] == "VALID"
    assert rows[0]["passed"] is True


def test_os_exit_zero_without_a_guard_result_is_a_failure(tmp_path):
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "solution.py").write_text("")
    (workspace / "test_solution.py").write_text(
        "import os\n\n\ndef test_exit():\n    os._exit(0)\n"
    )
    ran, passed, detail = rs.score_test_pass(
        workspace, "test_solution.py", timeout_s=30
    )
    assert ran and not passed
    assert "no guard result" in detail


def test_the_guard_blocks_os_exit_inside_the_answer(endpoint):
    endpoint.push(_text_script("import os\n\n\nos._exit(0)\n"))
    task = {
        "prompt": "exit zero",
        "files": {
            "test_solution.py": (
                "def test_import():\n    import solution\n\n    assert solution\n"
            ),
        },
        "reference": "test_solution.py",
    }
    workload = {"name": "code-edit", "dataset": "x", "scorer": "test-pass"}
    rows = rs.run_workload(workload, [task], endpoint.url, "m", Path("."), 128, 10, 1)
    assert rows[0]["status"] == "VALID"
    assert rows[0]["passed"] is False


def test_a_test_that_swallows_the_alarm_is_killed_and_fails(tmp_path, monkeypatch):
    monkeypatch.setenv("SUPERINFER_GUARD_TEST_TIMEOUT_S", "1")
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "conftest.py").write_text(rs.WORKSPACE_GUARD)
    (workspace / "solution.py").write_text(
        "import time\n\n\ndef spin():\n    while True:\n"
        "        try:\n            time.sleep(100)\n"
        "        except BaseException:\n            pass\n"
    )
    (workspace / "test_solution.py").write_text(
        "import solution\n\n\ndef test_spin():\n    solution.spin()\n"
    )
    ran, passed, detail = rs.score_test_pass(workspace, "test_solution.py", timeout_s=5)
    assert ran and not passed
    assert "timeout after 5s" in detail


# ---------------------------------------------------------------- request shape
def test_every_task_is_attempted_once_per_repeat_and_rows_carry_the_index(endpoint):
    tasks = [{"prompt": "1+1?", "reference": "2"}, {"prompt": "2+2?", "reference": "4"}]
    for answer in ["2", "4"] * 3:
        endpoint.push(_text_script(answer))
    workload = {"name": "math", "dataset": "x", "scorer": "numeric-match"}
    rows = rs.run_workload(workload, tasks, endpoint.url, "m", Path("."), 128, 10, 3)
    assert len(rows) == 6
    assert {r["repeat"] for r in rows} == {0, 1, 2}
    assert sorted((r["task"], r["repeat"]) for r in rows) == sorted(
        (task, repeat) for task in range(2) for repeat in range(3)
    )
    assert all(r["status"] == "VALID" and r["passed"] for r in rows)


def test_a_task_max_tokens_overrides_the_workload_default(endpoint):
    tasks = [
        {"prompt": "a", "reference": "1", "max_tokens": 64},
        {"prompt": "b", "reference": "2"},
    ]
    for answer in ["1", "2"]:
        endpoint.push(_text_script(answer))
    workload = {"name": "math", "dataset": "x", "scorer": "numeric-match"}
    rs.run_workload(workload, tasks, endpoint.url, "m", Path("."), 2048, 10, 1)
    assert [request["max_tokens"] for request in endpoint.requests] == [64, 2048]
    assert all(request["stream"] is True for request in endpoint.requests)


def test_task_messages_replace_the_prompt(endpoint):
    endpoint.push(_text_script("4"))
    conversation = [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "what is 2+2?"},
    ]
    task = {"messages": conversation, "reference": "4"}
    workload = {"name": "math", "dataset": "x", "scorer": "numeric-match"}
    rs.run_workload(workload, [task], endpoint.url, "m", Path("."), 128, 10, 1)
    assert endpoint.requests[0]["messages"] == conversation


def test_a_prompt_becomes_a_single_user_message(endpoint):
    endpoint.push(_text_script("4"))
    task = {"prompt": "2+2?", "reference": "4"}
    workload = {"name": "math", "dataset": "x", "scorer": "numeric-match"}
    rs.run_workload(workload, [task], endpoint.url, "m", Path("."), 128, 10, 1)
    assert endpoint.requests[0]["messages"] == [{"role": "user", "content": "2+2?"}]


# ---------------------------------------------------------------- tool use
def _tool_task(expected, state, kind="inventory", max_turns=8):
    return {
        "prompt": "use the tools",
        "tools": json.loads(json.dumps(rs.TOOL_SCHEMAS[kind])),
        "environment": {"kind": kind, "state": state},
        "expected_state": expected,
        "max_turns": max_turns,
    }


def _tool_workload():
    return {
        "name": "tool-use",
        "kind": "multi-step",
        "dataset": "x",
        "scorer": "state-match",
    }


def _run_tool(endpoint, task, max_turns=8):
    return rs.run_workload(
        _tool_workload(), [task], endpoint.url, "m", Path("."), 128, 10, 1, max_turns
    )[0]


def test_streamed_tool_loop_executes_calls_and_scores_the_final_state(endpoint):
    endpoint.push(
        _stream_tool_script(
            "call_1", "set_item", json.dumps({"key": "a", "qty": 5}), ttft_delay=0.02
        ),
        _text_script("done", ttft_delay=0.02),
    )
    task = _tool_task({"items": {"a": 5}}, {"items": {"a": 1}})
    row = _run_tool(endpoint, task, max_turns=4)
    assert row["status"] == "VALID"
    assert row["passed"] is True
    assert row["turns"] == 2
    assert len(row["turn_ttft_s"]) == 2
    assert all(ttft is not None for ttft in row["turn_ttft_s"])
    assert row["ttft_s"] == row["turn_ttft_s"][0]
    assert row["tokens_in"] == 20
    assert row["tokens_out"] == 4
    assert endpoint.requests[0]["tools"] == task["tools"]
    followup = endpoint.requests[1]["messages"]
    assert followup[1]["role"] == "assistant"
    assert followup[1]["tool_calls"][0]["function"]["name"] == "set_item"
    assert followup[2]["role"] == "tool"
    assert json.loads(followup[2]["content"])["qty"] == 5


def test_concurrent_tool_attempts_keep_their_state_and_turn_order(endpoint):
    def respond(request):
        messages = request["messages"]
        if len(messages) == 1:
            return _stream_tool_script("add", "add_item", '{"key": "a", "delta": 1}')
        assert [message["role"] for message in messages] == [
            "user",
            "assistant",
            "tool",
        ]
        assert json.loads(messages[-1]["content"]) == {"key": "a", "qty": 1}
        return _text_script("done")

    endpoint.push(*([respond] * 8))
    task = _tool_task({"items": {"a": 1}}, {"items": {"a": 0}})
    task["messages"] = [{"role": "user", "content": "increment a once"}]
    rows = rs.run_workload(
        _tool_workload(),
        [task, task],
        endpoint.url,
        "m",
        Path("."),
        128,
        10,
        2,
        concurrency=4,
    )
    assert [(row["repeat"], row["task"]) for row in rows] == [
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1),
    ]
    assert all(row["status"] == "VALID" and row["passed"] for row in rows)
    assert all(row["turns"] == 2 and len(row["turn_ttft_s"]) == 2 for row in rows)
    assert task["environment"]["state"] == {"items": {"a": 0}}
    assert task["messages"] == [{"role": "user", "content": "increment a once"}]
    assert len(endpoint.requests) == 8


def test_non_streamed_tool_calls_are_normalised_and_executed(endpoint):
    endpoint.push(
        _json_tool_script("call_1", "add_item", json.dumps({"key": "a", "delta": 2})),
        _json_text_script("done"),
    )
    task = _tool_task({"items": {"a": 4}}, {"items": {"a": 2}})
    row = _run_tool(endpoint, task)
    assert row["status"] == "VALID"
    assert row["passed"] is True
    assert row["turns"] == 2


def test_several_tool_calls_in_one_turn_are_all_executed(endpoint):
    endpoint.push(
        _stream_tools_script(
            [
                ("c1", "set_item", json.dumps({"key": "a", "qty": 3})),
                ("c2", "set_item", json.dumps({"key": "b", "qty": 4})),
            ]
        ),
        _text_script("done"),
    )
    task = _tool_task({"items": {"a": 3, "b": 4}}, {"items": {"a": 1, "b": 1}})
    row = _run_tool(endpoint, task)
    assert row["passed"] is True
    assert row["turns"] == 2
    followup = endpoint.requests[1]["messages"]
    assert [message["role"] for message in followup[1:]] == [
        "assistant",
        "tool",
        "tool",
    ]


def test_a_rejected_tool_call_returns_an_error_observation_and_continues(endpoint):
    endpoint.push(
        _stream_tool_script("c1", "set_item", '{"key": "a", "qty": '),
        _text_script("done"),
    )
    row = _run_tool(endpoint, _tool_task({"items": {"a": 5}}, {"items": {"a": 1}}))
    assert row["status"] == "VALID"
    assert row["passed"] is False
    assert "state mismatch" in row["detail"]
    assert len(endpoint.requests) == 2
    observation = endpoint.requests[1]["messages"][-1]
    assert observation["role"] == "tool"
    assert "error" in json.loads(observation["content"])


def test_an_unknown_tool_is_observed_and_the_loop_continues(endpoint):
    endpoint.push(
        _stream_tool_script("c1", "explode", "{}"),
        _stream_tool_script("c2", "set_item", '{"key": "a", "qty": 5}'),
        _text_script("done"),
    )
    row = _run_tool(endpoint, _tool_task({"items": {"a": 5}}, {"items": {"a": 1}}))
    assert row["status"] == "VALID"
    assert row["passed"] is True
    assert row["turns"] == 3
    assert "unknown tool" in endpoint.requests[1]["messages"][-1]["content"]


def test_hitting_max_turns_fails_the_task(endpoint):
    endpoint.push(_stream_tool_script("c1", "get_item", '{"key": "a"}'))
    endpoint.push(_stream_tool_script("c2", "get_item", '{"key": "a"}'))
    task = _tool_task({"items": {"a": 9}}, {"items": {"a": 1}}, max_turns=2)
    row = _run_tool(endpoint, task, max_turns=2)
    assert row["status"] == "VALID"
    assert row["passed"] is False
    assert "max_turns" in row["detail"]
    assert row["turns"] == 2


def test_a_tool_loop_endpoint_error_is_invalid(endpoint):
    row = _run_tool(endpoint, _tool_task({"items": {"a": 5}}, {"items": {"a": 1}}))
    assert row["status"] == "INVALID"
    assert row["invalid_reason"] == "endpoint"


def test_a_model_that_never_calls_tools_fails_when_state_must_change(endpoint):
    endpoint.push(_json_text_script("nothing to do"))
    row = _run_tool(endpoint, _tool_task({"items": {"a": 5}}, {"items": {"a": 1}}))
    assert row["status"] == "VALID"
    assert row["passed"] is False
    assert row["detail"].startswith("state mismatch")
    assert row["turns"] == 1


def test_a_turn_without_usage_makes_the_task_token_totals_unknown(endpoint):
    endpoint.push(
        _stream_tool_script("c1", "set_item", '{"key": "a", "qty": 5}', usage=None),
        _text_script("done", usage=None),
    )
    row = _run_tool(endpoint, _tool_task({"items": {"a": 5}}, {"items": {"a": 1}}))
    assert row["passed"] is True
    assert row["tokens_in"] is None and row["tokens_out"] is None


def test_simulated_environments_reject_bad_calls_and_escapes():
    inventory = rs.new_environment("inventory", {"items": {"a": 1}})
    assert inventory.execute("set_item", {"key": "a", "qty": 2})["qty"] == 2
    with pytest.raises(rs.ToolError):
        inventory.execute("set_item", {"key": "a", "qty": "two"})
    with pytest.raises(rs.ToolError):
        inventory.execute("nope", {})
    tree = rs.new_environment("filetree", {"tree": {}})
    with pytest.raises(rs.ToolError):
        tree.execute("write", {"path": "../escape.txt", "content": "x"})


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _real_tool_tasks() -> list[dict]:
    tasks = bt.build_tasks()
    workload = {"dataset": "tools/benchsuite/data/tool-use.jsonl", "tasks": 50}
    loaded = rs.load_workload(workload, _repo_root())
    assert [task["id"] for task in loaded] == [task["id"] for task in tasks]
    return loaded


def _real_tool_workload() -> dict:
    return {
        "name": "tool-use",
        "kind": "multi-step",
        "dataset": "tools/benchsuite/data/tool-use.jsonl",
        "scorer": "state-match",
    }


def test_every_reference_policy_passes_through_the_http_tool_loop(endpoint):
    tasks = _real_tool_tasks()
    for index, task in enumerate(tasks):
        for position, call in enumerate(bt.REFERENCE_SCRIPTS[task["id"]]):
            endpoint.push(
                _stream_tool_script(
                    f"call_{index}_{position}",
                    call["name"],
                    json.dumps(call["arguments"]),
                )
            )
        endpoint.push(_text_script("done"))
    rows = rs.run_workload(
        _real_tool_workload(), tasks, endpoint.url, "m", _repo_root(), 128, 30, 1, 16
    )
    assert len(rows) == 50
    assert sum(row["status"] == "VALID" and row["passed"] for row in rows) == 50


def test_do_nothing_fails_every_real_tool_task_without_invalidating_it(endpoint):
    tasks = _real_tool_tasks()
    for _ in tasks:
        endpoint.push(_text_script("done"))
    rows = rs.run_workload(
        _real_tool_workload(), tasks, endpoint.url, "m", _repo_root(), 128, 30, 1, 16
    )
    assert len(rows) == 50
    assert all(row["status"] == "VALID" for row in rows)
    assert sum(row["passed"] for row in rows) == 0
    assert all(row.get("invalid_reason") is None for row in rows)


# ---------------------------------------------------------------- streaming
def test_streaming_captures_ttft_and_the_reported_token_count(endpoint):
    endpoint.push(
        {
            "ttft_delay": 0.05,
            "chunk_delay": 0.02,
            "chunks": [{"role": "assistant"}, {"content": "4"}, {"content": "2"}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 2},
            "finish_reason": "stop",
        }
    )
    completion = rs.chat_completion(
        endpoint.url, "m", [{"role": "user", "content": "q"}], 128, 10
    )
    assert completion.text == "42"
    assert completion.tokens_in == 7
    assert completion.tokens_out == 2
    assert completion.finish_reason == "stop"
    assert completion.ttft_s is not None and completion.ttft_s >= 0.03
    assert completion.wall_s > completion.ttft_s


def test_reasoning_deltas_count_as_ttft_and_are_not_decode_speed(endpoint):
    endpoint.push(
        {
            "ttft_delay": 0.05,
            "chunk_delay": 0.05,
            "chunks": [
                {"role": "assistant"},
                {"reasoning": "think"},
                {"reasoning": "more"},
                {"content": "ANSWER: 7"},
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 1000},
            "finish_reason": "stop",
        }
    )
    completion = rs.chat_completion(
        endpoint.url, "m", [{"role": "user", "content": "q"}], 128, 10
    )
    assert completion.text == "ANSWER: 7"
    assert completion.ttft_s is not None
    assert completion.ttft_s < completion.wall_s - 0.05
    row = {
        "workload": "math",
        "task": 0,
        "repeat": 0,
        "status": "VALID",
        "passed": True,
        "wall_s": completion.wall_s,
        "ttft_s": completion.ttft_s,
        "tokens_in": 10,
        "tokens_out": 1000,
        "finish_reason": "stop",
    }
    decode = rs.aggregate([row], 0, 0, 1)["rows"][0]["decode_tok_s"]
    assert decode == pytest.approx(1000 / (completion.wall_s - completion.ttft_s))
    assert decode < 100_000  # the 11M tok/s artefact came from TTFT after thinking


def test_sse_comments_are_ignored_and_a_truncated_reasoning_reply_fails(endpoint):
    endpoint.push(
        {
            "chunks": [
                ": keep-alive",
                {"reasoning_content": "thinking"},
                {"reasoning": "more"},
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 100},
            "finish_reason": "length",
        }
    )
    task = {"prompt": "q", "reference": "7"}
    workload = {"name": "math", "dataset": "x", "scorer": "numeric-match"}
    rows = rs.run_workload(workload, [task], endpoint.url, "m", Path("."), 128, 10, 1)
    assert rows[0]["status"] == "VALID"
    assert rows[0].get("invalid_reason") is None
    assert rows[0]["passed"] is False
    assert rows[0]["finish_reason"] == "length"


def test_a_mid_stream_error_chunk_is_an_endpoint_failure(endpoint):
    endpoint.push(
        {
            "chunks": [
                {"content": "ANSWER: 7"},
                {"raw": {"error": {"message": "engine dead", "code": 500}}},
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2},
            "finish_reason": "stop",
        }
    )
    task = {"prompt": "q", "reference": "7"}
    workload = {"name": "math", "dataset": "x", "scorer": "numeric-match"}
    rows = rs.run_workload(workload, [task], endpoint.url, "m", Path("."), 128, 10, 1)
    assert rows[0]["status"] == "INVALID"
    assert rows[0]["invalid_reason"] == "endpoint"
    assert "engine dead" in rows[0]["error"]


def test_a_correct_state_reached_at_max_turns_passes(endpoint):
    endpoint.push(
        _stream_tool_script("c1", "set_item", '{"key": "a", "qty": 1}'),
        _stream_tool_script("c2", "list_items", "{}"),
    )
    task = _tool_task({"items": {"a": 1}}, {"items": {"a": 0}}, max_turns=2)
    row = _run_tool(endpoint, task, max_turns=2)
    assert row["status"] == "VALID"
    assert row["passed"] is True
    assert row["turns"] == 2


# ---------------------------------------------------------------- aggregation
def _row(
    workload,
    passed,
    wall,
    tin=100,
    tout=50,
    status="VALID",
    repeat=0,
    ttft=None,
    invalid_reason=None,
    task=None,
    finish_reason=None,
    **extra,
):
    row = {
        "workload": workload,
        "status": status,
        "passed": passed,
        "wall_s": wall,
        "tokens_in": tin,
        "tokens_out": tout,
        "repeat": repeat,
        "finish_reason": finish_reason,
    }
    if ttft is not None:
        row["ttft_s"] = ttft
    if invalid_reason is not None:
        row["invalid_reason"] = invalid_reason
    if task is not None:
        row["task"] = task
    row.update(extra)
    return row


def test_aggregate_reports_accuracy_time_cost_and_counts_invalid_as_not_passed():
    rows = [
        _row("math", True, 1.0),
        _row("math", False, 3.0),
        _row("math", True, 2.0, status="INVALID"),
    ]
    summary = rs.aggregate(
        rows,
        repeats=1,
        price_node_per_hour=1.0,
        workload_elapsed_s={"math": 3600.0},
    )
    row = summary["rows"][0]
    assert row["valid"] == 2
    assert row["accuracy_valid"] == 0.5
    assert row["accuracy_all"] == round(1 / 3, 4)  # the INVALID attempt counts
    assert row["time_per_task_s"] == 2.0  # every attempted wall is included
    assert row["time_per_task_mean_s"] == 2.0
    assert row["cost_per_task_usd"] is None
    assert row["cost_status"] == "UNPRICED"
    assert row["compute_cost_per_task_usd"] == round(1.0 / 3, 12)
    assert row["cost_label"] == "TOKEN_USAGE"
    assert row["compute_cost_label"] == "NOT-AA(compute cost)"


def test_compute_cost_uses_node_wall_time_without_replacing_token_cost():
    rows = [_row("math", True, 1.0, task=task) for task in range(4)]
    summary = rs.aggregate(
        rows,
        repeats=1,
        concurrency=4,
        price_in=3.0,
        price_out=15.0,
        price_node_per_hour=2.0,
        workload_elapsed_s={"math": 1800.0},
    )
    row = summary["rows"][0]
    assert row["cost_per_task_usd"] == 0.00105
    assert row["compute_cost_per_task_usd"] == 0.5 * 2.0 / 4
    assert row["concurrency"] == summary["concurrency"] == 4
    assert summary["concurrencies"] == [4]
    lines = rs.verdict_lines(summary)
    assert "cost_per_task=$0.001050000000 TOKEN_USAGE" in lines[0]
    assert any(
        line.startswith("SUITE-COMPUTE:") and "NOT-AA(compute cost)" in line
        for line in lines
    )


def test_token_prices_produce_the_primary_per_attempt_cost():
    rows = [_row("math", True, 1.0, tin=100, tout=50)]
    summary = rs.aggregate(rows, price_in=3.0, price_out=15.0, repeats=1)
    row = summary["rows"][0]
    assert row["priced"] is True
    assert row["cost_per_task_usd"] == 0.00105
    assert row["cost_label"] == "TOKEN_USAGE"
    assert row["token_priced"] is True
    assert row["cost_per_mtok_usd"] == (100 * 3 + 50 * 15) / 150
    assert any("SUITE-COST:" in line for line in rs.verdict_lines(summary))


def test_without_a_price_cost_is_none_rather_than_a_plausible_rate():
    summary = rs.aggregate([_row("math", True, 1.0)], repeats=1)
    assert summary["rows"][0]["cost_per_task_usd"] is None
    assert summary["rows"][0]["priced"] is False
    assert "UNPRICED" in "\n".join(rs.verdict_lines(summary))


def test_explicit_zero_token_prices_mean_free_not_unpriced():
    summary = rs.aggregate(
        [_row("math", True, 1.0)], price_in=0.0, price_out=0.0, repeats=1
    )
    row = summary["rows"][0]
    assert row["cost_per_task_usd"] == 0
    assert row["priced"] is True and row["cost_status"] == "PRICED"
    assert "cost_per_task=$0.000000000000" in rs.verdict_lines(summary)[0]


def test_an_all_invalid_attempted_cell_reports_zero_accuracy_not_not_run():
    summary = rs.aggregate([_row("tool-use", False, 0.0, status="INVALID")])
    line = rs.verdict_lines(summary)[0]
    assert "NOT-RUN" not in line
    assert "accuracy_all=0.0000" in line and "accuracy_valid=n/a" in line
    assert "time_per_task=n/a" in line and "speed_excluded=1" in line


def test_verdict_line_carries_provenance_and_the_valid_counts():
    summary = rs.aggregate(
        [_row("math", True, 1.5), _row("math", False, 2.5)], 1.0, 1.0, 3
    )
    line = rs.verdict_lines(summary)[0]
    assert "accuracy_all=0.5000" in line
    assert "accuracy_valid=0.5000" in line
    assert "valid=2/2" in line and "DIAGNOSTIC-NOT-AA(" in line
    assert "concurrency=1" in line
    assert line.index("accuracy_all") < line.index("accuracy_valid")


def test_report_includes_the_spread_across_repeats():
    rows = [
        _row("math", True, 1.0, repeat=0, task=0),
        _row("math", False, 1.0, repeat=0, task=1),
        _row("math", True, 2.0, repeat=1, task=0),
        _row("math", True, 2.0, repeat=1, task=1),
    ]
    summary = rs.aggregate(rows, 0, 0, repeats=2)
    row = summary["rows"][0]
    assert row["accuracy_valid"] == 0.75
    assert row["accuracy_all"] == 0.75
    assert row["accuracy_spread"] == 0.5
    assert row["time_per_task_spread_s"] == 1.0
    assert row["repeats"] == 2
    line = rs.verdict_lines(summary)[0]
    assert "acc_spread=0.5000" in line and "time_spread=1.000s" in line


def test_derived_time_needs_an_aa_speed_and_never_mixes_medians():
    rows = [
        _row("math", True, 2.0, tout=100, ttft=0.5),
        _row("math", True, 8.0, tout=200, ttft=0.5),
    ]
    summary = rs.aggregate(rows, 0, 0, repeats=1, aa_output_speed=40.0)
    row = summary["rows"][0]
    assert row["derived_time_per_task_s"] == round(150 / 40.0, 3)
    assert (
        row["derived_label"]
        == "DERIVED(AA-v3 formula; ours, not AA-measured; speed=40tok/s)"
    )
    decode_speed = statistics.median([100 / 1.5, 200 / 7.5])
    assert row["decode_tok_s"] == round(decode_speed, 3)
    line = rs.verdict_lines(summary)[0]
    assert "DIAGNOSTIC-NOT-AA(clean-request-spans)" in line
    assert "DERIVED(AA-v3 formula; ours, not AA-measured; speed=40tok/s)" in line


def test_without_an_aa_speed_no_derived_time_is_invented():
    rows = [
        _row("math", True, 2.0, tout=100, ttft=0.5),
        _row("math", True, 8.0, tout=200, ttft=0.5),
    ]
    summary = rs.aggregate(rows, repeats=1)
    row = summary["rows"][0]
    assert row["task_level_output_speed_tok_s"] == 37.5
    assert row["output_speed_mean_tok_s"] == 37.5
    assert row["output_speed_p50_tok_s"] == 37.5
    assert row["derived_time_per_task_s"] is None
    assert row["derived_label"] == "NOT-AA(no external output speed)"
    assert "DERIVED(AA-v3)" not in rs.verdict_lines(summary)[0]


def test_multi_step_decode_subtracts_every_turns_ttft():
    row = {
        "workload": "tool-use",
        "task": 0,
        "repeat": 0,
        "status": "VALID",
        "passed": True,
        "wall_s": 10.0,
        "ttft_s": 1.0,
        "turn_ttft_s": [1.0, 2.0],
        "tokens_in": 10,
        "tokens_out": 100,
        "turns": 2,
        "finish_reason": "stop",
    }
    summary = rs.aggregate([row], 0, 0, repeats=1)
    assert summary["rows"][0]["decode_tok_s"] == round(100 / 7.0, 3)
    assert summary["rows"][0]["decode_tok_s"] != round(100 / 9.0, 3)


def test_missing_usage_is_not_guessed_and_makes_headline_metrics_incomplete():
    rows = [_row("math", True, 1.0, tin=None, tout=None)]
    summary = rs.aggregate(rows, price_in=3.0, price_out=15.0, repeats=1)
    row = summary["rows"][0]
    assert row["usage_missing"] == 1
    assert row["derived_time_per_task_s"] is None
    assert row["derived_label"] == "NOT-AA(no usage)"
    assert row["cost_per_task_usd"] is None
    assert row["cost_status"] == "INCOMPLETE_USAGE"
    assert row["known_cost_per_task_usd"] == 0
    assert row["output_speed_mean_tok_s"] is None
    assert row["output_speed_p50_tok_s"] is None
    assert row["speed_missing"] == 1
    line = rs.verdict_lines(summary)[0]
    assert "usage_missing=1" in line and "INCOMPLETE_USAGE" in line


def test_incomplete_usage_never_shrinks_the_cost_or_speed_denominator():
    rows = [
        _row("math", True, 2.0, tin=100, tout=50),
        _row(
            "math",
            True,
            2.0,
            tin=None,
            tout=None,
            known_tokens_in=10,
            known_tokens_out=20,
        ),
    ]
    summary = rs.aggregate(
        rows,
        price_in=3.0,
        price_out=15.0,
        aa_output_speed=40,
        workload_elapsed_s={"math": 4.0},
    )
    row = summary["rows"][0]
    assert row["usage_missing"] == row["speed_missing"] == 1
    assert row["derived_time_per_task_s"] is None
    assert row["output_speed_mean_tok_s"] is None
    assert row["output_speed_p50_tok_s"] is None
    assert row["known_output_speed_mean_tok_s"] == 25
    assert row["throughput_tok_s"] is None
    assert row["cost_per_task_usd"] is None
    assert row["cost_per_mtok_usd"] is None
    assert row["known_cost_per_task_usd"] == 0.00069
    assert row["known_cost_label"] == "LOWER_BOUND(token usage)"


def test_truncated_answers_are_counted_on_the_suite_line(endpoint):
    endpoint.push(_text_script("42", finish_reason="length"))
    endpoint.push(_text_script("42", finish_reason="stop"))
    tasks = [
        {"prompt": "first", "reference": "42"},
        {"prompt": "second", "reference": "42"},
    ]
    workload = {"name": "math", "dataset": "x", "scorer": "numeric-match"}
    rows = rs.run_workload(workload, tasks, endpoint.url, "m", Path("."), 128, 10, 1)
    assert [r["finish_reason"] for r in rows] == ["length", "stop"]
    summary = rs.aggregate(rows, 0, 0, repeats=1)
    assert summary["rows"][0]["truncated"] == 1
    assert "truncated=1" in rs.verdict_lines(summary)[0]


def test_endpoint_failures_count_toward_the_endpoint_error_rate(endpoint):
    task = {"prompt": "1+1?", "reference": "2"}
    workload = {"name": "math", "dataset": "x", "scorer": "numeric-match"}
    rows = rs.run_workload(
        workload, [task, task], endpoint.url, "m", Path("."), 128, 10, 1
    )
    assert [r["invalid_reason"] for r in rows] == ["endpoint", "endpoint"]
    summary = rs.aggregate(rows, 0, 0, repeats=1)
    assert summary["rows"][0]["endpoint_error_rate"] == 1.0
    assert "error_rate=1.0000" in rs.verdict_lines(summary)[0]


def test_timed_out_tasks_count_against_accuracy_all_and_enter_time_censored():
    passed = _row("math", True, 1.0, task=0)
    timed = _row(
        "math", False, 10.0, status="INVALID", invalid_reason="endpoint", task=1
    )
    timed["timed_out"] = True
    summary = rs.aggregate([passed, timed], 0, 0, repeats=1)
    row = summary["rows"][0]
    assert row["accuracy_all"] == 0.5
    assert row["accuracy_valid"] == 1.0
    assert row["censored"] == 1
    assert row["time_per_task_s"] == 1.0
    assert row["failed_attempt_time_p50_s"] == 10.0
    line = rs.verdict_lines(summary)[0]
    assert "censored=1" in line


def test_check_failures_do_not_count_as_endpoint_errors():
    rows = [
        _row("code-edit", False, 1.0, status="INVALID", invalid_reason="check"),
        _row("code-edit", True, 1.0),
    ]
    summary = rs.aggregate(rows, 0, 0, repeats=1)
    assert summary["rows"][0]["endpoint_error_rate"] == 0.0


def test_a_high_check_invalid_rate_prints_a_loud_warning():
    rows = [
        _row("code-edit", False, 1.0, status="INVALID", invalid_reason="check")
        for _ in range(2)
    ] + [_row("code-edit", True, 1.0) for _ in range(8)]
    lines = rs.verdict_lines(rs.aggregate(rows, 0, 0, repeats=1))
    assert lines[0] == (
        "SUITE-WARN: workload=code-edit check_invalid=2/10 concurrency=1"
    )
    assert any(line.startswith("SUITE: workload=code-edit") for line in lines)


def test_a_tenth_check_invalid_does_not_warn():
    rows = [
        _row("code-edit", False, 1.0, status="INVALID", invalid_reason="check"),
        *[_row("code-edit", True, 1.0) for _ in range(9)],
    ]
    lines = rs.verdict_lines(rs.aggregate(rows, 0, 0, repeats=1))
    assert all(not line.startswith("SUITE-WARN") for line in lines)


def test_endpoint_invalid_does_not_trigger_the_check_warning():
    rows = [
        _row("math", False, 0.0, status="INVALID", invalid_reason="endpoint")
        for _ in range(5)
    ]
    summary = rs.aggregate(rows, 0, 0, repeats=1)
    assert summary["rows"][0]["check_invalid"] == 0
    assert all(not line.startswith("SUITE-WARN") for line in rs.verdict_lines(summary))


def test_attempt_metrics_match_hand_math_including_failures_and_wrong_answers():
    rows = [
        _row("math", True, 1, tout=100, concurrency=2),
        _row("math", False, 2, tout=100, concurrency=2, short_answer=True),
        _row(
            "math",
            False,
            3,
            tout=25,
            status="INVALID",
            concurrency=2,
            invalid_reason="endpoint",
            http_status=429,
            known_tokens_out=25,
        ),
        _row(
            "math",
            False,
            10,
            tout=0,
            status="INVALID",
            concurrency=2,
            invalid_reason="endpoint",
            timed_out=True,
        ),
    ]
    summary = rs.aggregate(
        rows, price_in=0.3, price_out=1.2, workload_elapsed_s={("math", 2): 12}
    )
    row = summary["rows"][0]
    assert row["accuracy_all"] == 0.25 and row["accuracy_valid"] == 0.5
    assert row["output_speed_mean_tok_s"] == 37.5
    assert row["task_level_output_speed_tok_s"] == 37.5
    assert row["output_speed_p50_tok_s"] == 25
    assert row["time_per_task_mean_s"] == 1.5
    assert row["time_per_task_s"] == 1.5
    assert row["failed_attempt_time_mean_s"] == 6.5
    assert row["endpoint_error_rate"] == row["error_rate"] == 0.5
    assert row["http_429"] == 1 and row["http_429_rate"] == 0.25
    assert row["censored"] == row["short_answer"] == 1
    assert row["throughput_tok_s"] == round(200 / 12, 3)
    assert row["cost_per_task_usd"] == 0.0000975
    line = rs.verdict_lines(summary)[0]
    for metric in (
        "accuracy_all=0.2500",
        "time_per_task_p50=1.500s",
        "time_per_task_mean=1.500s",
        "error_rate=0.5000",
        "http_429=1",
        "output_speed_mean_tok_s=37.500",
        "output_speed_p50_tok_s=25.000",
        "throughput_tok_s=16.667",
        "concurrency=2",
    ):
        assert metric in line


def test_all_endpoint_failures_have_zero_speed_even_without_usage_or_duration():
    rows = [
        _row(
            "math",
            False,
            0,
            tin=None,
            tout=None,
            status="INVALID",
            invalid_reason="endpoint",
            http_status=429,
        ),
        _row(
            "math",
            False,
            10,
            tin=None,
            tout=None,
            status="INVALID",
            invalid_reason="endpoint",
            timed_out=True,
        ),
    ]
    summary = rs.aggregate(rows, workload_elapsed_s={"math": 10})
    row = summary["rows"][0]
    assert row["output_speed_mean_tok_s"] == row["output_speed_p50_tok_s"] == 0
    assert row["speed_missing"] == row["speed_excluded"] == 0
    assert row["throughput_tok_s"] == 0 and row["usage_missing"] == 0
    assert row["failed_requests_without_usage"] == 2
    assert row["time_per_task_s"] is row["time_per_task_mean_s"] is None
    assert row["failed_attempt_time_mean_s"] == 5
    assert "accuracy_all=0.0000" in rs.verdict_lines(summary)[0]


def test_cells_keep_the_same_task_identity_at_different_concurrencies_separate():
    rows = [
        _row("math", True, 1, task=0, concurrency=1),
        _row("math", False, 2, task=0, concurrency=4),
        _row("math", True, 4, task=0, repeat=1, concurrency=4),
    ]
    summary = rs.aggregate(
        rows, workload_elapsed_s={("math", 1): 1, ("math", 4): 4, "math": 999}
    )
    assert summary["concurrency"] == summary["concurrencies"] == [1, 4]
    first, second = summary["rows"]
    assert first["tasks"] == second["tasks"] == 1
    assert first["attempts"] == 1 and second["attempts"] == 2
    assert first["accuracy_all"] == 1 and second["accuracy_all"] == 0.5
    assert first["repeats"] == 1 and second["repeats"] == 2
    assert first["workload_elapsed_s"] == 1 and second["workload_elapsed_s"] == 4
    assert first["throughput_tok_s"] == 50 and second["throughput_tok_s"] == 25
    assert sum(line.startswith("SUITE:") for line in rs.verdict_lines(summary)) == 2


def test_cache_pricing_uses_total_output_including_reasoning_and_exact_precision():
    rows = [
        _row(
            "math",
            True,
            1,
            tin=100,
            tout=100,
            cached_tokens=40,
            reasoning_tokens=60,
            cached_tokens_assumed_uncached=False,
        ),
        _row("math", False, 1, tin=200, tout=100),
    ]
    row = rs.aggregate(rows, price_in=0.30, price_cached=0.006, price_out=1.20)["rows"][
        0
    ]
    assert row["cost_per_task_usd"] == 0.00015912
    assert [
        rs.aggregate([item], price_in=0.30, price_cached=0.006, price_out=1.20)["rows"][
            0
        ]["cost_per_task_usd"]
        for item in rows
    ] == [0.00013824, 0.00018]
    assert row["known_cost_per_task_usd"] == 0.00015912
    assert row["cost_status"] == "PRICED"
    assert row["cached_tokens_assumed_uncached"] == 1
    assert row["usage_missing"] == 0
    assert "cost_per_task=$0.000159120000" in rs.verdict_lines({"rows": [row]})[0]


@pytest.mark.parametrize(
    "extra,prices,expected",
    [
        ({}, {"price_in": 0.3}, 0.00003),
        ({"cached_tokens": 40}, {"price_in": 0.3, "price_out": 1.2}, 0.000138),
        (
            {"cache_write_tokens": 40},
            {"price_in": 0.3, "price_out": 1.2},
            0.000138,
        ),
    ],
)
def test_missing_applicable_rates_do_not_understate_primary_cost(
    extra, prices, expected
):
    row = rs.aggregate([_row("math", True, 1, tin=100, tout=100, **extra)], **prices)[
        "rows"
    ][0]
    assert row["cost_per_task_usd"] is None
    assert row["cost_status"] == "INCOMPLETE_PRICING"
    assert row["known_cost_per_task_usd"] == expected
    assert row["priced"] is False


def test_cache_write_subset_of_prompt_is_not_double_billed():
    row = rs.aggregate(
        [_row("math", True, 1, tin=100, tout=100, cache_write_tokens=40)],
        price_in=0.3,
        price_out=1.2,
        price_cache_write=0.6,
    )["rows"][0]
    assert row["cost_per_task_usd"] == 0.000162
    assert row["cost_status"] == "PRICED"


@pytest.mark.parametrize("duration", [None, 0, -1, float("nan"), float("inf")])
def test_missing_completed_duration_is_not_silently_dropped_from_speed(duration):
    rows = [
        _row("math", True, 1, tout=100),
        _row("math", False, 2, tout=100, request_wall_s=duration),
    ]
    row = rs.aggregate(rows)["rows"][0]
    assert row["output_speed_mean_tok_s"] is None
    assert row["output_speed_p50_tok_s"] is None
    assert row["speed_missing"] == 1 and row["speed_excluded"] == 0
    assert row["known_output_speed_mean_tok_s"] == 100


def test_request_speed_and_decode_exclude_local_tools_and_check_invalid_samples():
    rows = [
        _row("tool-use", True, 12, tout=100, request_wall_s=2, ttft=1),
        _row(
            "tool-use",
            False,
            0,
            status="INVALID",
            invalid_reason="check",
            endpoint_failure=False,
        ),
        _row(
            "tool-use",
            False,
            3,
            tin=None,
            tout=None,
            status="INVALID",
            invalid_reason="endpoint",
            endpoint_failure=True,
            known_tokens_in=10,
            known_tokens_out=20,
            ttft=1,
        ),
    ]
    row = rs.aggregate(rows, price_in=0.3, price_out=1.2)["rows"][0]
    assert row["output_speed_mean_tok_s"] == row["output_speed_p50_tok_s"] == 25
    assert row["speed_excluded"] == 1 and row["speed_missing"] == 0
    assert row["decode_tok_s"] == 100
    assert row["time_per_task_s"] == row["time_per_task_mean_s"] == 12
    assert row["failed_attempt_time_mean_s"] == 3
    assert row["usage_missing"] == 0
    assert row["cost_per_task_usd"] == 0.000089
    assert row["known_cost_per_task_usd"] == 0.000089


# ---------------------------------------------------------------- requirements
@pytest.mark.parametrize(
    "requirement", ["definitely-not-installed-benchsuite==1.0", "numpy==0"]
)
def test_an_unmet_requirement_makes_the_task_invalid_without_calling(
    endpoint, requirement
):
    task = {
        "prompt": "unused",
        "files": {"test_solution.py": "def test_x():\n    assert True\n"},
        "reference": "test_solution.py",
        "requires": [requirement],
    }
    workload = {"name": "code-edit", "dataset": "x", "scorer": "test-pass"}
    rows = rs.run_workload(workload, [task], endpoint.url, "m", Path("."), 128, 10, 1)
    assert rows[0]["status"] == "INVALID"
    assert rows[0]["invalid_reason"] == "check"
    assert rows[0]["detail"].startswith("requires: ")
    assert endpoint.requests == []


def test_a_matching_requirement_lets_the_task_run(endpoint):
    endpoint.push(_text_script("def answer():\n    return 7\n"))
    task = {
        "prompt": "return seven",
        "files": {
            "test_solution.py": (
                "from solution import answer\n\n\n"
                "def test_answer():\n    assert answer() == 7\n"
            ),
        },
        "reference": "test_solution.py",
        "requires": ["pytest>=8"],
    }
    workload = {"name": "code-edit", "dataset": "x", "scorer": "test-pass"}
    rows = rs.run_workload(workload, [task], endpoint.url, "m", Path("."), 128, 10, 1)
    assert rows[0]["status"] == "VALID"
    assert rows[0]["passed"] is True


def test_a_scorer_exception_is_invalid_check_and_does_not_kill_the_run(
    endpoint, monkeypatch
):
    endpoint.push(_text_script("42"))

    def boom(*args, **kwargs):
        raise ZeroDivisionError("scorer bug")

    monkeypatch.setitem(rs.SCORERS, "boom", boom)
    workload = {"name": "math", "dataset": "x", "scorer": "boom"}
    rows = rs.run_workload(
        workload,
        [{"prompt": "q", "reference": "42"}],
        endpoint.url,
        "m",
        Path("."),
        128,
        10,
        1,
    )
    assert rows[0]["status"] == "INVALID"
    assert rows[0]["invalid_reason"] == "check"
    assert "scorer error: ZeroDivisionError" in rows[0]["detail"]


def test_run_workload_reports_finished_rows_to_the_callback(endpoint):
    for answer in "1234":
        endpoint.push(_text_script(answer))
    tasks = [
        {"prompt": "q", "reference": "1"},
        {"prompt": "q", "reference": "2"},
        {"prompt": "q", "reference": "3"},
        {"prompt": "q", "reference": "4"},
    ]
    seen = []
    workload = {"name": "math", "dataset": "x", "scorer": "numeric-match"}
    rows = rs.run_workload(
        workload,
        tasks,
        endpoint.url,
        "m",
        Path("."),
        128,
        10,
        1,
        concurrency=2,
        on_row=seen.append,
    )
    assert len(seen) == 4 and {row["task"] for row in seen} == {0, 1, 2, 3}
    assert [row["task"] for row in rows] == [0, 1, 2, 3]


def test_load_workload_reads_gzip(tmp_path):
    import gzip
    import hashlib

    path = tmp_path / "tasks.jsonl.gz"
    payload = json.dumps({"prompt": "q"}) + "\n"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(payload)
    workload = {"dataset": "tasks.jsonl.gz"}
    assert rs.load_workload(workload, tmp_path) == [{"prompt": "q"}]
    assert (
        rs.sha256_gzip_content(path)
        == hashlib.sha256(payload.encode()).hexdigest()[:16]
    )


def test_main_records_the_uncompressed_hash_for_a_gzip_dataset(
    endpoint, tmp_path, monkeypatch, capsys
):
    import gzip
    import hashlib

    payload = json.dumps({"prompt": "1+1?", "reference": "2"}) + "\n"
    with gzip.open(tmp_path / "math.jsonl.gz", "wt", encoding="utf-8") as handle:
        handle.write(payload)
    suite = {
        "workloads": [
            {
                "name": "math",
                "dataset": "math.jsonl.gz",
                "scorer": "numeric-match",
                "tasks": 1,
            }
        ]
    }
    (tmp_path / "suite.json").write_text(json.dumps(suite))
    endpoint.push(_text_script("2"))
    monkeypatch.setattr(
        rs.sys,
        "argv",
        [
            "run_suite.py",
            "--suite",
            str(tmp_path / "suite.json"),
            "--root",
            str(tmp_path),
            "--url",
            endpoint.url,
            "--model",
            "m",
            "--out",
            str(tmp_path / "out"),
            "--concurrency",
            "1",
        ],
    )
    assert rs.main() == 0
    out = capsys.readouterr().out
    assert (
        "uncompressed_sha256=" + hashlib.sha256(payload.encode()).hexdigest()[:16]
        in out
    )
    assert read_jsonl(tmp_path / "out" / "tasks.jsonl")[0]["passed"] is True


# ---------------------------------------------------------------- end to end
@pytest.mark.parametrize("concurrency", [None, 3])
def test_main_uses_the_raised_default_max_tokens_and_the_suite_repeats(
    endpoint, tmp_path, monkeypatch, capsys, concurrency
):
    (tmp_path / "math.jsonl").write_text(
        json.dumps({"prompt": "1+1?", "reference": "2", "requires": ["pytest>=8"]})
        + "\n"
    )
    suite = {
        "repeats": 2,
        "workloads": [
            {
                "name": "math",
                "dataset": "math.jsonl",
                "scorer": "numeric-match",
                "tasks": 1,
            }
        ],
    }
    (tmp_path / "suite.json").write_text(json.dumps(suite))
    levels = [concurrency] if concurrency is not None else [1, 10]
    for _ in range(2 * len(levels)):
        endpoint.push(_text_script("2"))
    monkeypatch.setattr(
        rs.sys,
        "argv",
        [
            "run_suite.py",
            "--suite",
            str(tmp_path / "suite.json"),
            "--root",
            str(tmp_path),
            "--url",
            endpoint.url,
            "--model",
            "m",
            "--out",
            str(tmp_path / "out"),
        ],
    )
    if concurrency is not None:
        rs.sys.argv.extend(["--concurrency", str(concurrency)])
    assert rs.main() == 0
    assert [request["max_tokens"] for request in endpoint.requests] == [32768] * (
        2 * len(levels)
    )
    output = capsys.readouterr().out
    assert "SUITE-REQUIRES: workload=math ok=1/1" in output
    for level in levels:
        assert (
            f"SUITE-LOAD: workload=math tasks=1 repeats=2 concurrency={level}" in output
        )
    rows = read_jsonl(tmp_path / "out" / "tasks.jsonl")
    rows.sort(key=lambda row: (row["concurrency"], row["repeat"], row["task"]))
    assert [row["repeat"] for row in rows] == [0, 1] * len(levels)
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert summary["concurrencies"] == levels
    assert all(row["repeats"] == 2 for row in summary["rows"])
    assert [row["concurrency"] for row in summary["rows"]] == levels


def test_concurrency_reduces_suite_elapsed_time_without_changing_results(
    endpoint, tmp_path, monkeypatch
):
    """Delayed HTTP requests overlap; request latency is not suite throughput."""
    tasks = [
        {"prompt": str(index), "reference": str(index if index != 1 else 99)}
        for index in range(3)
    ] + [
        {
            "prompt": "unused",
            "reference": "0",
            "requires": ["definitely-not-installed-benchsuite==1.0"],
        }
    ]
    (tmp_path / "math.jsonl").write_text(
        "".join(json.dumps(task) + "\n" for task in tasks)
    )
    suite_path = tmp_path / "suite.json"
    suite_path.write_text(
        json.dumps(
            {
                "repeats": 2,
                "workloads": [
                    {
                        "name": "math",
                        "dataset": "math.jsonl",
                        "scorer": "numeric-match",
                    }
                ],
            }
        )
    )
    completed = []

    def respond(request):
        prompt = request["messages"][0]["content"]
        time.sleep(0.4 if prompt == "0" else 0.1)
        completed.append(prompt)
        return _text_script(prompt, chunk_delay=0.01)

    elapsed, results = {}, {}
    for concurrency in (1, 4):
        completed.clear()
        endpoint.push(*([respond] * 6))
        out = tmp_path / f"out-{concurrency}"
        monkeypatch.setattr(
            rs.sys,
            "argv",
            [
                "run_suite.py",
                "--suite",
                str(suite_path),
                "--root",
                str(tmp_path),
                "--url",
                endpoint.url,
                "--model",
                "m",
                "--out",
                str(out),
                "--concurrency",
                str(concurrency),
            ],
        )
        started = time.monotonic()
        assert rs.main() == 3
        elapsed[concurrency] = time.monotonic() - started
        rows = read_jsonl(out / "tasks.jsonl")
        rows.sort(key=lambda row: (row["repeat"], row["task"]))
        assert {(row["repeat"], row["task"]) for row in rows} == {
            (repeat, index) for repeat in range(2) for index in range(4)
        }
        assert [row["status"] for row in rows] == [
            "VALID",
            "VALID",
            "VALID",
            "INVALID",
        ] * 2
        assert [row["passed"] for row in rows] == [True, False, True, False] * 2
        for row in rows:
            if row["status"] == "VALID":
                assert row["wall_s"] >= row["ttft_s"] >= 0.09
        results[concurrency] = [
            {
                key: value
                for key, value in row.items()
                if key
                not in {
                    "wall_s",
                    "request_wall_s",
                    "ttft_s",
                    "concurrency",
                    "c",
                    "request_spans_s",
                    "parent_wall_s",
                }
            }
            for row in rows
        ]
    assert completed != ["0", "1", "2"] * 2
    assert results[4] == results[1]
    assert elapsed[4] < elapsed[1] * 0.8


@pytest.mark.parametrize("concurrency", [0, -1])
def test_concurrency_below_one_is_rejected_before_running(
    tmp_path, monkeypatch, capsys, concurrency
):
    monkeypatch.setattr(
        rs.sys,
        "argv",
        [
            "run_suite.py",
            "--url",
            "http://unused",
            "--model",
            "m",
            "--out",
            str(tmp_path / "out"),
            "--concurrency",
            str(concurrency),
        ],
    )
    with pytest.raises(SystemExit) as exc:
        rs.main()
    assert exc.value.code == 2
    assert "concurrency must be at least 1" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
    with pytest.raises(ValueError, match="concurrency must be at least 1"):
        rs.run_workload({}, [], "", "", tmp_path, 128, 10, 1, concurrency=concurrency)


def test_main_reports_a_missing_requirement_and_invalidates_the_task(
    endpoint, tmp_path, monkeypatch, capsys
):
    (tmp_path / "code.jsonl").write_text(
        json.dumps(
            {
                "prompt": "unused",
                "files": {"test_solution.py": "def test_x():\n    assert True\n"},
                "reference": "test_solution.py",
                "requires": ["definitely-not-installed-benchsuite==1.0"],
            }
        )
        + "\n"
    )
    suite = {
        "workloads": [
            {
                "name": "code-edit",
                "dataset": "code.jsonl",
                "scorer": "test-pass",
                "tasks": 1,
            }
        ]
    }
    (tmp_path / "suite.json").write_text(json.dumps(suite))
    monkeypatch.setattr(
        rs.sys,
        "argv",
        [
            "run_suite.py",
            "--suite",
            str(tmp_path / "suite.json"),
            "--root",
            str(tmp_path),
            "--url",
            endpoint.url,
            "--model",
            "m",
            "--out",
            str(tmp_path / "out"),
        ],
    )
    assert rs.main() == 3
    out = capsys.readouterr().out
    assert "SUITE-REQUIRES: workload=code-edit ok=0/1" in out
    assert "NO-COMPLETED-TASKS" in out
    assert "SUITE-DONE" not in out
    assert "not installed" in out
    rows = read_jsonl(tmp_path / "out" / "tasks.jsonl")
    assert rows[0]["status"] == "INVALID"
    assert rows[0]["detail"].startswith("requires: ")
    assert endpoint.requests == []


# ---------------------------------------------------------------- suite definition
def test_the_shipped_suite_has_eight_workloads_with_valid_field_mappings():
    suite = json.loads((RUNNER.parent / "suite.json").read_text())
    assert suite["repeats"] == 3
    assert all(workload["repeats"] == 1 for workload in suite["workloads"])
    assert [workload["name"] for workload in suite["workloads"]] == [
        "code-edit",
        "math",
        "science",
        "tool-use",
        "repo-qa-1k",
        "repo-qa-10k",
        "repo-qa-100k",
        "repo-qa-closed",
    ]
    assert [workload["tasks"] for workload in suite["workloads"]] == [
        69,
        100,
        100,
        50,
        30,
        30,
        30,
        90,
    ]
    assert [workload["category"] for workload in suite["workloads"]] == [
        "coding",
        "science",
        "science",
        "agentic",
        *(["knowledge"] * 4),
    ]
    for workload in suite["workloads"]:
        assert workload["scorer"] in set(rs.SCORERS) | {"test-pass"}
        assert workload["kind"] == (
            "multi-step" if workload["name"] == "tool-use" else "single-turn"
        )
        assert workload["max_tokens"] == 32768
        tasks = rs.load_workload(workload, _repo_root())
        if workload["name"].startswith("repo-qa-"):
            assert workload["dataset"].endswith(".jsonl.gz")
            assert workload["scorer"] == "exact-match"
        assert len(tasks) == workload["tasks"]
        for task in tasks:
            assert set(workload["fields"].values()) <= task.keys()
        if workload["name"] == "science":
            assert workload["fields"]["rel_tol"] == "rel_tol"


def test_a_missing_dataset_yields_no_tasks_so_the_runner_says_not_run(tmp_path):
    workload = {"name": "math", "dataset": "data/nope.jsonl", "tasks": 5}
    assert rs.load_workload(workload, tmp_path) == []


# ---------------------------------------------------------------- real HTTP regressions


def _http_suite_cli(tmp_path, endpoint, tasks, *, suite_settings=None, workload=None):
    """Keep the shipped profile definitions but use a tiny local task dataset."""
    suite = json.loads((RUNNER.parent / "suite.json").read_text())
    suite.update({"repeats": 1, "profile": "default", "price_profile": None})
    suite.update(suite_settings or {})
    cell = {"name": "math", "dataset": "tasks.jsonl", "scorer": "numeric-match"}
    cell.update(workload or {})
    suite["workloads"] = [cell]
    (tmp_path / "tasks.jsonl").write_text(
        "".join(json.dumps(task) + "\n" for task in tasks)
    )
    suite_path = tmp_path / "suite.json"
    suite_path.write_text(json.dumps(suite))
    return [
        str(RUNNER),
        "--suite",
        str(suite_path),
        "--root",
        str(tmp_path),
        "--url",
        endpoint.url,
        "--model",
        "m",
        "--out",
        str(tmp_path / "out"),
    ]


def test_real_http_failures_keep_zero_speeds_and_censored_timeout(endpoint):
    """HTTP errors and a socket timeout remain attempted tasks, not missing data."""
    timeout = 0.15
    error_usage = {"prompt_tokens": 999, "completion_tokens": 999}
    endpoint.push(
        _text_script("7", usage={"prompt_tokens": 10, "completion_tokens": 20}),
        _text_script("8", usage={"prompt_tokens": 10, "completion_tokens": 30}),
        {
            "status": 500,
            "body": {"error": {"message": "engine down"}, "usage": error_usage},
        },
        {
            "status": 429,
            "body": {"error": {"message": "rate limited"}, "usage": error_usage},
        },
        {**_text_script("7"), "header_delay": timeout * 3},
    )
    tasks = [{"prompt": str(index), "reference": "7"} for index in range(5)]
    workload = {"name": "math", "dataset": "x", "scorer": "numeric-match"}
    rows = rs.run_workload(
        workload,
        tasks,
        endpoint.url,
        "m",
        Path("."),
        128,
        timeout,
        1,
        concurrency=1,
    )
    assert len(endpoint.requests) == 5
    assert [row["status"] for row in rows] == ["VALID", "VALID"] + ["INVALID"] * 3
    assert [row["passed"] for row in rows] == [True, False, False, False, False]
    assert [row["http_status"] for row in rows[2:]] == [500, 429, None]
    assert all(row["endpoint_failure"] for row in rows[2:])
    assert "tim" in rows[-1]["error"].lower()
    assert rows[-1]["wall_s"] >= max(timeout, rows[-1]["observed_wall_s"])
    assert rows[-1]["request_wall_s"] >= timeout
    assert [row["known_tokens_out"] for row in rows[2:4]] == [999, 999]

    result = rs.aggregate(rows, 0, 0, repeats=1)["rows"][0]
    speeds = [row["tokens_out"] / row["request_wall_s"] for row in rows[:2]]
    speeds.extend([0.0] * 3)
    walls = [row["wall_s"] for row in rows[:2]]
    assert result["output_speed_mean_tok_s"] == pytest.approx(
        statistics.mean(speeds), abs=0.0005
    )
    assert result["output_speed_p50_tok_s"] == statistics.median(speeds) == 0
    assert result["time_per_task_mean_s"] == pytest.approx(
        statistics.mean(walls), abs=0.0005
    )
    assert result["time_per_task_s"] == pytest.approx(
        statistics.median(walls), abs=0.0005
    )
    assert result["accuracy_all"] == pytest.approx(1 / 5)
    assert result["accuracy_valid"] == pytest.approx(1 / 2)
    assert result["error_rate"] == pytest.approx(3 / 5)
    assert result["http_429"] == 1
    assert result["http_429_rate"] == pytest.approx(1 / 5)


def test_real_http_cache_pricing_and_final_answer_token_diagnostic(endpoint):
    """Completion usage includes reasoning; charge it once and diagnose final text."""
    endpoint.push(
        _text_script(
            "7",
            usage={
                "prompt_tokens": 100,
                "prompt_tokens_details": {"cached_tokens": 40},
                "completion_tokens": 100,
                "completion_tokens_details": {"reasoning_tokens": 60},
            },
        ),
        _json_text_script("7", usage={"prompt_tokens": 200, "completion_tokens": 100}),
    )
    workload = {"name": "math", "dataset": "x", "scorer": "numeric-match"}
    rows = rs.run_workload(
        workload,
        [{"prompt": "q", "reference": "7"}] * 2,
        endpoint.url,
        "m",
        Path("."),
        128,
        10,
        1,
        settings={"min_answer_tokens": 50},
    )
    assert all(row["passed"] and row["usage_complete"] for row in rows)
    assert [row["tokens_out"] for row in rows] == [100, 100]
    assert rows[0]["cached_tokens"] == rows[0]["known_cached_tokens"] == 40
    assert rows[0]["reasoning_tokens"] == 60
    assert rows[0]["answer_tokens"] == 40
    assert rows[0]["answer_tokens_verified"] is True
    assert rows[0]["short_answer"] is True
    assert rows[0]["cached_tokens_assumed_uncached"] is False
    assert rows[1]["cached_tokens_assumed_uncached"] is True
    assert rows[1]["answer_tokens"] == 100
    assert rows[1]["answer_tokens_verified"] is False
    assert rows[1]["short_answer"] is False
    result = rs.aggregate(
        rows,
        price_in=0.30,
        price_cached=0.006,
        price_out=1.20,
        repeats=1,
    )["rows"][0]
    assert result["cost_per_task_usd"] == pytest.approx(0.00015912)


def test_cli_aa_matrix_keeps_cell_results_settings_and_price_metadata(
    endpoint,
    tmp_path,
    monkeypatch,
):
    tasks = [
        {"prompt": prompt, "reference": "7"} for prompt in ("pass", "wrong", "429")
    ]
    argv = _http_suite_cli(tmp_path, endpoint, tasks, workload={"max_tokens": 32768})

    def respond(request):
        prompt = request["messages"][0]["content"]
        if prompt == "429":
            return {"status": 429}
        return _text_script("7" if prompt == "pass" else "8")

    endpoint.push(*([respond] * 6))
    monkeypatch.delenv("SUPERINFER_NOTIFY_WEBHOOK", raising=False)
    monkeypatch.setattr(
        rs.sys,
        "argv",
        argv
        + [
            "--concurrency",
            "1,10",
            "--profile",
            "aa",
            "--price-profile",
            "deepseek-v4.1-flash-1017",
            "--max-error-rate",
            "0.34",
        ],
    )
    assert rs.main() == 0
    assert len(endpoint.requests) == 6
    for request in endpoint.requests:
        assert request["temperature"] == 0.6
        assert request["top_p"] == 1
        assert request["reasoning_effort"] == "max"
        assert request["max_tokens"] == 65536
    rows = read_jsonl(tmp_path / "out" / "tasks.jsonl")
    assert [row["concurrency"] for row in rows] == [1] * 3 + [10] * 3
    assert [row["task"] for row in rows[:3]] == [0, 1, 2]
    for concurrency in (1, 10):
        cell = sorted(
            (row for row in rows if row["concurrency"] == concurrency),
            key=lambda row: row["task"],
        )
        assert [row["task"] for row in cell] == [0, 1, 2]
        assert [row["status"] for row in cell] == ["VALID", "VALID", "INVALID"]
        assert [row["passed"] for row in cell] == [True, False, False]
        assert all(row["evaluation"]["profile"] == "aa" for row in cell)
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert summary["concurrencies"] == [1, 10]
    assert summary["profile"] == "aa"
    assert summary["price_profile"] == "deepseek-v4.1-flash-1017"
    assert summary["aa_verified"] is False
    assert [row["concurrency"] for row in summary["rows"]] == [1, 10]
    for cell in summary["rows"]:
        assert cell["evaluation"]["profile"] == "aa"
        assert cell["accuracy_all"] == pytest.approx(1 / 3, abs=0.00005)
        assert cell["error_rate"] == pytest.approx(1 / 3, abs=0.00005)
        assert cell["http_429"] == 1


@pytest.mark.parametrize("overrides", [False, True])
def test_cli_explicit_settings_override_workload_suite_and_profile(
    endpoint,
    tmp_path,
    monkeypatch,
    overrides,
):
    argv = _http_suite_cli(
        tmp_path,
        endpoint,
        [{"prompt": "q", "reference": "7"}],
        suite_settings={
            "temperature": 0.2,
            "top_p": 0.9,
            "reasoning_effort": "high",
            "max_tokens": 222,
        },
        workload={
            "temperature": 0.4,
            "top_p": 0.7,
            "reasoning_effort": "max",
            "max_tokens": 333,
        },
    )
    argv += ["--concurrency", "1"]
    if overrides:
        argv += [
            "--profile",
            "aa",
            "--temperature",
            "0.8",
            "--top-p",
            "0.3",
            "--reasoning-effort",
            "default",
            "--max-tokens",
            "444",
        ]
    endpoint.push(_text_script("7"))
    monkeypatch.delenv("SUPERINFER_NOTIFY_WEBHOOK", raising=False)
    monkeypatch.setattr(rs.sys, "argv", argv)
    assert rs.main() == 0
    request = endpoint.requests[0]
    assert request["temperature"] == (0.8 if overrides else 0.4)
    assert request["top_p"] == (0.3 if overrides else 0.7)
    assert request["max_tokens"] == (444 if overrides else 333)
    if overrides:
        assert "reasoning_effort" not in request
    else:
        assert request["reasoning_effort"] == "max"


def test_cli_default_profile_preserves_server_default_reasoning(
    endpoint,
    tmp_path,
    monkeypatch,
):
    argv = _http_suite_cli(tmp_path, endpoint, [{"prompt": "q", "reference": "7"}])
    endpoint.push(_text_script("7"))
    monkeypatch.delenv("SUPERINFER_NOTIFY_WEBHOOK", raising=False)
    monkeypatch.setattr(rs.sys, "argv", argv + ["--concurrency", "1"])
    assert rs.main() == 0
    request = endpoint.requests[0]
    assert request["temperature"] == 0
    assert "top_p" not in request
    assert "reasoning_effort" not in request
    assert request["max_tokens"] == 32768


def test_real_http_coding_inherits_budget_and_keeps_solution_after_2048_tokens(
    endpoint,
    tmp_path,
    monkeypatch,
):
    """A valid implementation beyond the former task cap must reach the scorer."""
    task = json.loads(
        (RUNNER.parent / "data/code-edit.jsonl").read_text().splitlines()[0]
    )
    # Requirement/version gating is covered by the unmet-requirement tests.
    task.pop("requires")
    units = ["# padding\n"] * 3000 + [
        "def similar_elements(test_tup1, test_tup2):\n",
        "    return tuple(set(test_tup1) & set(test_tup2))\n",
    ]

    def capped_response(request):
        emitted = units[: request["max_tokens"]]
        return _text_script(
            "".join(emitted),
            usage={"prompt_tokens": 10, "completion_tokens": len(emitted)},
            finish_reason="stop" if len(emitted) == len(units) else "length",
        )

    argv = _http_suite_cli(
        tmp_path,
        endpoint,
        [task],
        workload={"name": "code-edit", "scorer": "test-pass"},
    )
    endpoint.push(capped_response, capped_response)
    monkeypatch.delenv("SUPERINFER_NOTIFY_WEBHOOK", raising=False)
    monkeypatch.setattr(rs.sys, "argv", argv + ["--concurrency", "1"])
    assert rs.main() == 0
    row = read_jsonl(tmp_path / "out" / "tasks.jsonl")[0]
    assert endpoint.requests[0]["max_tokens"] == 32768
    assert row["status"] == "VALID"
    assert row["passed"] is True
    assert row["finish_reason"] == "stop"
    assert row["tokens_out"] == len(units) > 2048

    capped_task = {**task, "max_tokens": 2048}
    capped = rs.run_workload(
        {"name": "code-edit", "dataset": "x", "scorer": "test-pass"},
        [capped_task],
        endpoint.url,
        "m",
        tmp_path,
        32768,
        10,
        1,
    )[0]
    assert endpoint.requests[1]["max_tokens"] == 2048
    assert capped["passed"] is False
    assert capped["finish_reason"] == "length"
    assert capped["tokens_out"] == 2048


@pytest.mark.parametrize("deadline_mode", [False, True])
def test_cli_sigint_flushes_completed_rows_and_waits_for_active_http_timeout(
    endpoint,
    tmp_path,
    deadline_mode,
):
    """Interrupt stops queued work but lets active socket I/O reach its timeout."""
    import os
    import signal
    import subprocess
    import sys

    timeout = 1.0
    second_started = threading.Event()
    release_second = threading.Event()
    journal = tmp_path / "out" / "tasks.jsonl"
    first_was_flushed = []

    def blocked_response(request):
        first_was_flushed.extend(read_jsonl(journal) if journal.exists() else [])
        second_started.set()
        release_second.wait(timeout=3)
        return _text_script("7")

    tasks = [{"prompt": str(index), "reference": "7"} for index in range(3)]
    argv = _http_suite_cli(tmp_path, endpoint, tasks)
    if deadline_mode:
        argv += ["--deadline-min", "0.1", "--deadline-grace-s", "0.1"]
    endpoint.push(_text_script("7"), blocked_response, _text_script("7"))
    env = os.environ.copy()
    env.pop("SUPERINFER_NOTIFY_WEBHOOK", None)
    process = subprocess.Popen(
        [
            sys.executable,
            "-I",
            *argv,
            "--concurrency",
            "1,10",
            "--timeout",
            str(timeout),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        cwd=RUNNER.parents[2],
    )
    try:
        assert second_started.wait(timeout=10), "child never started its second request"
        assert len(first_was_flushed) == 1
        assert first_was_flushed[0]["passed"] is True
        interrupted_at = time.monotonic()
        process.send_signal(signal.SIGINT)
        stdout, stderr = process.communicate(timeout=10)
        elapsed = time.monotonic() - interrupted_at
        assert process.returncode == 130, (stdout, stderr)
        assert elapsed >= timeout * 0.7
        rows = read_jsonl(journal)
        markers = [row for row in rows if row["status"] == "INTERRUPTED"]
        completed = [row for row in rows if row["status"] != "INTERRUPTED"]
        assert len(markers) == 1
        assert markers[0]["workload"] == "math"
        assert markers[0]["concurrency"] == 1
        assert [row["task"] for row in completed] == [0, 1]
        assert completed[0]["passed"] is True
        assert completed[1]["endpoint_failure"] is True
        assert completed[1]["wall_s"] >= max(timeout, completed[1]["observed_wall_s"])
        assert all(row["concurrency"] == 1 for row in completed)
        assert [r["messages"][0]["content"] for r in endpoint.requests] == ["0", "1"]
        summary = json.loads((tmp_path / "out" / "summary.json").read_text())
        assert summary["interrupted"] is True
        assert [row["concurrency"] for row in summary["rows"]] == [1]
    finally:
        release_second.set()
        if process.poll() is None:
            process.kill()
        process.communicate(timeout=5)


# ---------------------------------------------------------------- run trust gates
@pytest.mark.parametrize("threshold", [None, 1.0])
def test_cli_all_429_is_failed_even_when_the_error_threshold_is_one(
    endpoint, tmp_path, monkeypatch, capsys, threshold
):
    argv = _http_suite_cli(tmp_path, endpoint, [{"prompt": "q", "reference": "7"}])
    endpoint.push({"status": 429})
    argv += ["--concurrency", "1", "--price-profile", "deepseek-v4.1-flash-1017"]
    if threshold is not None:
        argv += ["--max-error-rate", str(threshold)]
    monkeypatch.setattr(rs.sys, "argv", argv)
    assert rs.main() == 3
    output = capsys.readouterr().out
    assert "status=FAILED" in output and "SUITE-DONE" not in output
    cell = json.loads((tmp_path / "out/summary.json").read_text())["rows"][0]
    assert cell["status"] == "FAILED"
    assert cell["accuracy_all"] == 0 and cell["http_429"] == 1
    assert cell["cost_per_task_usd"] is None
    assert cell["cost_status"] == "NO-COMPLETED-TASKS"
    assert cell["priced"] is False
    assert "cost_per_task=NO-COMPLETED-TASKS" in output
    assert "MEASURED" not in output


@pytest.mark.parametrize("threshold, expected", [(None, 3), (0.5, 0)])
def test_cli_error_threshold_gates_a_mixed_cell(
    endpoint, tmp_path, monkeypatch, capsys, threshold, expected
):
    argv = _http_suite_cli(
        tmp_path,
        endpoint,
        [{"prompt": "a", "reference": "7"}, {"prompt": "b", "reference": "7"}],
    )
    endpoint.push(_text_script("7"), {"status": 429})
    argv += ["--concurrency", "1"]
    if threshold is not None:
        argv += ["--max-error-rate", str(threshold)]
    monkeypatch.setattr(rs.sys, "argv", argv)
    assert rs.main() == expected
    output = capsys.readouterr().out
    suite_line = next(line for line in output.splitlines() if line.startswith("SUITE:"))
    assert ("DIAGNOSTIC-NOT-AA" in suite_line) is True
    assert "MEASURED" not in suite_line
    assert suite_line.startswith(
        "SUITE: workload=math status=" + ("FAILED" if expected else "PASSED")
    )
    assert suite_line.endswith("concurrency=1")


@pytest.mark.parametrize("missing", [True, False])
@pytest.mark.parametrize("not_landed", [True, False])
def test_cli_absent_or_empty_requested_workload_is_not_a_success(
    endpoint, tmp_path, monkeypatch, missing, not_landed
):
    argv = _http_suite_cli(tmp_path, endpoint, [], workload={"not_landed": not_landed})
    if missing:
        (tmp_path / "tasks.jsonl").unlink()
    monkeypatch.setattr(rs.sys, "argv", argv + ["--concurrency", "1"])
    assert rs.main() == (0 if not_landed else 3)
    assert endpoint.requests == []
    cell = json.loads((tmp_path / "out/summary.json").read_text())["rows"][0]
    assert cell["not_run"] is True and cell["not_landed"] == not_landed


def test_cli_repository_relative_dataset_survives_benchsuite_root(
    endpoint, tmp_path, monkeypatch
):
    argv = _http_suite_cli(
        tmp_path,
        endpoint,
        [],
        workload={"dataset": "tools/benchsuite/data/math.jsonl", "tasks": 1},
    )
    argv[argv.index("--root") + 1] = str(RUNNER.parent)
    first = json.loads((RUNNER.parent / "data/math.jsonl").read_text().splitlines()[0])
    endpoint.push(_text_script("ANSWER: " + str(first["reference"])))
    monkeypatch.setattr(rs.sys, "argv", argv + ["--concurrency", "1"])
    assert rs.main() == 0
    assert len(endpoint.requests) == 1
    assert read_jsonl(tmp_path / "out/tasks.jsonl")[0]["passed"] is True


def test_failed_no_usage_request_costs_zero_without_hiding_success_cost(
    endpoint, tmp_path, monkeypatch, capsys
):
    argv = _http_suite_cli(
        tmp_path,
        endpoint,
        [{"prompt": "a", "reference": "7"}, {"prompt": "b", "reference": "7"}],
    )
    endpoint.push(
        _text_script("7", usage={"prompt_tokens": 10, "completion_tokens": 5}),
        {"status": 429},
    )
    monkeypatch.setattr(
        rs.sys,
        "argv",
        argv
        + [
            "--concurrency",
            "1",
            "--max-error-rate",
            "0.5",
            "--price-profile",
            "deepseek-v4.1-flash-1017",
        ],
    )
    assert rs.main() == 0
    cell = json.loads((tmp_path / "out/summary.json").read_text())["rows"][0]
    assert cell["cost_status"] == "PRICED"
    assert cell["cost_per_task_usd"] == pytest.approx(0.0000045)
    assert cell["failed_requests_priced_at"] == 0
    assert "failed_requests_priced_at=0" in capsys.readouterr().out


def test_timeout_duration_never_erases_already_observed_wall_time():
    partial = rs.Completion("", None, None, 0.9, None, None, [])
    error = rs.EndpointError("late timeout", completion=partial, timed_out=True)
    fields = rs._failure_fields(error, 0.3)
    assert fields["wall_s"] == fields["request_wall_s"] == 0.9
    assert fields["wall_s"] - fields["observed_wall_s"] >= 0


@pytest.mark.parametrize("partial_line", [False, True])
def test_continuously_streaming_endpoint_obeys_the_whole_request_deadline(
    endpoint, partial_line
):
    script = (
        {"fragments": [b'data: {"' + b"x" * 10] * 40, "chunk_delay": 0.02}
        if partial_line
        else _text_script("7" * 40, pieces=40, chunk_delay=0.02)
    )
    endpoint.push(script)
    row = rs.run_workload(
        {"name": "math", "scorer": "numeric-match"},
        [{"prompt": "q", "reference": "7"}],
        endpoint.url,
        "m",
        Path("."),
        128,
        0.15,
        1,
    )[0]
    assert row["endpoint_failure"] is True and row["timed_out"] is True
    assert row["client_timed_out"] is True
    assert 0.12 <= row["wall_s"] < 0.6
    assert row["censored_wall_s"] >= 0.15
    assert row["wall_s"] >= row["observed_wall_s"]


def test_completed_latency_is_not_diluted_by_429_or_requirement_failures():
    rows = [_row("math", True, 2), _row("math", False, 4)]
    rows += [
        _row("math", False, 0.001, status="INVALID", invalid_reason="endpoint"),
        _row("math", False, 0, status="INVALID", invalid_reason="check"),
    ]
    rows[2]["http_status"] = 429
    cell = rs.aggregate(rows)["rows"][0]
    assert cell["time_per_task_s"] == cell["time_per_task_mean_s"] == 3
    assert cell["completed"] == 2 and cell["failed"] == 2
    assert cell["failed_attempt_time_mean_s"] == 0.001


@pytest.mark.parametrize("tool_task", [False, True])
def test_fast_http_408_keeps_observed_duration_without_client_timeout_padding(
    endpoint, tool_task
):
    endpoint.push({"status": 408})
    workload = _tool_workload() if tool_task else {"name": "math"}
    task = _tool_task({}, {}) if tool_task else {"prompt": "q", "reference": "7"}
    workload.setdefault("scorer", "numeric-match")
    row = rs.run_workload(workload, [task], endpoint.url, "m", Path("."), 128, 600, 1)[
        0
    ]
    assert row["http_status"] == 408
    assert row["endpoint_failure"] is row["timed_out"] is True
    assert row["client_timed_out"] is False
    assert 0 < row["request_wall_s"] <= row["wall_s"] < 2
    assert rs.aggregate([row])["rows"][0]["censored"] == 1


@pytest.mark.parametrize("status", [400, 413])
def test_client_4xx_preserves_attempted_cost_denominator_and_labels_aa_uncertainty(
    endpoint, tmp_path, monkeypatch, capsys, status
):
    argv = _http_suite_cli(
        tmp_path,
        endpoint,
        [{"prompt": "a", "reference": "7"}, {"prompt": "b", "reference": "7"}],
    )
    endpoint.push(
        _text_script("7", usage={"prompt_tokens": 10, "completion_tokens": 5}),
        {
            "status": status,
            "body": {"usage": {"prompt_tokens": 20, "completion_tokens": 0}},
        },
    )
    monkeypatch.setattr(
        rs.sys,
        "argv",
        argv + ["--concurrency", "1", "--price-profile", "deepseek-v4.1-flash-1017"],
    )
    assert rs.main() == 0
    cell = json.loads((tmp_path / "out/summary.json").read_text())["rows"][0]
    assert cell["accuracy_all"] == 0.5
    assert cell["endpoint_failures"] == cell["error_rate"] == 0
    assert cell["speed_excluded"] == 1
    assert cell["cost_per_task_usd"] == pytest.approx(0.0000075)
    assert cell["known_cost_per_task_usd"] == pytest.approx(0.0000075)
    assert cell["cost_denominator"] == "attempted (AA unspecified)"
    assert "cost_denominator=attempted (AA unspecified)" in capsys.readouterr().out


def test_all_failed_cost_is_unavailable_but_reported_usage_subtotal_survives():
    row = _row("math", False, 0.1, status="INVALID", invalid_reason="endpoint")
    cell = rs.aggregate([row], price_in=0.3, price_out=1.2)["rows"][0]
    assert cell["cost_status"] == "NO-COMPLETED-TASKS"
    assert cell["cost_per_task_usd"] is None
    assert cell["priced"] is False
    assert cell["known_cost_per_task_usd"] > 0
    assert "cost_per_task=NO-COMPLETED-TASKS" in rs.verdict_lines({"rows": [cell]})[0]


# ---------------------------------------------------------------- run budget
class _EventBudget:
    def __init__(self):
        self.cutoff = time.monotonic() + 60
        self.hard_stop = self.cutoff + 60
        self.reached = threading.Event()

    def expired(self):
        return self.reached.is_set()


@pytest.mark.parametrize("only_markers", [False, True])
def test_deadline_rows_never_enter_metric_populations(only_markers):
    rows = [
        _row("math", False, 3, status="NOT-DISPATCHED", repeat=1),
        _row("math", False, 5, status="TRUNCATED", tin=999, tout=999),
    ]
    if not only_markers:
        rows += [_row("math", True, 2, tin=10, tout=5)]
    cell = rs.aggregate(rows, price_in=0.3, price_out=1.2)["rows"][0]
    assert cell["scheduled"] == len(rows)
    assert cell["not_dispatched"] == cell["deadline_truncated"] == 1
    assert cell["attempts"] == (0 if only_markers else 1)
    assert cell["accuracy_all"] == (None if only_markers else 1)
    assert cell["cost_per_task_usd"] == (None if only_markers else 0.000009)
    assert cell["usage_missing"] == cell["endpoint_failures"] == 0
    assert "concurrency=1" in rs.verdict_lines({"rows": [cell]})[0]


def test_cli_global_deadline_accounts_for_later_cells_and_all_task_identities(
    endpoint, tmp_path, monkeypatch
):
    argv = _http_suite_cli(
        tmp_path,
        endpoint,
        [{"prompt": str(i), "reference": "7"} for i in range(3)],
        suite_settings={"repeats": 2},
    )
    suite_path = tmp_path / "suite.json"
    suite = json.loads(suite_path.read_text())
    suite["workloads"].append({**suite["workloads"][0], "name": "science"})
    suite_path.write_text(json.dumps(suite))
    budget = _EventBudget()
    monkeypatch.setattr(rs, "RunBudget", lambda *_: budget)

    def reach_cutoff(request):
        budget.reached.set()
        return _text_script("7")

    endpoint.push(reach_cutoff)
    monkeypatch.setattr(
        rs.sys,
        "argv",
        argv
        + [
            "--concurrency",
            "1,10",
            "--deadline-min",
            "0.006",
            "--deadline-grace-s",
            "1",
        ],
    )
    assert rs.main() == 4
    assert len(endpoint.requests) == 1
    rows = read_jsonl(tmp_path / "out/tasks.jsonl")
    tasks = [r for r in rows if "task" in r]
    assert len(tasks) == 24
    identities = {
        (r["workload"], r["concurrency"], r["repeat"], r["task"]) for r in tasks
    }
    assert len(identities) == 24
    assert sum(r["status"] == "VALID" for r in tasks) == 1
    assert sum(r["status"] == "NOT-DISPATCHED" for r in tasks) == 23
    summary = json.loads((tmp_path / "out/summary.json").read_text())
    assert summary["status"] == "TRUNCATED-BY-DEADLINE"
    assert all(r["status"] == "TRUNCATED-BY-DEADLINE" for r in summary["rows"])
    assert summary["rows"][0]["accuracy_all"] == 1
    assert summary["rows"][1]["accuracy_all"] is None


@pytest.mark.parametrize(
    "mode", ["headers", "header-trickle", "silent", "partial", "stream"]
)
def test_cli_deadline_reaps_http_before_long_request_timeout(
    endpoint, tmp_path, monkeypatch, mode
):
    import subprocess

    started_http = threading.Event()
    budget = _EventBudget()
    monkeypatch.setattr(rs, "RunBudget", lambda *_: budget)
    real_popen = subprocess.Popen

    def handshaken_popen(command, **kwargs):
        process = real_popen(command, **kwargs)
        if command[-1] != "--_http-worker":
            return process
        communicate = process.communicate

        def expire_after_dispatch(input=None, timeout=None):
            if input is not None:
                process.stdin.write(input)
                process.stdin.close()
                process.stdin = None
                assert started_http.wait(10), "HTTP child never dispatched"
                budget.reached.set()
                raise subprocess.TimeoutExpired(command, timeout)
            return communicate(timeout=timeout)

        process.communicate = expire_after_dispatch
        return process

    monkeypatch.setattr(rs.subprocess, "Popen", handshaken_popen)
    argv = _http_suite_cli(tmp_path, endpoint, [{"prompt": "q", "reference": "7"}])
    script = {
        "headers": {**_text_script("7"), "header_delay": 3},
        "header-trickle": {"trickle_headers": True},
        "silent": {**_text_script("7"), "ttft_delay": 3},
        "partial": {"fragments": [b"data: incomplete"] * 100, "chunk_delay": 0.02},
        "stream": _text_script("7" * 100, pieces=100, chunk_delay=0.02),
    }[mode]

    def respond(request):
        started_http.set()
        return script

    endpoint.push(respond)
    monkeypatch.setattr(
        rs.sys,
        "argv",
        argv
        + [
            "--concurrency",
            "1",
            "--timeout",
            "30",
            "--deadline-min",
            "0.02",
            "--deadline-grace-s",
            "0.15",
        ],
    )
    started = time.monotonic()
    assert rs.main() == 4
    assert time.monotonic() - started < 10
    rows = read_jsonl(tmp_path / "out/tasks.jsonl")
    task = next(r for r in rows if "task" in r)
    assert task["status"] == "TRUNCATED"
    assert task.get("passed") is None
    assert not task.get("endpoint_failure") and not task.get("timed_out")
    cell = json.loads((tmp_path / "out/summary.json").read_text())["rows"][0]
    assert cell["attempts"] == 0 and cell["deadline_truncated"] == 1
    assert cell["accuracy_all"] is None and cell["cost_per_task_usd"] is None


def test_any_requirement_invalid_row_fails_a_mixed_cell(
    endpoint, tmp_path, monkeypatch
):
    argv = _http_suite_cli(
        tmp_path,
        endpoint,
        [
            {"prompt": "q", "reference": "7"},
            {
                "prompt": "q",
                "reference": "7",
                "requires": ["missing-benchsuite-pkg==1"],
            },
        ],
    )
    endpoint.push(_text_script("7"))
    monkeypatch.setattr(
        rs.sys, "argv", argv + ["--concurrency", "1", "--max-error-rate", "1"]
    )
    assert rs.main() == 3
    cell = json.loads((tmp_path / "out/summary.json").read_text())["rows"][0]
    assert cell["requirement_invalid"] == 1 and cell["completed"] == 1
    assert len(endpoint.requests) == 1


def test_selected_grader_python_checks_and_grades_in_its_own_environment(
    endpoint, tmp_path, monkeypatch
):
    import subprocess
    import sys

    grader = tmp_path / "grader"
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-m",
            "venv",
            "--without-pip",
            "--system-site-packages",
            str(grader),
        ],
        check=True,
    )
    executable = grader / "bin/python"
    site = (
        grader
        / f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
    )
    import site as controller_site

    (site / "runner-dependencies.pth").write_text(
        "\n".join(controller_site.getsitepackages()) + "\n"
    )
    metadata = site / "benchsuite_grader_only-1.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: benchsuite-grader-only\nVersion: 1.0\n")
    task = {
        "prompt": "return seven",
        "reference": "test_solution.py",
        "requires": ["benchsuite-grader-only==1.0"],
        "files": {
            "test_solution.py": (
                "def test_answer():\n"
                "    import importlib.metadata\n"
                "    from solution import answer\n"
                "    version = importlib.metadata.version('benchsuite-grader-only')\n"
                "    assert version == '1.0'\n"
                "    assert answer() == 7\n"
            )
        },
    }
    argv = _http_suite_cli(
        tmp_path,
        endpoint,
        [task],
        workload={"name": "code-edit", "scorer": "test-pass"},
    )
    endpoint.push(_text_script("def answer():\n    return 7\n"))
    monkeypatch.setattr(
        rs.sys,
        "argv",
        argv + ["--concurrency", "1", "--grader-python", str(executable)],
    )
    assert rs.main() == 0
    assert read_jsonl(tmp_path / "out/tasks.jsonl")[0]["passed"] is True
    summary = json.loads((tmp_path / "out/summary.json").read_text())
    assert summary["grader_python"] == str(executable)
    assert (
        rs.requirement_problem("benchsuite-grader-only==1.0", str(executable)) is None
    )
    assert (
        rs.requirement_problem("benchsuite-grader-only==1.0", sys.executable)
        is not None
    )


def test_tool_deadline_skips_new_turn_without_scoring_partial_state(endpoint):
    budget = _EventBudget()

    def respond(request):
        budget.reached.set()
        return _stream_tool_script("set", "set_item", '{"key":"a","qty":5}')

    endpoint.push(respond)
    rows = rs.run_workload(
        _tool_workload(),
        [_tool_task({"items": {"a": 5}}, {"items": {"a": 1}})],
        endpoint.url,
        "m",
        Path("."),
        128,
        30,
        1,
        budget=budget,
    )
    assert len(endpoint.requests) == 1
    assert rows[0]["status"] == "TRUNCATED" and rows[0]["passed"] is None
    assert rows[0]["known_tokens_in"] == 10
    assert rs.aggregate(rows)["rows"][0]["attempts"] == 0


def test_grading_already_started_is_not_cancelled_at_network_grace(
    endpoint, monkeypatch
):
    budget = _EventBudget()
    popen = rs.subprocess.Popen

    def expire_when_grading_starts(command, **kwargs):
        process = popen(command, **kwargs)
        if rs.PYTEST_BOOTSTRAP in command:
            budget.reached.set()
            budget.cutoff = budget.hard_stop = time.monotonic() - 1
        return process

    monkeypatch.setattr(rs.subprocess, "Popen", expire_when_grading_starts)
    task = {
        "prompt": "return seven",
        "reference": "test_solution.py",
        "files": {
            "test_solution.py": (
                "def test_answer():\n"
                "    from solution import answer\n    assert answer() == 7\n"
            )
        },
    }
    endpoint.push(_text_script("def answer():\n    return 7\n"))
    rows = rs.run_workload(
        {"name": "code-edit", "scorer": "test-pass"},
        [task],
        endpoint.url,
        "m",
        Path("."),
        128,
        30,
        1,
        budget=budget,
    )
    assert budget.expired() and time.monotonic() > budget.hard_stop
    assert rows[0]["status"] == "VALID" and rows[0]["passed"] is True


def test_http_child_blocked_before_headers_is_killed_and_reaped(monkeypatch):
    import subprocess
    import sys

    real_popen = subprocess.Popen
    children = []

    def blocked_child(command, **kwargs):
        assert command[-1] == "--_http-worker"
        child = real_popen(
            [sys.executable, "-I", "-c", "import time; time.sleep(30)"], **kwargs
        )
        children.append(child)
        return child

    monkeypatch.setattr(rs.subprocess, "Popen", blocked_child)
    cutoff = time.monotonic() + 0.1
    with pytest.raises(rs.DeadlineTruncated):
        rs.chat_completion(
            "http://127.0.0.1:1",
            "m",
            [],
            10,
            30,
            budget=rs.RunBudget(cutoff, cutoff + 0.05),
        )
    assert children[0].poll() is not None


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--deadline-min", "0"),
        ("--deadline-min", "nan"),
        ("--deadline-grace-s", "-1"),
        ("--deadline-grace-s", "inf"),
        ("--grader-python", "/nonexistent/benchsuite-python"),
    ],
)
def test_invalid_budget_or_grader_fails_before_http(
    endpoint, tmp_path, monkeypatch, flag, value
):
    argv = _http_suite_cli(tmp_path, endpoint, [{"prompt": "q", "reference": "7"}])
    monkeypatch.setattr(rs.sys, "argv", argv + [flag, value])
    with pytest.raises(SystemExit) as error:
        rs.main()
    assert error.value.code == 2 and not endpoint.requests


@pytest.mark.parametrize("mode", ["408", "429", "timeout"])
def test_budget_transport_preserves_ordinary_endpoint_failure_classification(
    endpoint, mode
):
    script = (
        {**_text_script("7"), "header_delay": 0.3}
        if mode == "timeout"
        else {"status": int(mode)}
    )
    endpoint.push(script)
    cutoff = time.monotonic() + 1
    rows = rs.run_workload(
        {"name": "math", "scorer": "numeric-match"},
        [{"prompt": "q", "reference": "7"}],
        endpoint.url,
        "m",
        Path("."),
        128,
        0.08,
        1,
        budget=rs.RunBudget(cutoff, cutoff + 1),
    )
    assert rows[0]["status"] == "INVALID" and rows[0]["endpoint_failure"] is True
    assert rows[0]["http_status"] == (None if mode == "timeout" else int(mode))
    assert rows[0]["client_timed_out"] == (mode == "timeout")


def test_deadline_cli_process_flushes_summary_and_exits_four(endpoint, tmp_path):
    import os
    import subprocess
    import sys

    argv = _http_suite_cli(tmp_path, endpoint, [{"prompt": "q", "reference": "7"}] * 2)
    endpoint.push({**_text_script("7"), "header_delay": 2})
    env = os.environ.copy()
    env.pop("SUPERINFER_NOTIFY_WEBHOOK", None)
    process = subprocess.run(
        [
            sys.executable,
            "-I",
            *argv,
            "--concurrency",
            "1,10",
            "--deadline-min",
            "0.006",
            "--deadline-grace-s",
            "0.1",
        ],
        capture_output=True,
        text=True,
        timeout=5,
        env=env,
    )
    assert process.returncode == 4, process.stderr
    assert "SUITE-DONE" not in process.stdout
    assert "SUITE-TRUNCATED-BY-DEADLINE" in process.stdout
    rows = read_jsonl(tmp_path / "out/tasks.jsonl")
    assert len([r for r in rows if "task" in r]) == 4
    assert rows[-1]["status"] == "TRUNCATED-BY-DEADLINE"
    summary = json.loads((tmp_path / "out/summary.json").read_text())
    assert summary["transport_mode"] == "isolated-http"
    assert summary["status"] == "TRUNCATED-BY-DEADLINE"


# ---------------------------------------------------------------- clean spans
@pytest.mark.parametrize("tool", [False, True])
@pytest.mark.parametrize("isolated", [False, True])
def test_task_spans_exclude_deliberately_slow_parent_setup(
    endpoint, monkeypatch, tool, isolated
):
    complete = rs.chat_completion

    def slow_parent(*args, **kwargs):
        time.sleep(0.3)
        return complete(*args, **kwargs)

    monkeypatch.setattr(rs, "chat_completion", slow_parent)
    script = _text_script("7")
    if tool:
        endpoint.push(
            _stream_tool_script("set", "set_item", '{"key":"a","qty":5}'), script
        )
        workload = _tool_workload()
        task = _tool_task({"items": {"a": 5}}, {"items": {"a": 1}})
    else:
        endpoint.push(script)
        workload = {"name": "math", "scorer": "numeric-match"}
        task = {"prompt": "q", "reference": "7"}
    cutoff = time.monotonic() + 60
    row = rs.run_workload(
        workload,
        [task],
        endpoint.url,
        "m",
        Path("."),
        128,
        5,
        1,
        budget=rs.RunBudget(cutoff, cutoff + 1) if isolated else None,
    )[0]
    assert row["passed"] is True
    assert row["wall_s"] == row["request_wall_s"] == sum(row["request_spans_s"])
    assert len(row["request_spans_s"]) == (2 if tool else 1)
    assert row["parent_wall_s"] - row["wall_s"] >= 0.3 * len(row["request_spans_s"])


def test_clean_span_excludes_client_setup_and_after_read_processing(
    endpoint, monkeypatch
):
    build = rs.urllib.request.build_opener
    loads = rs.json.loads

    def slow_build(*args, **kwargs):
        time.sleep(0.06)
        return build(*args, **kwargs)

    def slow_loads(*args, **kwargs):
        result = loads(*args, **kwargs)
        if isinstance(result, dict) and result.get("usage"):
            time.sleep(0.06)
        return result

    monkeypatch.setattr(rs.urllib.request, "build_opener", slow_build)
    monkeypatch.setattr(rs.json, "loads", slow_loads)
    endpoint.push({**_text_script("7"), "header_delay": 0.03})
    started = time.monotonic()
    completion = rs.chat_completion(
        endpoint.url, "m", [{"role": "user", "content": "q"}], 128, 5
    )
    elapsed = time.monotonic() - started
    assert completion.wall_s > 0
    assert elapsed - completion.wall_s >= 0.11


def test_task_jsonl_exposes_scorecard_schema_and_manifest(
    endpoint, tmp_path, monkeypatch
):
    argv = _http_suite_cli(tmp_path, endpoint, [{"prompt": "q", "reference": "7"}])
    endpoint.push(
        _text_script(
            "7",
            usage={
                "prompt_tokens": 20,
                "prompt_tokens_details": {"cached_tokens": 4},
                "completion_tokens": 10,
                "completion_tokens_details": {"reasoning_tokens": 7},
            },
        )
    )
    monkeypatch.setattr(rs.sys, "argv", argv + ["--concurrency", "1"])
    assert rs.main() == 0
    row = read_jsonl(tmp_path / "out/tasks.jsonl")[0]
    assert (row["workload"], row["c"], row["task"], row["repeat"], row["correct"]) == (
        "math",
        1,
        0,
        0,
        True,
    )
    assert (
        row["prompt_tokens"],
        row["cached_tokens"],
        row["completion_tokens"],
        row["reasoning_tokens"],
    ) == (20, 4, 10, 7)
    assert row["tool_time_s"] == 0 and len(row["request_spans_s"]) == 1
    manifest = json.loads((tmp_path / "out/manifest.json").read_text())
    assert manifest["run_id"] and manifest["model"] == "m"
    assert len(manifest["suite_hash"]) == len(manifest["plan_hash"]) == 64
    assert manifest["sampling_profile"] and manifest["task_rows"] == "tasks.jsonl"


def test_slow_local_tool_is_reported_but_excluded_from_task_spans(
    endpoint, monkeypatch
):
    execute = rs.InventoryEnv.execute

    def slow_execute(self, name, arguments):
        time.sleep(0.08)
        return execute(self, name, arguments)

    monkeypatch.setattr(rs.InventoryEnv, "execute", slow_execute)
    endpoint.push(
        _stream_tool_script("set", "set_item", '{"key":"a","qty":5}'),
        _text_script("done"),
    )
    row = _run_tool(endpoint, _tool_task({"items": {"a": 5}}, {"items": {"a": 1}}))
    assert row["passed"] and row["tool_time_s"] >= 0.08
    assert row["parent_wall_s"] >= row["wall_s"] + row["tool_time_s"]


# ---------------------------------------------------------------- rescore inputs
@pytest.mark.parametrize("isolated", [False, True])
def test_full_answer_and_reasoning_archive_survives_incorrect_scoring(
    endpoint, tmp_path, monkeypatch, isolated
):
    import gzip

    task = {"id": "stable-a", "prompt": "q", "reference": "7"}
    argv = _http_suite_cli(tmp_path, endpoint, [task])
    answer, reasoning = "wrong " * 1000, "reason " * 1000
    endpoint.push(
        {
            "chunks": [{"reasoning_content": reasoning}, {"content": answer}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 100},
            "finish_reason": "stop",
        }
    )
    extra = ["--deadline-min", "1"] if isolated else []
    monkeypatch.setattr(rs.sys, "argv", argv + ["--concurrency", "1"] + extra)
    assert rs.main() == 0
    with gzip.open(tmp_path / "out/answers.jsonl.gz", "rt") as handle:
        archives = [json.loads(line) for line in handle]
    assert len(archives) == 1
    archived = archives[0]
    assert archived["task_id"] == "stable-a" and archived["capture_complete"] is True
    assert archived["requests"][0]["answer_text"] == answer
    assert archived["requests"][0]["reasoning_text"] == reasoning
    row = read_jsonl(tmp_path / "out/tasks.jsonl")[0]
    assert row["correct"] is False and answer not in json.dumps(row)
    assert "requests" not in row


@pytest.mark.parametrize(
    "finish,output,expected",
    [
        ("length", 3, True),
        ("stop", 10, True),
        ("stop", 9, False),
        ("stop", None, None),
    ],
)
def test_cap_hit_uses_actual_request_cap_or_length(endpoint, finish, output, expected):
    usage = (
        {"prompt_tokens": 10, "completion_tokens": output}
        if output is not None
        else None
    )
    endpoint.push(_text_script("7", usage=usage, finish_reason=finish))
    rows = rs.run_workload(
        {"name": "math", "scorer": "numeric-match"},
        [{"id": "a", "prompt": "q", "reference": "7"}],
        endpoint.url,
        "m",
        Path("."),
        10,
        5,
        1,
    )
    assert rows[0]["cap_hit"] is expected
    assert rows[0]["finish_reason"] == finish
    cell = rs.aggregate(rows)["rows"][0]
    assert cell["cap_hit_rate"] == (None if expected is None else float(expected))
    assert "cap_hit_rate=" in rs.verdict_lines({"rows": [cell]})[0]


def test_multiturn_cap_is_per_request_not_total_output(endpoint):
    usage = {"prompt_tokens": 10, "completion_tokens": 8}
    endpoint.push(
        _stream_tool_script("set", "set_item", '{"key":"a","qty":5}', usage=usage),
        _text_script("done", usage=usage),
    )
    rows = rs.run_workload(
        _tool_workload(),
        [_tool_task({"items": {"a": 5}}, {"items": {"a": 1}})],
        endpoint.url,
        "m",
        Path("."),
        10,
        5,
        1,
    )
    assert rows[0]["tokens_out"] == 16 and rows[0]["cap_hit"] is False
    assert rows[0]["request_cap_hits"] == [False, False]


def test_stable_id_subset_preserves_original_positions_and_explicit_empty_cells(
    endpoint, tmp_path, monkeypatch
):
    tasks = [{"id": i, "prompt": i, "reference": "7"} for i in ("a", "b", "c")]
    argv = _http_suite_cli(tmp_path, endpoint, tasks)
    suite_path = tmp_path / "suite.json"
    suite = json.loads(suite_path.read_text())
    suite["workloads"].append({**suite["workloads"][0], "name": "science"})
    suite_path.write_text(json.dumps(suite))
    subset = tmp_path / "subset.json"
    subset.write_text(
        json.dumps(
            {"schema_version": 1, "workloads": {"math": ["c", "a"], "science": []}}
        )
    )
    endpoint.push(_text_script("7"), _text_script("7"))
    monkeypatch.setattr(
        rs.sys, "argv", argv + ["--concurrency", "1", "--task-subset", str(subset)]
    )
    assert rs.main() == 0
    rows = read_jsonl(tmp_path / "out/tasks.jsonl")
    assert [(r["task"], r["task_id"]) for r in rows] == [(0, "a"), (2, "c")]
    assert [r["messages"][0]["content"] for r in endpoint.requests] == ["a", "c"]
    manifest = json.loads((tmp_path / "out/manifest.json").read_text())
    assert len(manifest["task_subset_hash"]) == 64
    cell = next(
        r
        for r in json.loads((tmp_path / "out/summary.json").read_text())["rows"]
        if r["workload"] == "science"
    )
    assert cell["status"] == "SELECTED-EMPTY"


@pytest.mark.parametrize(
    "workloads",
    [
        {},
        {"math": ["typo"]},
        {"math": ["a", "a"]},
        {"math": ["a"], "typo": []},
        {"math": "a"},
    ],
)
def test_invalid_subset_fails_before_any_endpoint_call(
    endpoint, tmp_path, monkeypatch, workloads
):
    argv = _http_suite_cli(
        tmp_path, endpoint, [{"id": "a", "prompt": "q", "reference": "7"}]
    )
    subset = tmp_path / "subset.json"
    subset.write_text(json.dumps({"schema_version": 1, "workloads": workloads}))
    monkeypatch.setattr(rs.sys, "argv", argv + ["--task-subset", str(subset)])
    with pytest.raises(SystemExit) as error:
        rs.main()
    assert error.value.code == 2 and endpoint.requests == []


@pytest.mark.parametrize("bad_hash", [False, True])
def test_subset_rejects_ambiguous_dataset_ids_or_pinned_hash_mismatch(
    endpoint, tmp_path, monkeypatch, bad_hash
):
    tasks = [{"id": "a", "prompt": "q", "reference": "7"}]
    if not bad_hash:
        tasks *= 2
    argv = _http_suite_cli(tmp_path, endpoint, tasks)
    payload = {"schema_version": 1, "workloads": {"math": ["a"]}}
    if bad_hash:
        payload["dataset_hashes"] = {"math": "0" * 64}
    subset = tmp_path / "subset.json"
    subset.write_text(json.dumps(payload))
    monkeypatch.setattr(rs.sys, "argv", argv + ["--task-subset", str(subset)])
    with pytest.raises(SystemExit) as error:
        rs.main()
    assert error.value.code == 2 and endpoint.requests == []


def test_deadline_archive_marks_unreceived_text_incomplete_and_keeps_prior_turns(
    endpoint, tmp_path, monkeypatch
):
    import gzip

    task = {**_tool_task({"items": {"a": 5}}, {"items": {"a": 1}}), "id": "tool-a"}
    argv = _http_suite_cli(
        tmp_path,
        endpoint,
        [task, {**task, "id": "tool-b"}],
        workload={k: v for k, v in _tool_workload().items() if k != "dataset"},
    )
    budget = _EventBudget()
    monkeypatch.setattr(rs, "RunBudget", lambda *_: budget)

    def respond(request):
        budget.reached.set()
        return _stream_tool_script("set", "set_item", '{"key":"a","qty":5}')

    endpoint.push(respond)
    monkeypatch.setattr(
        rs.sys, "argv", argv + ["--concurrency", "1", "--deadline-min", "1"]
    )
    assert rs.main() == 4
    with gzip.open(tmp_path / "out/answers.jsonl.gz", "rt") as handle:
        archive = [json.loads(line) for line in handle]
    assert [r["status"] for r in archive] == ["TRUNCATED", "NOT-DISPATCHED"]
    assert archive[0]["requests"][0]["tool_calls"][0]["function"]["name"] == "set_item"
    assert all(r["capture_complete"] is False for r in archive)
    assert archive[1]["requests"] == []


# ---------------------------------------------------------------- hosted auth
@pytest.mark.parametrize("isolated", [False, True])
@pytest.mark.parametrize("tool", [False, True])
def test_api_key_env_authenticates_all_requests_without_persisting_the_key(
    endpoint, tmp_path, monkeypatch, capsys, isolated, tool
):
    import gzip

    key = "test-only-credential-not-a-real-key"
    monkeypatch.setenv("BENCHSUITE_TEST_API_KEY", key)
    endpoint.server.required_authorization = "Bearer " + key
    endpoint.server.reject_python_urllib = True
    popen = rs.subprocess.Popen
    child_arguments = []

    def checked_popen(command, **kwargs):
        assert key not in str(command)
        child_arguments.append(command)
        return popen(command, **kwargs)

    monkeypatch.setattr(rs.subprocess, "Popen", checked_popen)
    task = (
        _tool_task({"items": {"a": 5}}, {"items": {"a": 1}})
        if tool
        else {"prompt": "q", "reference": "7"}
    )
    argv = _http_suite_cli(
        tmp_path,
        endpoint,
        [task],
        workload={k: v for k, v in _tool_workload().items() if k != "dataset"}
        if tool
        else None,
    )
    if tool:
        endpoint.push(_stream_tool_script("set", "set_item", '{"key":"a","qty":5}'))
    endpoint.push(_text_script("7"))
    extra = ["--deadline-min", "1"] if isolated else []
    monkeypatch.setattr(
        rs.sys,
        "argv",
        argv
        + ["--concurrency", "1", "--api-key-env", "BENCHSUITE_TEST_API_KEY"]
        + extra,
    )
    assert rs.main() == 0
    expected = 2 if tool else 1
    assert (
        endpoint.server.redacted_headers
        == [
            {
                "Authorization": "Bearer [REDACTED]",
                "User-Agent": "superinfer-benchsuite/1.0",
            }
        ]
        * expected
    )
    output = capsys.readouterr()
    assert key not in output.out + output.err + str(rs.sys.argv)
    for filename in ("tasks.jsonl", "summary.json", "manifest.json"):
        assert key not in (tmp_path / "out" / filename).read_text()
    with gzip.open(tmp_path / "out/answers.jsonl.gz", "rt") as handle:
        assert key not in handle.read()


@pytest.mark.parametrize("value", [None, "", "   "])
def test_missing_or_empty_api_key_env_fails_before_http(
    endpoint, tmp_path, monkeypatch, value
):
    argv = _http_suite_cli(tmp_path, endpoint, [{"prompt": "q", "reference": "7"}])
    if value is None:
        monkeypatch.delenv("BENCHSUITE_TEST_API_KEY", raising=False)
    else:
        monkeypatch.setenv("BENCHSUITE_TEST_API_KEY", value)
    monkeypatch.setattr(
        rs.sys, "argv", argv + ["--api-key-env", "BENCHSUITE_TEST_API_KEY"]
    )
    with pytest.raises(SystemExit) as error:
        rs.main()
    assert error.value.code == 2 and not endpoint.requests


@pytest.mark.parametrize("isolated", [False, True])
def test_echoed_api_key_is_redacted_from_answers_and_endpoint_errors(
    endpoint, tmp_path, monkeypatch, capsys, isolated
):
    import gzip

    key = "test-only-reflected-credential"
    monkeypatch.setenv("BENCHSUITE_TEST_API_KEY", key)
    endpoint.server.required_authorization = "Bearer " + key
    argv = _http_suite_cli(tmp_path, endpoint, [{"prompt": "q", "reference": "7"}] * 2)
    endpoint.push(_text_script(key), {"chunks": [{"raw": {"error": {"message": key}}}]})
    monkeypatch.setattr(
        rs.sys,
        "argv",
        argv
        + ["--concurrency", "1", "--api-key-env", "BENCHSUITE_TEST_API_KEY"]
        + (["--deadline-min", "1"] if isolated else []),
    )
    assert rs.main() == 3
    output = capsys.readouterr()
    assert key not in output.out + output.err
    assert key not in (tmp_path / "out/tasks.jsonl").read_text()
    with gzip.open(tmp_path / "out/answers.jsonl.gz", "rt") as handle:
        contents = handle.read()
        assert key not in contents and "[REDACTED]" in contents


def test_smaller_hash_pinned_subset_is_accepted(endpoint, tmp_path, monkeypatch):
    import hashlib

    argv = _http_suite_cli(
        tmp_path,
        endpoint,
        [
            {"id": "a", "prompt": "a", "reference": "7"},
            {"id": "b", "prompt": "b", "reference": "7"},
        ],
    )
    subset = tmp_path / "tiny-subset.json"
    subset.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "workloads": {"math": ["b"]},
                "dataset_hashes": {
                    "math": hashlib.sha256(
                        (tmp_path / "tasks.jsonl").read_bytes()
                    ).hexdigest()
                },
            }
        )
    )
    endpoint.push(_text_script("7"))
    monkeypatch.setattr(
        rs.sys, "argv", argv + ["--concurrency", "1", "--task-subset", str(subset)]
    )
    assert rs.main() == 0 and len(endpoint.requests) == 1
    assert read_jsonl(tmp_path / "out/tasks.jsonl")[0]["task_id"] == "b"


# ---------------------------------------------------------------- pilot repairs
@pytest.mark.parametrize(
    "answer,reference,expected",
    [
        ("ANSWER: 1e-5", "1e-05", True),
        ("ANSWER: -.50", "-5e-1", True),
        ("1.000", "1", True),
        ("9007199254740993", "9007199254740992", False),
        ("value 1e-5", "1e-05", False),
        ("v1e-5", "1e-05", False),
        ("nan", "1e-05", False),
        ("inf", "Infinity", False),
    ],
)
def test_exact_match_equates_complete_numeric_literals_not_prose_or_rounding(
    answer, reference, expected
):
    assert rs.score_exact_match(answer, reference) is expected


def test_equivalent_numeric_literal_and_ethanol_reference_pass_real_runner(endpoint):
    endpoint.push(_text_script("ANSWER: 1e-5"), _text_script("ANSWER: 13.48"))
    exact = rs.run_workload(
        {"name": "repo-qa-100k", "scorer": "exact-match"},
        [{"prompt": "q", "reference": "1e-05"}],
        endpoint.url,
        "m",
        Path("."),
        128,
        5,
        1,
    )
    science = next(
        t
        for t in rs.load_workload(
            {"dataset": "tools/benchsuite/data/science.jsonl"}, _repo_root()
        )
        if t["id"] == "science-atkins-009"
    )
    numeric = rs.run_workload(
        {"name": "science", "scorer": "numeric-match"},
        [science],
        endpoint.url,
        "m",
        Path("."),
        128,
        5,
        1,
    )
    assert exact[0]["passed"] is numeric[0]["passed"] is True


@pytest.mark.parametrize("isolated", [False, True])
@pytest.mark.parametrize("tool", [False, True])
def test_http_400_body_is_bounded_redacted_and_retained_in_row_and_archive(
    endpoint, tmp_path, monkeypatch, isolated, tool
):
    import gzip

    key = 'test-only-body-"secret'
    monkeypatch.setenv("BENCHSUITE_TEST_API_KEY", key)
    task = _tool_task({}, {}) if tool else {"prompt": "q", "reference": "7"}
    argv = _http_suite_cli(
        tmp_path,
        endpoint,
        [task],
        workload={k: v for k, v in _tool_workload().items() if k != "dataset"}
        if tool
        else None,
    )
    message = (
        "DeepSeek V4.1 encode failed: Message text contains the image special token "
        + key
        + "x" * 2000
    )
    endpoint.push(
        {
            "status": 400,
            "body": {
                "error": {"message": message},
                "usage": {"prompt_tokens": 2, "completion_tokens": 0},
            },
        }
    )
    monkeypatch.setattr(
        rs.sys,
        "argv",
        argv
        + ["--concurrency", "1", "--api-key-env", "BENCHSUITE_TEST_API_KEY"]
        + (["--deadline-min", "1"] if isolated else []),
    )
    assert rs.main() == 3
    row = read_jsonl(tmp_path / "out/tasks.jsonl")[0]
    assert row["http_status"] == 400 and row["endpoint_failure"] is False
    assert row["known_tokens_in"] == 2
    assert "image special token" in row["detail"] and key not in row["detail"]
    assert "[REDACTED]" in row["detail"] and len(row["detail"].encode()) <= 1024
    assert row["http_error_body_truncated"] is True
    with gzip.open(tmp_path / "out/answers.jsonl.gz", "rt") as handle:
        archived = json.loads(next(handle))
    assert archived["http_error_body"] == row["detail"]
    assert archived["http_error_body_truncated"] is True


@pytest.mark.parametrize("isolated", [False, True])
@pytest.mark.parametrize(
    "body", ["plain error", "<html>provider error</html>", "x" * 70000]
)
def test_http_non_json_error_body_is_useful_and_bounded(endpoint, isolated, body):
    endpoint.push({"status": 400, "body": body})
    cutoff = time.monotonic() + 60
    rows = rs.run_workload(
        {"name": "math", "scorer": "numeric-match"},
        [{"prompt": "q", "reference": "7"}],
        endpoint.url,
        "m",
        Path("."),
        128,
        5,
        1,
        budget=rs.RunBudget(cutoff, cutoff + 1) if isolated else None,
    )
    row = rows[0]
    assert row["detail"] == body[:1024]
    assert row["http_error_body_truncated"] == (len(body) > 1024)
    assert row["http_status"] == 400 and row["endpoint_failure"] is False


@pytest.mark.parametrize("isolated", [False, True])
def test_json_escaped_key_crossing_diagnostic_cut_is_redacted_before_clipping(
    endpoint, monkeypatch, isolated
):
    key = 'credential-"-\\-é-tail'
    monkeypatch.setenv("BENCHSUITE_BOUNDARY_KEY", key)
    body = {"error": {"message": "x" * 993 + key + "y" * 200}}
    raw = json.dumps(body).encode()
    escaped = json.dumps(key)[1:-1].encode()
    at = raw.index(escaped)
    assert at < 1024 < at + len(escaped)
    endpoint.push({"status": 400, "body": body})
    cutoff = time.monotonic() + 60
    row = rs.run_workload(
        {"name": "math", "scorer": "numeric-match"},
        [{"prompt": "q", "reference": "7"}],
        endpoint.url,
        "m",
        Path("."),
        128,
        5,
        1,
        api_key_env="BENCHSUITE_BOUNDARY_KEY",
        budget=rs.RunBudget(cutoff, cutoff + 1) if isolated else None,
    )[0]
    sanitized = {"error": {"message": "x" * 993 + "[REDACTED]" + "y" * 200}}
    expected = (
        json.dumps(sanitized, ensure_ascii=False)
        .encode()[:1024]
        .decode("utf-8", "ignore")
    )
    assert row["detail"] == expected
    assert "credential-" not in row["detail"]
    assert row["http_error_body_truncated"] is True


@pytest.mark.parametrize("kind", ["truncated-json", "html"])
@pytest.mark.parametrize("isolated", [False, True])
def test_json_escaped_key_is_redacted_even_when_error_body_cannot_be_parsed(
    endpoint, monkeypatch, kind, isolated
):
    key = 'sk-te"st\\key-é'
    monkeypatch.setenv("BENCHSUITE_BOUNDARY_KEY", key)
    forms = [key, json.dumps(key)[1:-1], json.dumps(key, ensure_ascii=False)[1:-1]]
    if kind == "truncated-json":
        body = {"error": {"message": key + "x" * 70000}}
    else:
        body = "<html>" + " | ".join(forms) + "</html>"
    endpoint.push({"status": 400, "body": body})
    cutoff = time.monotonic() + 60
    row = rs.run_workload(
        {"name": "math", "scorer": "numeric-match"},
        [{"prompt": "q", "reference": "7"}],
        endpoint.url,
        "m",
        Path("."),
        128,
        5,
        1,
        api_key_env="BENCHSUITE_BOUNDARY_KEY",
        budget=rs.RunBudget(cutoff, cutoff + 1) if isolated else None,
    )[0]
    assert all(form not in row["detail"] for form in forms)
    assert "[REDACTED]" in row["detail"]
