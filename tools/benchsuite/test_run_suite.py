# SPDX-License-Identifier: Apache-2.0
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


# ---------------------------------------------------------------- fake endpoint
class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        size = int(self.headers.get("Content-Length", 0))
        self.server.requests.append(json.loads(self.rfile.read(size)))
        if not self.server.scripts:
            self.send_error(500, "no scripted response")
            return
        script = self.server.scripts.pop(0)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        time.sleep(script.get("ttft_delay", 0.0))
        last = len(script["chunks"]) - 1
        for index, delta in enumerate(script["chunks"]):
            choice = {"delta": delta}
            if script.get("finish_reason") and index == last:
                choice["finish_reason"] = script["finish_reason"]
            payload = {"choices": [choice]}
            self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode())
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
        self.server.scripts = []
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    @property
    def requests(self):
        return self.server.requests

    def push(self, *scripts):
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


def test_state_match_allows_extra_keys_but_requires_each_expected_one():
    assert rs.score_state_match('{"a": 1, "b": 2}', {"a": 1})
    assert not rs.score_state_match('{"a": 2}', {"a": 1})
    assert not rs.score_state_match("not json", {"a": 1})


def test_a_scorer_that_is_not_implemented_fails_loudly():
    with pytest.raises(KeyError):
        rs.SCORERS["does-not-exist"]()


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


def test_code_edit_guard_bounds_each_test(tmp_path):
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
    return row


def test_aggregate_reports_accuracy_time_cost_and_counts_invalid_as_not_passed():
    rows = [
        _row("math", True, 1.0),
        _row("math", False, 3.0),
        _row("math", True, 2.0, status="INVALID"),
    ]
    summary = rs.aggregate(rows, price_in=3.0, price_out=15.0, repeats=1)
    row = summary["rows"][0]
    assert row["valid"] == 2
    assert (
        row["accuracy"] == 0.5
    )  # the INVALID task neither passes nor enters the denominator
    assert row["time_per_task_s"] == 2.0  # median of the two valid walls
    expected = ((100 * 3 + 50 * 15) / 1e6) * 2 / 2
    assert row["cost_per_task_usd"] == round(expected, 6)


def test_without_a_price_cost_is_none_rather_than_a_plausible_rate():
    summary = rs.aggregate(
        [_row("math", True, 1.0)], price_in=0.0, price_out=0.0, repeats=1
    )
    assert summary["rows"][0]["cost_per_task_usd"] is None
    assert "UNPRICED" in "\n".join(rs.verdict_lines(summary))


def test_a_workload_with_no_valid_task_prints_not_run_not_zero_accuracy():
    summary = rs.aggregate([_row("tool-use", False, 0.0, status="INVALID")], 0, 0, 1)
    line = rs.verdict_lines(summary)[0]
    assert "NOT-RUN" in line and "accuracy" not in line


def test_verdict_line_carries_provenance_and_the_valid_counts():
    summary = rs.aggregate(
        [_row("math", True, 1.5), _row("math", False, 2.5)], 1.0, 1.0, 3
    )
    line = rs.verdict_lines(summary)[0]
    assert "accuracy=0.5000" in line and "valid=2/2" in line and "MEASURED(" in line


def test_report_includes_the_spread_across_repeats():
    rows = [
        _row("math", True, 1.0, repeat=0, task=0),
        _row("math", False, 1.0, repeat=0, task=1),
        _row("math", True, 2.0, repeat=1, task=0),
        _row("math", True, 2.0, repeat=1, task=1),
    ]
    summary = rs.aggregate(rows, 0, 0, repeats=2)
    row = summary["rows"][0]
    assert row["accuracy"] == 0.75
    assert row["accuracy_spread"] == 0.5
    assert row["time_per_task_spread_s"] == 1.0
    assert row["repeats"] == 2
    line = rs.verdict_lines(summary)[0]
    assert "acc_spread=0.5000" in line and "time_spread=1.000s" in line


def test_derived_time_uses_the_whole_request_speed_not_decode_speed():
    rows = [
        _row("math", True, 2.0, tout=100, ttft=0.5),  # AA: 100 / 2.0 = 50 tok/s
        _row("math", True, 8.0, tout=200, ttft=0.5),  # AA: 200 / 8.0 = 25 tok/s
    ]
    summary = rs.aggregate(rows, 0, 0, repeats=1)
    row = summary["rows"][0]
    aa_speed = statistics.median([100 / 2.0, 200 / 8.0])
    decode_speed = statistics.median([100 / 1.5, 200 / 7.5])
    assert row["derived_time_per_task_s"] == round(150 / aa_speed, 3)
    assert row["decode_tok_s"] == round(decode_speed, 3)
    assert row["derived_time_per_task_s"] != round(150 / decode_speed, 3)
    line = rs.verdict_lines(summary)[0]
    assert "MEASURED(wall-clock)" in line and "DERIVED(AA-v3)" in line
    assert "decode_tok_s=" in line


def test_missing_usage_is_not_guessed_and_is_excluded_from_cost(endpoint):
    endpoint.push(_text_script("42", usage=None))
    task = {"prompt": "answer 42", "reference": "42"}
    workload = {"name": "math", "dataset": "x", "scorer": "numeric-match"}
    rows = rs.run_workload(workload, [task], endpoint.url, "m", Path("."), 128, 10, 1)
    assert rows[0]["status"] == "VALID" and rows[0]["passed"]
    assert rows[0]["tokens_in"] is None and rows[0]["tokens_out"] is None
    summary = rs.aggregate(rows, price_in=3.0, price_out=15.0, repeats=1)
    row = summary["rows"][0]
    assert row["usage_missing"] == 1
    assert row["derived_time_per_task_s"] is None
    assert row["cost_per_task_usd"] is None
    line = rs.verdict_lines(summary)[0]
    assert "usage_missing=1" in line and "NO-USAGE" in line


def test_cost_and_derived_time_skip_rows_without_usage():
    rows = [
        _row("math", True, 2.0, tin=100, tout=50),
        _row("math", True, 2.0, tin=None, tout=None),
    ]
    summary = rs.aggregate(rows, price_in=3.0, price_out=15.0, repeats=1)
    row = summary["rows"][0]
    assert row["usage_missing"] == 1
    expected = (100 * 3 + 50 * 15) / 1e6
    assert row["cost_per_task_usd"] == round(expected, 6)  # divided by one, not two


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


def test_check_failures_do_not_count_as_endpoint_errors():
    rows = [
        _row("code-edit", False, 1.0, status="INVALID", invalid_reason="check"),
        _row("code-edit", True, 1.0),
    ]
    summary = rs.aggregate(rows, 0, 0, repeats=1)
    assert summary["rows"][0]["endpoint_error_rate"] == 0.0


# ---------------------------------------------------------------- requirements
def test_a_missing_requirement_makes_the_task_invalid_without_calling(endpoint):
    task = {
        "prompt": "unused",
        "files": {"test_solution.py": "def test_x():\n    assert True\n"},
        "reference": "test_solution.py",
        "requires": ["definitely-not-installed-benchsuite==1.0"],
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


# ---------------------------------------------------------------- end to end
def test_main_uses_the_raised_default_max_tokens_and_the_suite_repeats(
    endpoint, tmp_path, monkeypatch, capsys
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
    for _ in range(2):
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
    assert rs.main() == 0
    assert [request["max_tokens"] for request in endpoint.requests] == [32768, 32768]
    assert "SUITE-REQUIRES: workload=math ok=1/1" in capsys.readouterr().out
    rows = json.loads((tmp_path / "out" / "tasks.json").read_text())
    assert [row["repeat"] for row in rows] == [0, 1]
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert summary["rows"][0]["repeats"] == 2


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
    assert rs.main() == 0
    out = capsys.readouterr().out
    assert "SUITE-REQUIRES: workload=code-edit ok=0/1" in out
    assert "not installed" in out
    rows = json.loads((tmp_path / "out" / "tasks.json").read_text())
    assert rows[0]["status"] == "INVALID"
    assert rows[0]["detail"].startswith("requires: ")
    assert endpoint.requests == []


# ---------------------------------------------------------------- suite definition
def test_the_shipped_suite_has_four_workloads_each_with_a_scorer_and_a_check():
    suite = json.loads((RUNNER.parent / "suite.json").read_text())
    names = [w["name"] for w in suite["workloads"]]
    assert names == ["code-edit", "repo-qa", "tool-use", "math"]
    for workload in suite["workloads"]:
        assert workload["scorer"] in set(rs.SCORERS) | {"test-pass"}
        assert "check" in workload["fields"]
        assert workload["kind"] in ("single-turn", "multi-step")
        assert workload["max_tokens"] == 32768


def test_a_missing_dataset_yields_no_tasks_so_the_runner_says_not_run(tmp_path):
    workload = {"name": "math", "dataset": "data/nope.jsonl", "tasks": 5}
    assert rs.load_workload(workload, tmp_path) == []
