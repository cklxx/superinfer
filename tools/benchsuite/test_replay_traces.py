# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Black-box replay-client tests against a local fake SSE endpoint (CPU only)."""

from __future__ import annotations

import gzip
import hashlib
import http.client
import importlib.util
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

REPLAY = Path(__file__).resolve().parents[2] / "tools/benchsuite/replay_traces.py"


def _load_replay():
    spec = importlib.util.spec_from_file_location(
        "replay_traces_under_test", str(REPLAY)
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


replay = _load_replay()

HISTORIES = {
    "sess-a": [
        {"role": "system", "content": "sys-a"},
        {"role": "user", "content": "qa1"},
        {"role": "assistant", "content": "aa1"},
        {"role": "user", "content": "qa2"},
        {"role": "assistant", "content": "aa2"},
        {"role": "user", "content": "qa3"},
        {"role": "assistant", "content": "aa3"},
    ],
    "sess-b": [
        {"role": "system", "content": "sys-b"},
        {"role": "user", "content": "qb1"},
        {"role": "assistant", "content": "ab1"},
    ],
}
TURNS = {"sess-a": [2, 4, 6], "sess-b": [2]}

TOOL_HISTORIES = {
    "sess-t": [
        {"role": "system", "content": "sys-t"},
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
        {"role": "tool", "content": "tool-result", "tool_call_id": "call_recorded"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "a2"},
    ]
}
TOOL_TURNS = {"sess-t": [2, 5]}


class State:
    def __init__(self) -> None:
        self.mode = "ok"
        self.delay = 0.0
        self.chunks = 25
        self.fail_prefix: tuple[str, int] | None = None
        self.lock = threading.Lock()
        self.requests: list[dict] = []
        self.active: dict[str, bool] = {}
        self.active_requests = 0
        self.max_active_requests = 0
        self.overlaps: list[tuple[str, int]] = []
        self.barrier: threading.Barrier | None = None
        self.seen: set[str] = set()
        self.expected_auth: str | None = None
        self.chunk_cap: int | None = None
        self.usage_details = False
        self.reasoning_tokens_override: int | None = None


STATE = State()


class QuietServer(ThreadingHTTPServer):
    def handle_error(self, request, client_address) -> None:
        pass


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *_args) -> None:
        pass

    def do_POST(self) -> None:
        user_agent = self.headers.get("User-Agent") or ""
        if user_agent.startswith("Python-urllib"):
            self.send_response(403)
            self.end_headers()
            self.wfile.write(b"error code: 1010")
            return
        if (
            STATE.expected_auth is not None
            and self.headers.get("Authorization") != STATE.expected_auth
        ):
            self.send_response(401)
            self.end_headers()
            self.wfile.write(b"unauthorized")
            return
        try:
            raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        except OSError:
            return
        payload = json.loads(raw)
        session = payload["messages"][0]["content"]
        prefix = len(payload["messages"])
        started = time.monotonic()
        wait = False
        with STATE.lock:
            if STATE.barrier is not None and session not in STATE.seen:
                STATE.seen.add(session)
                wait = True
        if wait:
            STATE.barrier.wait(timeout=5)
        with STATE.lock:
            if STATE.active.get(session):
                STATE.overlaps.append((session, prefix))
            STATE.active[session] = True
            STATE.active_requests += 1
            STATE.max_active_requests = max(
                STATE.max_active_requests, STATE.active_requests
            )
            entry = {
                "session": session,
                "prefix": prefix,
                "payload": payload,
                "authorization": self.headers.get("Authorization"),
                "user_agent": user_agent,
                "started": started,
                "ended": None,
            }
            STATE.requests.append(entry)

        try:
            if STATE.mode == "slow":
                time.sleep(STATE.delay)
            if STATE.mode == "http_408":
                self.send_response(408)
                self.end_headers()
                self.wfile.write(b"request timeout")
                return
            if STATE.mode == "http_429":
                self.send_response(429)
                self.end_headers()
                self.wfile.write(b"slow down")
                return
            if STATE.mode == "http_400":
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b"bad request")
                return
            if STATE.fail_prefix == (session, prefix):
                self.send_response(500)
                self.end_headers()
                self.wfile.write(b"boom")
                return
            if STATE.mode == "error":
                self.send_response(500)
                self.end_headers()
                self.wfile.write(b"boom")
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            if STATE.mode == "reset_mid_stream":
                chunk = {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": "x"},
                            "finish_reason": None,
                        }
                    ]
                }
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.flush()
                self.connection.setsockopt(
                    socket.SOL_SOCKET,
                    socket.SO_LINGER,
                    struct.pack("ii", 1, 0),
                )
                self.connection.close()
                return
            if STATE.mode == "malformed":
                self.wfile.write(b"data: {not json\n\n")
                self.wfile.flush()
                return
            text = "x"
            if STATE.mode == "echo":
                previous = ""
                for message in reversed(payload["messages"]):
                    if message.get("role") == "assistant":
                        previous = message.get("content") or ""
                        break
                text = previous or "S"
            tool_calls = None
            if STATE.mode == "tool_repeat":
                tool_calls = [
                    {
                        "index": 0,
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": ""},
                    }
                ]
            total = payload["max_tokens"]
            if STATE.chunk_cap is not None:
                total = min(total, STATE.chunk_cap)
            chunks = STATE.chunks if STATE.mode == "slow_stream" else total
            if STATE.mode != "no_tokens":
                for _ in range(chunks):
                    delta = {"content": text}
                    if STATE.mode == "reasoning":
                        delta["reasoning_content"] = "r"
                    if tool_calls is not None:
                        delta["tool_calls"] = tool_calls
                    chunk = {
                        "choices": [
                            {
                                "index": 0,
                                "delta": delta,
                                "finish_reason": None,
                            }
                        ]
                    }
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()
                    time.sleep(STATE.delay if STATE.mode == "slow_stream" else 0.003)
            if STATE.mode == "late_usage":
                time.sleep(STATE.delay)
            reason = "length" if STATE.mode == "cap" else "stop"
            finish = {"choices": [{"index": 0, "delta": {}, "finish_reason": reason}]}
            self.wfile.write(f"data: {json.dumps(finish)}\n\n".encode())
            self.wfile.flush()
            if STATE.mode != "missing_usage":
                completion = total - 1 if STATE.mode == "shape_miss" else total
                if STATE.mode == "cap":
                    completion = payload["max_tokens"]
                prompt = prefix + 1 if STATE.mode == "prompt_mismatch" else prefix
                usage = {"prompt_tokens": prompt, "completion_tokens": completion}
                if STATE.mode == "cached" or (
                    STATE.mode == "cached_partial" and prefix == 2
                ):
                    usage["prompt_tokens_details"] = {"cached_tokens": prefix // 2}
                if STATE.usage_details:
                    reasoning = (
                        STATE.reasoning_tokens_override
                        if STATE.reasoning_tokens_override is not None
                        else completion // 2
                    )
                    usage["completion_tokens_details"] = {"reasoning_tokens": reasoning}
                    usage.setdefault("prompt_tokens_details", {})["cached_tokens"] = (
                        prefix // 2
                    )
                usage_chunk = {"choices": [], "usage": usage}
                self.wfile.write(f"data: {json.dumps(usage_chunk)}\n\n".encode())
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except OSError:
            pass
        finally:
            with STATE.lock:
                STATE.active[session] = False
                STATE.active_requests -= 1
                entry["ended"] = time.monotonic()


@pytest.fixture
def fake_server():
    global STATE
    STATE = State()
    server = QuietServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", STATE
    finally:
        server.shutdown()
        server.server_close()


def make_kit(out_dir: Path, histories: dict, turns_by_traj: dict):
    out_dir.mkdir(parents=True, exist_ok=True)
    archive = out_dir / "histories.json.gz"
    with gzip.open(archive, "wt", encoding="utf-8") as handle:
        json.dump(histories, handle)
    archive_sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    sessions = []
    for traj_id, indices in turns_by_traj.items():
        turns = [
            {
                "turn": index,
                "message_index": message_index,
                "input_tokens": message_index,
                "input_sha256": "0" * 64,
                "output_tokens": 4,
                "replay_max_tokens": 4,
                "acceptance_max_tokens": 4,
                "prefix_shared_tokens": 0,
                "prefix_shared_fraction": 0.0,
            }
            for index, message_index in enumerate(indices)
        ]
        sessions.append(
            {
                "session_id": f"swe-smith:{traj_id}",
                "traj_id": traj_id,
                "turns": turns,
                "messages_source": {"path": "fixture", "sha256": archive_sha},
            }
        )
    traces = out_dir / "traces.jsonl"
    traces.write_text(
        "".join(json.dumps(session) + "\n" for session in sessions),
        encoding="utf-8",
    )
    return out_dir, traces, archive


@pytest.fixture
def kit(tmp_path):
    return make_kit(tmp_path, HISTORIES, TURNS)


@pytest.fixture
def tool_kit(tmp_path):
    return make_kit(tmp_path / "tool", TOOL_HISTORIES, TOOL_TURNS)


def _command(kit, url: str | None, *extra) -> list[str]:
    tmp_path, traces, archive = kit
    command = [
        sys.executable,
        "-I",
        str(REPLAY),
        "--traces",
        str(traces),
        "--histories",
        str(archive),
        "--out",
        str(tmp_path / "out"),
    ]
    if url is not None:
        command += ["--url", url, "--model", "test-model"]
    command += list(extra)
    return command


def run_client(kit, url: str | None = None, verify: bool = False, *extra):
    command = _command(kit, url, *extra)
    if not verify:
        command += ["--no-verify"]
    return subprocess.run(command, capture_output=True, text=True, timeout=60)


def start_client(kit, url: str, *extra) -> subprocess.Popen:
    command = _command(kit, url, *extra, "--no-verify")
    return subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def test_open_loop_sends_recorded_prefixes_and_turns_never_overlap(kit, fake_server):
    url, state = fake_server
    state.barrier = threading.Barrier(2)
    result = run_client(kit, url, False, "--mode", "open-loop", "--concurrency", "2")
    assert result.returncode == 0, result.stderr
    groups: dict[str, list[dict]] = {}
    for request in state.requests:
        groups.setdefault(request["session"], []).append(request)
    assert set(groups) == {"sys-a", "sys-b"}
    assert [request["prefix"] for request in groups["sys-a"]] == [2, 4, 6]
    assert [request["prefix"] for request in groups["sys-b"]] == [2]
    for requests in groups.values():
        requests.sort(key=lambda request: request["started"])
        for previous, current in zip(requests, requests[1:]):
            assert current["started"] >= previous["ended"]
    assert state.overlaps == []
    intervals = [(request["started"], request["ended"]) for request in state.requests]
    assert any(
        left[0] < right[1] and right[0] < left[1]
        for left in intervals
        for right in intervals
        if left is not right
    )
    for request in state.requests:
        payload = request["payload"]
        assert payload["temperature"] == pytest.approx(0.6)
        assert payload["ignore_eos"] is True
        assert payload["stream"] is True
        assert payload["stream_options"] == {"include_usage": True}
        assert payload["max_tokens"] == 4


def test_temperature_is_configurable_and_labelled(kit, fake_server):
    url, state = fake_server
    result = run_client(kit, url, False, "--concurrency", "1", "--temperature", "0.2")
    assert result.returncode == 0, result.stderr
    assert any(
        request["payload"]["temperature"] == pytest.approx(0.2)
        for request in state.requests
    )
    assert "temperature=0.2" in result.stdout
    assert not (kit[0] / "out" / "answers.jsonl.gz").exists()


def test_natural_length_omits_ignore_eos_and_reports_session_usage(kit, fake_server):
    url, state = fake_server
    state.mode = "reasoning"
    state.chunk_cap = 5
    state.usage_details = True
    result = run_client(kit, url, False, "--concurrency", "1", "--natural-length")
    assert result.returncode == 0, result.stderr
    for request in state.requests:
        payload = request["payload"]
        assert "ignore_eos" not in payload
        assert payload["max_tokens"] == 65536
    summary = json.loads((kit[0] / "out" / "summary.json").read_text())
    assert summary["natural_length"] is True
    assert summary["ignore_eos"] is False
    assert "output_len=natural(cap=65536)" in result.stdout
    sessions = {
        session["session_id"]: session
        for session in read_jsonl(kit[0] / "out" / "sessions.jsonl")
    }
    first = sessions["swe-smith:sess-a"]
    assert first["output_tokens"] > 0
    assert first["reasoning_tokens"] is not None
    assert first["reasoning_tokens"] > 0
    assert first["cached_input_tokens"] is not None
    assert first["turns"][0]["reasoning_tokens"] is not None
    assert first["cap_hit_turns"] == 0
    assert first["degenerate"] is False
    assert all(turn["cap_hit"] is False for turn in first["turns"])
    answers_path = kit[0] / "out" / "answers.jsonl.gz"
    with gzip.open(answers_path, "rt", encoding="utf-8") as handle:
        answers = [json.loads(line) for line in handle if line.strip()]
    assert len(answers) == sum(len(s["turns"]) for s in sessions.values())
    assert {answer["session_id"] for answer in answers} == set(sessions)
    assert all(isinstance(answer["answer_text"], str) for answer in answers)
    assert any(answer["reasoning_text"] for answer in answers)
    assert all(answer["cap_hit"] is False for answer in answers)


def test_cap_hits_and_degenerate_sessions_are_reported(kit, fake_server):
    url, state = fake_server
    state.mode = "cap"
    state.chunk_cap = 5
    state.usage_details = True
    state.reasoning_tokens_override = 1
    result = run_client(kit, url, False, "--concurrency", "1", "--natural-length")
    assert result.returncode == 0, result.stderr
    sessions = {
        session["session_id"]: session
        for session in read_jsonl(kit[0] / "out" / "sessions.jsonl")
    }
    for session in sessions.values():
        assert session["cap_hit_turns"] == session["turns_attempted"]
        assert session["degenerate"] is True
        assert all(turn["cap_hit"] for turn in session["turns"])
        assert all(turn["finish_reason"] == "length" for turn in session["turns"])
    summary = json.loads((kit[0] / "out" / "summary.json").read_text())
    assert summary["cap_hit_turns"] == 4
    assert summary["cap_hit_sessions"] == 2
    assert summary["degenerate_sessions"] == 2
    assert sorted(summary["degenerate_session_ids"]) == sorted(sessions)
    assert "cap_hit_turns=4" in result.stdout
    assert "degenerate_sessions=2" in result.stdout
    with gzip.open(kit[0] / "out" / "answers.jsonl.gz", "rt", encoding="utf-8") as fh:
        answers = [json.loads(line) for line in fh if line.strip()]
    assert answers and all(answer["cap_hit"] for answer in answers)
    assert all(answer["finish_reason"] == "length" for answer in answers)


def test_api_key_env_is_sent_and_never_printed(kit, fake_server):
    url, state = fake_server
    state.expected_auth = "Bearer secret-token"
    state.chunk_cap = 5
    env = dict(os.environ)
    env["REPLAY_TEST_KEY"] = "secret-token"
    command = _command(
        kit,
        url,
        "--concurrency",
        "1",
        "--api-key-env",
        "REPLAY_TEST_KEY",
        "--natural-length",
    )
    command += ["--no-verify"]
    result = subprocess.run(
        command, capture_output=True, text=True, env=env, timeout=60
    )
    assert result.returncode == 0, result.stderr
    assert state.requests
    assert all(
        request["authorization"] == "Bearer secret-token" for request in state.requests
    )
    output = result.stdout + result.stderr
    assert "secret-token" not in output
    for name in ("summary.json", "sessions.jsonl", "turns.jsonl"):
        assert "secret-token" not in (kit[0] / "out" / name).read_text()
    with gzip.open(kit[0] / "out" / "answers.jsonl.gz", "rt", encoding="utf-8") as fh:
        assert "secret-token" not in fh.read()


def test_explicit_user_agent_is_sent_on_fixed_and_natural_paths(kit, fake_server):
    url, state = fake_server
    state.chunk_cap = 5
    for extra in ((), ("--natural-length",)):
        result = run_client(kit, url, False, "--concurrency", "1", *extra)
        assert result.returncode == 0, result.stderr
        assert state.requests
        assert all(
            request["user_agent"] == replay.USER_AGENT for request in state.requests
        )
        assert not replay.USER_AGENT.startswith("Python-urllib")
        state.requests.clear()


def test_missing_api_key_env_fails_closed(kit):
    env = dict(os.environ)
    env.pop("REPLAY_TEST_KEY", None)
    command = _command(
        kit,
        "http://127.0.0.1:1",
        "--concurrency",
        "1",
        "--api-key-env",
        "REPLAY_TEST_KEY",
    )
    command += ["--no-verify"]
    result = subprocess.run(
        command, capture_output=True, text=True, env=env, timeout=60
    )
    assert result.returncode != 0
    assert "REPLAY_TEST_KEY" in result.stderr


def test_closed_loop_sends_the_servers_actual_assistant_replies(kit, fake_server):
    url, state = fake_server
    state.mode = "echo"
    result = run_client(kit, url, False, "--concurrency", "1")
    assert result.returncode == 0, result.stderr
    groups: dict[str, list[dict]] = {}
    for request in state.requests:
        groups.setdefault(request["session"], []).append(request)
    assert [request["prefix"] for request in groups["sys-a"]] == [2, 4, 6]
    second, third = groups["sys-a"][1], groups["sys-a"][2]
    second_messages = second["payload"]["messages"]
    assert second_messages[2] == {"role": "assistant", "content": "S" * 4}
    assert second_messages[3] == {"role": "user", "content": "qa2"}
    third_messages = third["payload"]["messages"]
    assert third_messages[4] == {"role": "assistant", "content": "S" * 16}
    assert third_messages[5] == {"role": "user", "content": "qa3"}
    contents = [
        message.get("content")
        for request in state.requests
        for message in request["payload"]["messages"]
    ]
    assert "aa1" not in contents and "aa2" not in contents


def test_closed_loop_stops_after_a_failed_turn(kit, fake_server):
    url, state = fake_server
    state.fail_prefix = ("sys-a", 4)
    result = run_client(kit, url, False, "--concurrency", "1")
    assert result.returncode == 3, result.stderr
    groups: dict[str, list[dict]] = {}
    for request in state.requests:
        groups.setdefault(request["session"], []).append(request)
    assert [request["prefix"] for request in groups["sys-a"]] == [2, 4]
    assert [request["prefix"] for request in groups["sys-b"]] == [2]
    sessions = read_jsonl(kit[0] / "out/sessions.jsonl")
    by_id = {session["session_id"]: session for session in sessions}
    failed = by_id["swe-smith:sess-a"]
    assert failed["turns_total"] == 3
    assert failed["turns_attempted"] == 2
    assert failed["failed_turns"] == 1
    assert failed["valid"] is False
    assert failed["stop_reason"] == "failed_turn"
    assert failed["turns"][1]["http_status"] == 500
    assert failed["turns"][1]["error_kind"] == "http_500"
    assert failed["output_speed_tok_s"] == 0.0
    assert by_id["swe-smith:sess-b"]["valid"] is True
    summary = json.loads((kit[0] / "out/summary.json").read_text())
    assert summary["turns_total"] == 4
    assert summary["turns_attempted"] == 3
    assert summary["skipped_turns"] == 1
    assert summary["failed_sessions"] == 1
    assert summary["valid_sessions"] == 1
    assert summary["endpoint_error_rate"] == pytest.approx(0.5)
    assert summary["client_invalid_rate"] == 0.0
    assert summary["endpoint_failed_sessions"] == 1
    assert summary["client_invalid_sessions"] == 0
    assert summary["error_rate"] == pytest.approx(1 / 3)
    assert summary["metrics_status"] == "FAILED"
    assert "status=FAILED" in result.stdout
    assert "MEASURED(run=" not in result.stdout


def test_a_shape_miss_counts_as_zero_speed_and_fails_the_session(kit, fake_server):
    url, state = fake_server
    state.mode = "shape_miss"
    result = run_client(kit, url, False, "--mode", "open-loop", "--concurrency", "1")
    assert result.returncode == 3, result.stderr
    rows = read_jsonl(kit[0] / "out/turns.jsonl")
    assert len(rows) == 4
    assert all(row["shape_ok"] is False for row in rows)
    assert all(row["failure_class"] == "client" for row in rows)
    summary = json.loads((kit[0] / "out/summary.json").read_text())
    assert summary["shape_misses"] == 4
    assert summary["failed_turns"] == 4
    assert summary["failed_sessions"] == 2
    assert summary["valid_sessions"] == 0
    assert summary["output_speed_tok_s_pooled"] == 0.0
    assert summary["endpoint_error_rate"] == 0.0
    assert summary["client_invalid_rate"] == 1.0
    assert summary["client_invalid_sessions"] == 2
    assert summary["metrics_status"] == "FAILED"
    assert "status=FAILED" in result.stdout
    assert "MEASURED(run=" not in result.stdout


def test_missing_usage_is_none_not_a_guess(kit, fake_server):
    url, state = fake_server
    state.mode = "missing_usage"
    result = run_client(kit, url, False, "--mode", "open-loop", "--concurrency", "1")
    assert result.returncode == 3, result.stderr
    rows = read_jsonl(kit[0] / "out/turns.jsonl")
    assert all(row["usage"] is None for row in rows)
    assert all(row["completion_tokens"] is None for row in rows)
    summary = json.loads((kit[0] / "out/summary.json").read_text())
    assert summary["missing_usage"] == 4
    assert summary["failed_turns"] == 4
    assert summary["output_speed_tok_s_pooled"] == 0.0
    assert summary["cost_status"] == "PARTIAL"
    assert summary["cost_per_session_usd_mean"] == 0.0
    assert summary["metrics_status"] == "FAILED"


def test_missing_ttft_counts_as_a_failed_turn(kit, fake_server):
    url, state = fake_server
    state.mode = "no_tokens"
    result = run_client(kit, url, False, "--mode", "open-loop", "--concurrency", "1")
    assert result.returncode == 3, result.stderr
    rows = read_jsonl(kit[0] / "out/turns.jsonl")
    assert all(row["ttft_s"] is None and row["wall_s"] is None for row in rows)
    summary = json.loads((kit[0] / "out/summary.json").read_text())
    assert summary["missing_ttft"] == 4
    assert summary["failed_turns"] == 4
    assert summary["ttft_turns"] == 0
    assert summary["ttft_ms_p50"] is None
    assert summary["metrics_status"] == "FAILED"


def test_a_prompt_token_mismatch_fails_the_turn(kit, fake_server):
    url, state = fake_server
    state.mode = "prompt_mismatch"
    result = run_client(kit, url, False, "--mode", "open-loop", "--concurrency", "1")
    assert result.returncode == 3, result.stderr
    rows = read_jsonl(kit[0] / "out/turns.jsonl")
    assert all(row["prompt_ok"] is False for row in rows)
    summary = json.loads((kit[0] / "out/summary.json").read_text())
    assert summary["prompt_mismatches"] == 4
    assert summary["failed_turns"] == 4
    assert summary["client_invalid_sessions"] == 2
    assert summary["metrics_status"] == "FAILED"


def test_cached_tokens_and_cost_use_actual_usage(kit, fake_server):
    url, state = fake_server
    state.mode = "cached"
    result = run_client(
        kit,
        url,
        False,
        "--mode",
        "open-loop",
        "--concurrency",
        "1",
        "--price-input-per-mtok",
        "0.30",
        "--price-cached-input-per-mtok",
        "0.006",
        "--price-output-per-mtok",
        "1.20",
    )
    assert result.returncode == 0, result.stderr
    sessions = {
        session["session_id"]: session
        for session in read_jsonl(kit[0] / "out/sessions.jsonl")
    }
    first = sessions["swe-smith:sess-a"]
    assert first["prompt_tokens"] == 12
    assert first["cached_input_tokens"] == 6
    assert first["uncached_input_tokens"] == 6
    assert first["output_tokens"] == 12
    assert first["cache_hit_fraction"] == pytest.approx(0.5)
    assert first["cost_usd"] == pytest.approx(16.236e-6)
    valid_turns = [turn for turn in first["turns"] if turn["error"] is None]
    assert first["ok"] is True
    assert first["endpoint_failure"] is False
    assert first["answered_requests"] == len(valid_turns)
    assert first["answered_output_tokens"] == first["scored_output_tokens"]
    answering_time = sum(turn["request_s"] for turn in valid_turns)
    assert first["answering_time_s"] == pytest.approx(answering_time)
    assert first["answering_speed_tok_s"] == pytest.approx(
        first["answered_output_tokens"] / answering_time
    )
    second = sessions["swe-smith:sess-b"]
    assert second["cost_usd"] == pytest.approx(5.106e-6)
    summary = json.loads((kit[0] / "out/summary.json").read_text())
    assert summary["cache_hit_fraction"] == pytest.approx(0.5)
    assert summary["cache_hit_fraction_p50"] == pytest.approx(0.5)
    assert summary["cache_reporting_sessions"] == 2
    assert summary["cost_status"] == "MEASURED"
    assert summary["cost_sessions_priced"] == 2
    assert summary["cost_per_session_usd_mean"] == pytest.approx(10.671e-6)
    assert summary["cost_per_session_usd_p50"] == pytest.approx(10.671e-6)
    assert summary["cost_usd_total"] == pytest.approx(21.342e-6)
    assert summary["metrics_status"] == "MEASURED"
    assert "AA-SHAPED: replay deviations=" in result.stdout
    assert "cache_hit_fraction=0.5000" in result.stdout
    assert "MEASURED(run=" in result.stdout
    assert "AA-V3:" not in result.stdout


def test_unpriced_profile_prints_unpriced(kit, fake_server):
    url, state = fake_server
    state.mode = "cached"
    result = run_client(
        kit, url, False, "--mode", "open-loop", "--price-profile", "unpriced"
    )
    assert result.returncode == 0, result.stderr
    summary = json.loads((kit[0] / "out/summary.json").read_text())
    assert summary["cost_status"] == "UNPRICED"
    assert summary["cost_usd_total"] is None
    assert summary["cost_per_session_usd_mean"] is None
    assert summary["metrics_status"] == "MEASURED"
    assert "cost_per_session_usd" in result.stdout
    assert "status=UNPRICED" in result.stdout


def test_missing_cached_tokens_make_the_session_cost_unknown(kit, fake_server):
    url, state = fake_server
    state.mode = "cached_partial"
    result = run_client(kit, url, False, "--mode", "open-loop", "--concurrency", "1")
    assert result.returncode == 0, result.stderr
    sessions = {
        session["session_id"]: session
        for session in read_jsonl(kit[0] / "out/sessions.jsonl")
    }
    first = sessions["swe-smith:sess-a"]
    assert first["cache_hit_fraction"] is None
    assert first["cost_usd"] == pytest.approx(17.706e-6)
    assert first["cost_status"] == "UPPER_BOUND"
    assert "missing_cached_tokens_priced_at_input" in first["cost_assumptions"]
    summary = json.loads((kit[0] / "out/summary.json").read_text())
    assert summary["cost_status"] == "PARTIAL"
    assert summary["cost_sessions_priced"] == 2
    assert summary["cost_upper_bound_sessions"] == 1
    assert summary["cost_per_session_usd_mean"] == pytest.approx(11.406e-6)
    assert summary["cache_reporting_sessions"] == 1
    assert summary["metrics_status"] == "PARTIAL"
    assert "MEASURED(run=" not in result.stdout


def test_dry_run_prints_the_plan_and_sends_nothing(kit, fake_server):
    _url, state = fake_server
    result = run_client(kit, None, False, "--dry-run")
    assert result.returncode == 0, result.stderr
    assert state.requests == []
    assert "AA-SHAPED: replay deviations=" in result.stdout
    assert "PLAN: session=swe-smith:sess-a turns=3" in result.stdout
    assert (
        "AA-SHAPED: replay plan sessions=2 turns=4 input_tokens=14 "
        "new_input_tokens=14 output_tokens=16 concurrency=1 mode=closed-loop "
        "NOT-RUN(dry-run)" in result.stdout
    )
    assert "AA-V3:" not in result.stdout


def test_endpoint_errors_are_counted_and_keep_their_denominators(kit, fake_server):
    url, state = fake_server
    state.mode = "error"
    result = run_client(kit, url, False, "--mode", "open-loop", "--concurrency", "1")
    assert result.returncode == 3, result.stderr
    summary = json.loads((kit[0] / "out/summary.json").read_text())
    assert summary["error_rate"] == 1.0
    assert summary["errors"] == 4
    assert summary["failed_turns"] == 4
    assert summary["failed_sessions"] == 2
    assert summary["endpoint_error_rate"] == 1.0
    assert summary["client_invalid_rate"] == 0.0
    assert summary["output_speed_tok_s_pooled"] == 0.0
    assert summary["metrics_status"] == "FAILED"
    assert "status=FAILED" in result.stdout
    assert "MEASURED(run=" not in result.stdout
    # Open loop keeps sending the recorded turns after a failure.
    assert len(state.requests) == 4
    rows = read_jsonl(kit[0] / "out/turns.jsonl")
    assert len(rows) == 4 and all(row["error"] for row in rows)


def test_http_429_is_a_failed_turn_not_an_abort(kit, fake_server):
    url, state = fake_server
    state.mode = "http_429"
    result = run_client(kit, url, False, "--mode", "open-loop", "--concurrency", "1")
    assert result.returncode == 3, result.stderr
    rows = read_jsonl(kit[0] / "out/turns.jsonl")
    assert len(rows) == 4
    assert all(row["http_status"] == 429 for row in rows)
    assert all(row["error_kind"] == "http_429" for row in rows)
    assert all(row["failure_class"] == "endpoint" for row in rows)
    summary = json.loads((kit[0] / "out/summary.json").read_text())
    assert summary["failed_turns"] == 4
    assert summary["failed_sessions"] == 2
    assert summary["endpoint_error_rate"] == 1.0
    assert summary["client_invalid_rate"] == 0.0
    assert summary["output_speed_tok_s_pooled"] == 0.0
    assert summary["metrics_status"] == "FAILED"
    sessions = read_jsonl(kit[0] / "out/sessions.jsonl")
    assert all(session["output_speed_tok_s"] == 0.0 for session in sessions)


def test_a_request_timeout_is_a_real_deadline(kit, fake_server):
    url, state = fake_server
    state.mode = "slow"
    state.delay = 5.0
    started = time.monotonic()
    result = run_client(
        kit,
        url,
        False,
        "--mode",
        "open-loop",
        "--sessions",
        "1",
        "--timeout",
        "1",
        "--concurrency",
        "1",
    )
    elapsed = time.monotonic() - started
    assert result.returncode == 3, result.stderr
    rows = read_jsonl(kit[0] / "out/turns.jsonl")
    assert len(rows) == 3
    assert all("TimeoutError" in row["error"] for row in rows)
    assert all(row["request_s"] >= 0.9 for row in rows)
    assert all(row["failure_class"] == "endpoint" for row in rows)
    summary = json.loads((kit[0] / "out/summary.json").read_text())
    assert summary["endpoint_error_rate"] == 1.0
    assert summary["metrics_status"] == "FAILED"
    assert elapsed < 10.0


def test_deadline_writes_outputs_and_exits_nonzero(kit, fake_server):
    url, state = fake_server
    state.mode = "slow"
    state.delay = 5.0
    result = run_client(
        kit,
        url,
        False,
        "--mode",
        "open-loop",
        "--sessions",
        "1",
        "--timeout",
        "30",
        "--deadline-min",
        "0.02",
        "--concurrency",
        "1",
    )
    assert result.returncode != 0, result.stdout + result.stderr
    out = kit[0] / "out"
    assert (out / "turns.jsonl").exists()
    assert (out / "sessions.jsonl").exists()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["metrics_status"] == "ABORTED"
    assert summary["stop_reason"] == "deadline"
    assert "ABORTED" in result.stdout


def test_sigint_writes_outputs_and_exits_nonzero(kit, fake_server):
    url, state = fake_server
    state.mode = "slow"
    state.delay = 5.0
    process = start_client(
        kit,
        url,
        "--mode",
        "open-loop",
        "--sessions",
        "1",
        "--timeout",
        "30",
        "--concurrency",
        "1",
    )
    try:
        time.sleep(1.0)
        process.send_signal(signal.SIGINT)
        stdout, stderr = process.communicate(timeout=20)
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()
    assert process.returncode != 0, stderr
    out = kit[0] / "out"
    assert (out / "turns.jsonl").exists()
    assert (out / "sessions.jsonl").exists()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["metrics_status"] == "ABORTED"
    assert summary["stop_reason"] == "sigint"
    assert "ABORTED" in stdout


def test_a_malformed_chunk_is_recorded_and_the_outputs_are_still_written(
    kit, fake_server
):
    url, state = fake_server
    state.mode = "malformed"
    result = run_client(kit, url, False, "--mode", "open-loop", "--concurrency", "1")
    assert result.returncode == 3, result.stderr
    rows = read_jsonl(kit[0] / "out/turns.jsonl")
    assert len(rows) == 4
    assert all("ReplayError" in row["error"] for row in rows)
    assert all(row["failure_class"] == "endpoint" for row in rows)
    assert (kit[0] / "out/sessions.jsonl").exists()
    assert "REPLAY-ERROR:" in result.stdout
    summary = json.loads((kit[0] / "out/summary.json").read_text())
    assert summary["endpoint_error_rate"] == 1.0
    assert summary["client_invalid_rate"] == 0.0
    assert summary["metrics_status"] == "FAILED"


def test_max_error_rate_allows_partial_and_fails_when_exceeded(kit, fake_server):
    url, state = fake_server
    state.mode = "cached"
    state.fail_prefix = ("sys-a", 4)
    allowed = run_client(
        kit,
        url,
        False,
        "--mode",
        "open-loop",
        "--max-error-rate",
        "0.5",
    )
    assert allowed.returncode == 0, allowed.stderr
    summary = json.loads((kit[0] / "out/summary.json").read_text())
    assert summary["endpoint_error_rate"] == 0.5
    assert summary["metrics_status"] == "PARTIAL"
    assert "PARTIAL(run=" in allowed.stdout
    assert "MEASURED(run=" not in allowed.stdout

    exceeded = run_client(
        kit,
        url,
        False,
        "--mode",
        "open-loop",
        "--max-error-rate",
        "0.49",
    )
    assert exceeded.returncode == 3, exceeded.stderr
    summary = json.loads((kit[0] / "out/summary.json").read_text())
    assert summary["endpoint_error_rate"] == 0.5
    assert summary["metrics_status"] == "FAILED"
    assert "status=FAILED" in exceeded.stdout


def test_zero_successful_sessions_fail_even_with_an_error_budget(kit, fake_server):
    url, state = fake_server
    state.mode = "shape_miss"
    result = run_client(
        kit,
        url,
        False,
        "--mode",
        "open-loop",
        "--max-error-rate",
        "1.0",
    )
    assert result.returncode == 3, result.stderr
    summary = json.loads((kit[0] / "out/summary.json").read_text())
    assert summary["valid_sessions"] == 0
    assert summary["endpoint_error_rate"] == 0.0
    assert summary["client_invalid_rate"] == 1.0
    assert summary["metrics_status"] == "FAILED"


def test_timeout_closes_the_streamed_response(kit, fake_server):
    url, state = fake_server
    state.mode = "slow_stream"
    state.delay = 0.2
    state.chunks = 25
    started = time.monotonic()
    result = run_client(
        kit,
        url,
        False,
        "--mode",
        "open-loop",
        "--sessions",
        "1",
        "--timeout",
        "1",
        "--concurrency",
        "1",
    )
    elapsed = time.monotonic() - started
    assert result.returncode == 3, result.stderr
    rows = read_jsonl(kit[0] / "out/turns.jsonl")
    assert len(rows) == 3
    assert all("TimeoutError" in row["error"] for row in rows)
    wait_until = time.monotonic() + 3.0
    while (
        any(request["ended"] is None for request in state.requests)
        and time.monotonic() < wait_until
    ):
        time.sleep(0.05)
    assert all(request["ended"] is not None for request in state.requests)
    durations = [request["ended"] - request["started"] for request in state.requests]
    assert len(durations) == 3
    # The un-closed stream would run for 5 s per turn.
    assert max(durations) < 3.0
    assert elapsed < 10.0
    assert "request thread still alive" not in result.stdout


def test_speed_uses_the_full_request_duration(kit, fake_server):
    url, state = fake_server
    state.mode = "late_usage"
    state.delay = 0.25
    result = run_client(kit, url, False, "--mode", "open-loop", "--concurrency", "1")
    assert result.returncode == 0, result.stderr
    sessions = {
        session["session_id"]: session
        for session in read_jsonl(kit[0] / "out/sessions.jsonl")
    }
    first = sessions["swe-smith:sess-a"]
    assert first["valid"] is True
    for row in first["turns"]:
        assert row["request_s"] - row["wall_s"] >= 0.2
    assert first["wall_s"] == pytest.approx(
        sum(row["request_s"] for row in first["turns"])
    )
    expected_speed = (
        sum(row["completion_tokens"] for row in first["turns"]) / first["wall_s"]
    )
    assert first["output_speed_tok_s"] == pytest.approx(expected_speed)


def test_reasoning_content_is_kept_in_the_closed_loop_history(kit, fake_server):
    url, state = fake_server
    state.mode = "reasoning"
    result = run_client(kit, url, False, "--concurrency", "1")
    assert result.returncode == 0, result.stderr
    groups: dict[str, list[dict]] = {}
    for request in state.requests:
        groups.setdefault(request["session"], []).append(request)
    second = groups["sys-a"][1]["payload"]["messages"]
    assert second[2]["role"] == "assistant"
    assert second[2]["content"] == "x" * 4
    assert second[2]["reasoning_content"] == "r" * 4


def test_repeated_tool_call_names_are_not_duplicated(kit, fake_server):
    url, state = fake_server
    state.mode = "tool_repeat"
    result = run_client(kit, url, False, "--concurrency", "1")
    assert result.returncode == 0, result.stderr
    groups: dict[str, list[dict]] = {}
    for request in state.requests:
        groups.setdefault(request["session"], []).append(request)
    second = groups["sys-a"][1]["payload"]["messages"]
    tool_calls = second[2]["tool_calls"]
    assert len(tool_calls) == 1
    assert tool_calls[0]["function"]["name"] == "get_weather"


def test_failed_session_cost_keeps_reported_usage(kit, fake_server):
    url, state = fake_server
    state.mode = "cached"
    state.fail_prefix = ("sys-a", 4)
    result = run_client(
        kit,
        url,
        False,
        "--mode",
        "open-loop",
        "--concurrency",
        "1",
        "--price-input-per-mtok",
        "0.30",
        "--price-cached-input-per-mtok",
        "0.006",
        "--price-output-per-mtok",
        "1.20",
    )
    assert result.returncode == 3, result.stderr
    sessions = {
        session["session_id"]: session
        for session in read_jsonl(kit[0] / "out/sessions.jsonl")
    }
    failed = sessions["swe-smith:sess-a"]
    assert failed["cost_usd"] == pytest.approx(10.824e-6)
    assert failed["cost_status"] == "PARTIAL"
    assert "missing_usage_priced_at_0" in failed["cost_assumptions"]
    summary = json.loads((kit[0] / "out/summary.json").read_text())
    assert summary["cost_sessions_priced"] == 2
    assert summary["cost_zero_priced_sessions"] == 0
    assert summary["cost_per_session_usd_mean"] == pytest.approx(7.965e-6)


def test_http_400_is_client_invalid_not_endpoint(kit, fake_server):
    url, state = fake_server
    state.mode = "http_400"
    result = run_client(kit, url, False, "--mode", "open-loop", "--concurrency", "1")
    assert result.returncode == 3, result.stderr
    rows = read_jsonl(kit[0] / "out/turns.jsonl")
    assert all(row["http_status"] == 400 for row in rows)
    assert all(row["failure_class"] == "client" for row in rows)
    summary = json.loads((kit[0] / "out/summary.json").read_text())
    assert summary["endpoint_error_rate"] == 0.0
    assert summary["client_invalid_rate"] == 1.0
    assert summary["client_invalid_sessions"] == 2
    assert summary["metrics_status"] == "FAILED"


def test_tool_role_history_fails_closed(tool_kit, fake_server):
    url, state = fake_server
    state.mode = "echo"
    result = run_client(tool_kit, url, False, "--concurrency", "1")
    assert result.returncode == 3, result.stderr
    assert len(state.requests) == 1
    assert "call_recorded" not in json.dumps(state.requests[0]["payload"])
    sessions = read_jsonl(tool_kit[0] / "out/sessions.jsonl")
    assert len(sessions) == 1
    session = sessions[0]
    assert session["stop_reason"] == "tool_history_mismatch"
    assert session["client_invalid"] is True
    assert session["turns_attempted"] == 1
    assert session["skipped_turns"] == 1
    summary = json.loads((tool_kit[0] / "out/summary.json").read_text())
    assert summary["client_invalid_sessions"] == 1
    assert summary["valid_sessions"] == 0
    assert summary["metrics_status"] == "FAILED"


def test_connection_and_http_errors_are_endpoint_failures():
    assert replay._error_kind(ConnectionResetError("reset")) == "network"
    assert replay._error_kind(OSError("boom")) == "network"
    assert replay._error_kind(http.client.IncompleteRead(b"x", 1)) == "network"
    assert replay._error_kind(http.client.BadStatusLine("bad")) == "network"
    assert replay._error_kind(urllib.error.URLError("down")) == "network"
    assert (
        replay._error_kind(urllib.error.HTTPError("u", 408, "timeout", {}, None))
        == "http_408"
    )
    for kind in ("network", "http_408", "timeout"):
        assert replay._endpoint_failure({"aborted": False, "error_kind": kind})
    assert not replay._endpoint_failure({"aborted": False, "error_kind": "http_400"})
    assert not replay._endpoint_failure({"aborted": True, "error_kind": "network"})


def test_connection_reset_mid_stream_is_an_endpoint_failure(kit, fake_server):
    url, state = fake_server
    state.mode = "reset_mid_stream"
    result = run_client(kit, url, False, "--mode", "open-loop", "--concurrency", "1")
    assert result.returncode == 3, result.stderr
    rows = read_jsonl(kit[0] / "out/turns.jsonl")
    assert len(rows) == 4
    assert all(row["error_kind"] == "network" for row in rows)
    assert all(row["failure_class"] == "endpoint" for row in rows)
    summary = json.loads((kit[0] / "out/summary.json").read_text())
    assert summary["endpoint_error_rate"] == 1.0
    assert summary["client_invalid_rate"] == 0.0
    assert summary["metrics_status"] == "FAILED"


def test_http_408_is_an_endpoint_timeout(kit, fake_server):
    url, state = fake_server
    state.mode = "http_408"
    result = run_client(kit, url, False, "--mode", "open-loop", "--concurrency", "1")
    assert result.returncode == 3, result.stderr
    rows = read_jsonl(kit[0] / "out/turns.jsonl")
    assert all(row["http_status"] == 408 for row in rows)
    assert all(row["error_kind"] == "http_408" for row in rows)
    assert all(row["failure_class"] == "endpoint" for row in rows)
    summary = json.loads((kit[0] / "out/summary.json").read_text())
    assert summary["endpoint_error_rate"] == 1.0
    assert summary["client_invalid_rate"] == 0.0
    assert summary["metrics_status"] == "FAILED"


def test_a_corrupt_archive_pin_fails_closed(kit, fake_server):
    _url, _state = fake_server
    tmp_path, traces, _archive = kit
    lines = traces.read_text().splitlines()
    session = json.loads(lines[0])
    session["messages_source"]["sha256"] = "0" * 64
    traces.write_text(json.dumps(session) + "\n" + "\n".join(lines[1:]) + "\n")
    result = run_client(kit, None, False, "--dry-run")
    assert result.returncode != 0
    assert "archive sha256" in result.stderr


def test_verification_requires_a_tokenizer(kit, fake_server):
    url, _state = fake_server
    result = run_client(kit, url, True)
    assert result.returncode != 0
    assert "tokenizer is required" in result.stderr
