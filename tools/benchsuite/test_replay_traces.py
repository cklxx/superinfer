# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Black-box replay-client tests against a local fake SSE endpoint (CPU only)."""

from __future__ import annotations

import gzip
import hashlib
import json
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

REPLAY = Path(__file__).resolve().parents[2] / "tools/benchsuite/replay_traces.py"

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


class State:
    def __init__(self) -> None:
        self.mode = "ok"
        self.delay = 0.0
        self.fail_prefix: tuple[str, int] | None = None
        self.lock = threading.Lock()
        self.requests: list[dict] = []
        self.active: dict[str, bool] = {}
        self.overlaps: list[tuple[str, int]] = []
        self.barrier: threading.Barrier | None = None
        self.seen: set[str] = set()


STATE = State()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def log_message(self, *_args) -> None:
        pass

    def do_POST(self) -> None:
        raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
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
            entry = {
                "session": session,
                "prefix": prefix,
                "payload": payload,
                "started": started,
                "ended": None,
            }
            STATE.requests.append(entry)

        try:
            if STATE.mode == "slow":
                time.sleep(STATE.delay)
            if STATE.mode == "http_429":
                self.send_response(429)
                self.end_headers()
                self.wfile.write(b"slow down")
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
            total = payload["max_tokens"]
            if STATE.mode != "no_tokens":
                for _ in range(total):
                    chunk = {
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": text},
                                "finish_reason": None,
                            }
                        ]
                    }
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()
                    time.sleep(0.003)
            finish = {"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]}
            self.wfile.write(f"data: {json.dumps(finish)}\n\n".encode())
            self.wfile.flush()
            if STATE.mode != "missing_usage":
                completion = total - 1 if STATE.mode == "shape_miss" else total
                prompt = prefix + 1 if STATE.mode == "prompt_mismatch" else prefix
                usage = {"prompt_tokens": prompt, "completion_tokens": completion}
                if STATE.mode == "cached" or (
                    STATE.mode == "cached_partial" and prefix == 2
                ):
                    usage["prompt_tokens_details"] = {"cached_tokens": prefix // 2}
                usage_chunk = {"choices": [], "usage": usage}
                self.wfile.write(f"data: {json.dumps(usage_chunk)}\n\n".encode())
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            with STATE.lock:
                STATE.active[session] = False
                entry["ended"] = time.monotonic()


@pytest.fixture
def fake_server():
    global STATE
    STATE = State()
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", STATE
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def kit(tmp_path):
    archive = tmp_path / "histories.json.gz"
    with gzip.open(archive, "wt", encoding="utf-8") as handle:
        json.dump(HISTORIES, handle)
    archive_sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    sessions = []
    for traj_id, indices in TURNS.items():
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
    traces = tmp_path / "traces.jsonl"
    traces.write_text(
        "".join(json.dumps(session) + "\n" for session in sessions),
        encoding="utf-8",
    )
    return tmp_path, traces, archive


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
        assert payload["temperature"] == 0
        assert payload["ignore_eos"] is True
        assert payload["stream"] is True
        assert payload["stream_options"] == {"include_usage": True}
        assert payload["max_tokens"] == 4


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
    assert result.returncode == 0, result.stderr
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
    assert summary["error_rate"] == pytest.approx(1 / 3)


def test_a_shape_miss_counts_as_zero_speed_and_fails_the_session(kit, fake_server):
    url, state = fake_server
    state.mode = "shape_miss"
    result = run_client(kit, url, False, "--mode", "open-loop", "--concurrency", "1")
    assert result.returncode == 0, result.stderr
    rows = read_jsonl(kit[0] / "out/turns.jsonl")
    assert len(rows) == 4
    assert all(row["shape_ok"] is False for row in rows)
    summary = json.loads((kit[0] / "out/summary.json").read_text())
    assert summary["shape_misses"] == 4
    assert summary["failed_turns"] == 4
    assert summary["failed_sessions"] == 2
    assert summary["valid_sessions"] == 0
    assert summary["output_speed_tok_s_pooled"] == 0.0
    assert summary["metrics_status"] == "MEASURED"
    assert "failed_sessions=2" in result.stdout


def test_missing_usage_is_none_not_a_guess(kit, fake_server):
    url, state = fake_server
    state.mode = "missing_usage"
    result = run_client(kit, url, False, "--mode", "open-loop", "--concurrency", "1")
    assert result.returncode == 0, result.stderr
    rows = read_jsonl(kit[0] / "out/turns.jsonl")
    assert all(row["usage"] is None for row in rows)
    assert all(row["completion_tokens"] is None for row in rows)
    summary = json.loads((kit[0] / "out/summary.json").read_text())
    assert summary["missing_usage"] == 4
    assert summary["failed_turns"] == 4
    assert summary["output_speed_tok_s_pooled"] == 0.0
    assert summary["cost_status"] == "PARTIAL"


def test_missing_ttft_counts_as_a_failed_turn(kit, fake_server):
    url, state = fake_server
    state.mode = "no_tokens"
    result = run_client(kit, url, False, "--mode", "open-loop", "--concurrency", "1")
    assert result.returncode == 0, result.stderr
    rows = read_jsonl(kit[0] / "out/turns.jsonl")
    assert all(row["ttft_s"] is None and row["wall_s"] is None for row in rows)
    summary = json.loads((kit[0] / "out/summary.json").read_text())
    assert summary["missing_ttft"] == 4
    assert summary["failed_turns"] == 4
    assert summary["ttft_turns"] == 0
    assert summary["ttft_ms_p50"] is None


def test_a_prompt_token_mismatch_fails_the_turn(kit, fake_server):
    url, state = fake_server
    state.mode = "prompt_mismatch"
    result = run_client(kit, url, False, "--mode", "open-loop", "--concurrency", "1")
    assert result.returncode == 0, result.stderr
    rows = read_jsonl(kit[0] / "out/turns.jsonl")
    assert all(row["prompt_ok"] is False for row in rows)
    summary = json.loads((kit[0] / "out/summary.json").read_text())
    assert summary["prompt_mismatches"] == 4
    assert summary["failed_turns"] == 4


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
    second = sessions["swe-smith:sess-b"]
    assert second["cost_usd"] == pytest.approx(5.106e-6)
    summary = json.loads((kit[0] / "out/summary.json").read_text())
    assert summary["cache_hit_fraction"] == pytest.approx(0.5)
    assert summary["cache_hit_fraction_p50"] == pytest.approx(0.5)
    assert summary["cache_reporting_sessions"] == 2
    assert summary["cost_status"] == "MEASURED"
    assert summary["cost_per_session_usd_p50"] == pytest.approx(10.671e-6)
    assert summary["cost_usd_total"] == pytest.approx(21.342e-6)
    assert "cache_hit_fraction=0.5000" in result.stdout
    assert "MEASURED(run=" in result.stdout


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
    assert "cost_per_session_usd UNPRICED" in result.stdout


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
    assert first["cost_usd"] is None
    assert first["cost_status"] == "UNKNOWN(missing_cached_tokens)"
    summary = json.loads((kit[0] / "out/summary.json").read_text())
    assert summary["cost_status"] == "PARTIAL"
    assert summary["cache_reporting_sessions"] == 1


def test_dry_run_prints_the_plan_and_sends_nothing(kit, fake_server):
    _url, state = fake_server
    result = run_client(kit, None, False, "--dry-run")
    assert result.returncode == 0, result.stderr
    assert state.requests == []
    assert "PLAN: session=swe-smith:sess-a turns=3" in result.stdout
    assert (
        "AA-V3: replay plan sessions=2 turns=4 input_tokens=14 "
        "new_input_tokens=14 output_tokens=16 concurrency=1 mode=closed-loop "
        "NOT-RUN(dry-run)" in result.stdout
    )


def test_endpoint_errors_are_counted_and_keep_their_denominators(kit, fake_server):
    url, state = fake_server
    state.mode = "error"
    result = run_client(kit, url, False, "--mode", "open-loop", "--concurrency", "1")
    assert result.returncode == 0, result.stderr
    summary = json.loads((kit[0] / "out/summary.json").read_text())
    assert summary["error_rate"] == 1.0
    assert summary["errors"] == 4
    assert summary["failed_turns"] == 4
    assert summary["failed_sessions"] == 2
    assert summary["output_speed_tok_s_pooled"] == 0.0
    # Open loop keeps sending the recorded turns after a failure.
    assert len(state.requests) == 4
    rows = read_jsonl(kit[0] / "out/turns.jsonl")
    assert len(rows) == 4 and all(row["error"] for row in rows)


def test_http_429_is_a_failed_turn_not_an_abort(kit, fake_server):
    url, state = fake_server
    state.mode = "http_429"
    result = run_client(kit, url, False, "--mode", "open-loop", "--concurrency", "1")
    assert result.returncode == 0, result.stderr
    rows = read_jsonl(kit[0] / "out/turns.jsonl")
    assert len(rows) == 4
    assert all(row["http_status"] == 429 for row in rows)
    assert all(row["error_kind"] == "http_429" for row in rows)
    summary = json.loads((kit[0] / "out/summary.json").read_text())
    assert summary["failed_turns"] == 4
    assert summary["failed_sessions"] == 2
    assert summary["output_speed_tok_s_pooled"] == 0.0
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
    assert result.returncode == 0, result.stderr
    rows = read_jsonl(kit[0] / "out/turns.jsonl")
    assert len(rows) == 3
    assert all("TimeoutError" in row["error"] for row in rows)
    assert all(row["request_s"] >= 0.9 for row in rows)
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
    assert result.returncode == 0, result.stderr
    rows = read_jsonl(kit[0] / "out/turns.jsonl")
    assert len(rows) == 4
    assert all("ReplayError" in row["error"] for row in rows)
    assert (kit[0] / "out/sessions.jsonl").exists()
    assert "REPLAY-ERROR:" in result.stdout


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
