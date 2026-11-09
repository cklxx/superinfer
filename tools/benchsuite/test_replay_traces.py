# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Black-box replay-client tests against a local fake SSE endpoint (CPU only)."""

from __future__ import annotations

import gzip
import hashlib
import json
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

        if STATE.mode == "error":
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b"boom")
        else:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            if STATE.mode == "malformed":
                self.wfile.write(b"data: {not json\n\n")
                self.wfile.flush()
                with STATE.lock:
                    STATE.active[session] = False
                    entry["ended"] = time.monotonic()
                return
            total = payload["max_tokens"]
            if STATE.mode != "no_tokens":
                for _ in range(total):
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
                    time.sleep(0.003)
            finish = {"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]}
            self.wfile.write(f"data: {json.dumps(finish)}\n\n".encode())
            self.wfile.flush()
            if STATE.mode != "missing_usage":
                completion = total - 1 if STATE.mode == "shape_miss" else total
                prompt = prefix + 1 if STATE.mode == "prompt_mismatch" else prefix
                usage = {"prompt_tokens": prompt, "completion_tokens": completion}
                if STATE.mode == "cached":
                    usage["prompt_tokens_details"] = {"cached_tokens": prefix // 2}
                usage_chunk = {"choices": [], "usage": usage}
                self.wfile.write(f"data: {json.dumps(usage_chunk)}\n\n".encode())
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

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


def run_client(kit, url: str | None = None, verify: bool = False, *extra):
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
    if not verify:
        command += ["--no-verify"]
    command += list(extra)
    return subprocess.run(command, capture_output=True, text=True, timeout=60)


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def test_turns_run_in_order_and_never_overlap_within_a_session(kit, fake_server):
    url, state = fake_server
    state.barrier = threading.Barrier(2)
    result = run_client(kit, url, False, "--concurrency", "2")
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


def test_a_shape_miss_is_flagged_and_the_metric_is_not_aa(kit, fake_server):
    url, state = fake_server
    state.mode = "shape_miss"
    result = run_client(kit, url, False, "--concurrency", "1")
    assert result.returncode == 0, result.stderr
    rows = read_jsonl(kit[0] / "out/turns.jsonl")
    assert len(rows) == 4
    assert all(row["shape_ok"] is False for row in rows)
    assert "NOT-AA reason=shape_misses=4" in result.stdout


def test_missing_usage_is_none_not_a_guess(kit, fake_server):
    url, state = fake_server
    state.mode = "missing_usage"
    result = run_client(kit, url, False, "--concurrency", "1")
    assert result.returncode == 0, result.stderr
    rows = read_jsonl(kit[0] / "out/turns.jsonl")
    assert all(row["usage"] is None for row in rows)
    assert all(row["completion_tokens"] is None for row in rows)
    assert "NOT-AA reason=missing_usage=4" in result.stdout


def test_missing_ttft_is_not_aa(kit, fake_server):
    url, state = fake_server
    state.mode = "no_tokens"
    result = run_client(kit, url, False, "--concurrency", "1")
    assert result.returncode == 0, result.stderr
    rows = read_jsonl(kit[0] / "out/turns.jsonl")
    assert all(row["ttft_s"] is None and row["wall_s"] is None for row in rows)
    assert "NOT-AA reason=missing_ttft=4" in result.stdout


def test_a_prompt_token_mismatch_is_not_aa(kit, fake_server):
    url, state = fake_server
    state.mode = "prompt_mismatch"
    result = run_client(kit, url, False, "--concurrency", "1")
    assert result.returncode == 0, result.stderr
    rows = read_jsonl(kit[0] / "out/turns.jsonl")
    assert all(row["prompt_ok"] is False for row in rows)
    assert "NOT-AA reason=prompt_mismatches=4" in result.stdout


def test_cached_tokens_produce_the_cache_hit_fraction(kit, fake_server):
    url, state = fake_server
    state.mode = "cached"
    result = run_client(kit, url, False, "--concurrency", "1")
    assert result.returncode == 0, result.stderr
    summary = json.loads((kit[0] / "out/summary.json").read_text())
    assert summary["cache_hit_fraction"] == pytest.approx(0.5)
    assert summary["cache_reporting_turns"] == 4
    assert "cache_hit_fraction=0.5000" in result.stdout
    assert "MEASURED(run=" in result.stdout


def test_dry_run_prints_the_plan_and_sends_nothing(kit, fake_server):
    _url, state = fake_server
    result = run_client(kit, None, False, "--dry-run")
    assert result.returncode == 0, result.stderr
    assert state.requests == []
    assert "PLAN: session=swe-smith:sess-a turns=3" in result.stdout
    assert (
        "AA-V3: replay plan sessions=2 turns=4 input_tokens=14 "
        "new_input_tokens=14 output_tokens=16 concurrency=1 NOT-RUN(dry-run)"
        in result.stdout
    )


def test_endpoint_errors_are_counted_and_suppress_the_metrics(kit, fake_server):
    url, state = fake_server
    state.mode = "error"
    result = run_client(kit, url, False, "--concurrency", "1")
    assert result.returncode == 0, result.stderr
    summary = json.loads((kit[0] / "out/summary.json").read_text())
    assert summary["error_rate"] == 1.0
    assert summary["errors"] == 4
    assert "NOT-AA reason=errors=4" in result.stdout
    # A mid-session error does not abort the session: every recorded turn was sent.
    assert len(state.requests) == 4
    rows = read_jsonl(kit[0] / "out/turns.jsonl")
    assert len(rows) == 4 and all(row["error"] for row in rows)


def test_a_malformed_chunk_is_recorded_and_the_outputs_are_still_written(
    kit, fake_server
):
    url, state = fake_server
    state.mode = "malformed"
    result = run_client(kit, url, False, "--concurrency", "1")
    assert result.returncode == 0, result.stderr
    rows = read_jsonl(kit[0] / "out/turns.jsonl")
    assert len(rows) == 4
    assert all("ReplayError" in row["error"] for row in rows)
    assert (kit[0] / "out/sessions.jsonl").exists()
    assert "NOT-AA reason=errors=4" in result.stdout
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
