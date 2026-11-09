# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the run notifier: start/tick/exit posts, failures, dry run, redaction."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

SCRIPT = Path(__file__).with_name("run_notify.py")
_spec = importlib.util.spec_from_file_location("run_notify", SCRIPT)
rn = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rn)


# ---------------------------------------------------------------- fake webhook
class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        size = int(self.headers.get("Content-Length", 0))
        self.server.posts.append(json.loads(self.rfile.read(size)))
        if self.server.fail:
            self.send_error(500, "boom")
            return
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"ok")

    def log_message(self, *args):
        pass


class FakeWebhook:
    def __init__(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.server.posts = []
        self.server.fail = False
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/hook"

    @property
    def posts(self):
        return self.server.posts

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


@pytest.fixture
def webhook():
    fake = FakeWebhook()
    yield fake
    fake.close()


def _wait_for(predicate, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def _start(
    run_dir: Path,
    url: str | None,
    interval: str = "0.1",
    extra=(),
    env_extra: dict | None = None,
):
    env = {
        key: value
        for key, value in os.environ.items()
        if key
        not in (
            "SUPERINFER_NOTIFY_WEBHOOK",
            "SUPERINFER_PRICE_PER_HOUR",
            "SUPERINFER_BUDGET_MIN",
            "SUPERINFER_RUN_STARTED_AT",
        )
    }
    if url is not None:
        env["SUPERINFER_NOTIFY_WEBHOOK"] = url
    if env_extra:
        env.update(env_extra)
    cmd = [
        sys.executable,
        "-I",
        str(SCRIPT),
        "--run-dir",
        str(run_dir),
        "--run-id",
        "run-42",
        "--instance",
        "i-123",
        "--sku",
        "RTX-4090",
        "--interval",
        interval,
        *extra,
    ]
    return subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )


def _first_line(post: dict) -> str:
    return post["text"].splitlines()[0]


def test_posts_start_tick_and_exit_with_a_short_interval(webhook, tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "sweep.log").write_text(
        "RUN: vllm bench sweep serve --serve-params x\n"
        f"AA-CELL: workload=1k cell=aa-1k-c1 url={webhook.url} "
        "ttft_p50_ms=12.00 MEASURED(a.json)\n"
        "FAIL something broke\n"
        "NOT-AA: workload=vision reason=language only\n"
    )
    process = _start(
        run_dir,
        webhook.url,
        extra=["--price-per-hour", "2.0", "--budget-min", "120"],
    )
    assert _wait_for(lambda: len(webhook.posts) >= 2)
    process.terminate()
    stdout, stderr = process.communicate(timeout=15)
    assert process.returncode == 0
    assert _wait_for(lambda: len(webhook.posts) >= 3)

    posts = webhook.posts
    assert _first_line(posts[0]) == "[superinfer] run=run-42 start"
    assert any(_first_line(post).endswith(" tick") for post in posts)
    assert _first_line(posts[-1]).endswith(" exit")
    assert all(set(post) == {"text"} for post in posts)

    text = posts[0]["text"]
    assert "instance=i-123" in text and "sku=RTX-4090" in text
    assert "daemon start" in text
    assert "$2.00/h" in text
    assert "budget=120m total" in text
    assert "next update by " in text and text.rstrip().splitlines()[4].endswith("Z")
    assert all("next update by" in post["text"] for post in posts)
    assert "next update by n/a (run ended)" in posts[-1]["text"]
    assert "current: AA-CELL: workload=1k" in text
    assert "AA-CELL: workload=1k" in text
    assert "NOT-AA: workload=vision" in text
    assert "errors: fail=1" in text
    assert "[redacted]" in text
    assert webhook.url not in text
    assert "http" not in text
    assert webhook.url not in stdout and webhook.url not in stderr


def test_generic_format_posts_the_structured_object(webhook, tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "sweep.log").write_text("RUN: vllm bench sweep serve\n")
    process = _start(
        run_dir, webhook.url, extra=["--format", "generic", "--budget-min", "60"]
    )
    assert _wait_for(lambda: len(webhook.posts) >= 1)
    process.terminate()
    _, stderr = process.communicate(timeout=15)
    assert process.returncode == 0
    assert "POST-OK" in stderr

    start = webhook.posts[0]
    assert start["kind"] == "start"
    assert start["run_id"] == "run-42"
    assert start["instance"] == "i-123"
    assert start["sku"] == "RTX-4090"
    assert start["budget_min"] == 60
    assert isinstance(start["elapsed_s"], float)
    assert start["started_source"] == "daemon"
    assert start["next_update_utc"].endswith("Z")
    assert start["errors"]["fail"] == 0
    assert "current: RUN: vllm bench sweep serve" in start["text"]


def test_spend_uses_the_instance_start_when_supplied(webhook, tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    started = time.time() - 3600
    process = _start(
        run_dir,
        webhook.url,
        extra=["--price-per-hour", "1.0", "--format", "generic"],
        env_extra={"SUPERINFER_RUN_STARTED_AT": str(started)},
    )
    assert _wait_for(lambda: len(webhook.posts) >= 1)
    process.terminate()
    process.communicate(timeout=15)
    start = webhook.posts[0]
    assert start["started_source"] == "instance"
    assert "instance start" in start["text"]
    assert start["elapsed_s"] >= 3590
    assert start["spent_usd"] >= 0.99


def test_ready_file_is_written_after_the_start_post(webhook, tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    ready = tmp_path / "ready"
    process = _start(run_dir, webhook.url, extra=["--ready-file", str(ready)])
    assert _wait_for(ready.exists)
    assert _wait_for(lambda: len(webhook.posts) >= 1)
    process.terminate()
    process.communicate(timeout=15)
    assert _first_line(webhook.posts[0]).endswith(" start")


def test_a_failing_webhook_is_logged_and_does_not_kill_the_notifier(webhook, tmp_path):
    webhook.server.fail = True
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    process = _start(run_dir, webhook.url)
    assert _wait_for(lambda: len(webhook.posts) >= 2)
    assert process.poll() is None  # still ticking after failed posts
    process.terminate()
    _, stderr = process.communicate(timeout=15)
    assert process.returncode == 0
    assert "POST-FAIL" in stderr
    assert "POST-OK" not in stderr
    assert len(webhook.posts) >= 3  # start, tick(s) and exit were all attempted


def test_without_a_webhook_it_only_prints(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "suite.log").write_text(
        "SUITE-LOAD: workload=math tasks=1\n"
        "SUITE: workload=math accuracy=1.0000 valid=1/1 MEASURED(suite run)\n"
    )
    process = _start(run_dir, None)
    time.sleep(0.7)
    process.terminate()
    stdout, stderr = process.communicate(timeout=15)
    assert process.returncode == 0
    assert "NOTIFY-STDOUT: kind=start" in stdout
    assert "NOTIFY-STDOUT: kind=tick" in stdout
    assert "NOTIFY-STDOUT: kind=exit" in stdout
    assert "SUITE: workload=math" in stdout
    assert "POST-" not in stdout and "POST-" not in stderr
    assert "http" not in stdout


# ---------------------------------------------------------------- units
def test_parse_started_at_accepts_epoch_and_iso():
    assert rn.parse_started_at("0") == 0.0
    assert abs(rn.parse_started_at("2026-01-01T00:00:00Z") - 1767225600.0) < 1
    assert rn.parse_started_at("") is None
    assert rn.parse_started_at("not-a-time") is None


def test_redact_removes_the_webhook_and_token_like_values():
    url = "https://hooks.example/abc?token=1"
    text = f"sent to {url}"
    assert url not in rn.redact(text, url)
    assert "[redacted]" in rn.redact(text, url)
    assert "abc123" not in rn.redact("api_key=abc123", "")
    assert "hunter2" not in rn.redact("password: hunter2", "")


def test_scan_run_finds_the_current_step_tags_and_error_counts(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "suite.log").write_text(
        "SUITE-LOAD: workload=math tasks=1\n"
        "SUITE: workload=math accuracy=1.0 valid=1/1\n"
        "AA-CELL: workload=1k cell=aa-1k-c1 ttft_p50_ms=12.00 MEASURED(a.json)\n"
        "NOT-AA: workload=vision reason=language only MEASURED(b.json)\n"
        "INVALID one row\n"
    )
    status = rn.scan_run(run_dir)
    assert status["current"].startswith("AA-CELL: workload=1k")
    assert status["errors"] == {
        "fail": 0,
        "traceback": 0,
        "not_run": 0,
        "invalid": 1,
    }
    joined = "\n".join(status["lines"])
    assert "SUITE: workload=math" in joined
    assert "AA-CELL: workload=1k" in joined
    assert "NOT-AA: workload=vision" in joined


def test_error_counts_cover_the_whole_log_and_never_go_down(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    log = run_dir / "suite.log"
    log.write_text("FAIL one\n" + "noise\n" * 20000 + "INVALID row\n")
    counter = rn.ErrorCounter()
    first = rn.scan_run(run_dir, counter)["errors"]
    assert first["fail"] == 1 and first["invalid"] == 1
    assert rn.scan_run(run_dir, counter)["errors"] == first  # no double count
    with log.open("a", encoding="utf-8") as handle:
        handle.write("FAIL two\nNOT-RUN workload=repo-qa\n")
    second = rn.scan_run(run_dir, counter)["errors"]
    assert second["fail"] == 2
    assert second["not_run"] == 1
    assert second["invalid"] == 1
    # The first FAIL is well outside the 64 KB tail, yet it is still counted.
    assert "FAIL one" not in "\n".join(rn.tail_lines(run_dir))


def test_a_truncated_log_restarts_that_files_count(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    log = run_dir / "suite.log"
    log.write_text("FAIL one\n")
    counter = rn.ErrorCounter()
    assert rn.scan_run(run_dir, counter)["errors"]["fail"] == 1
    log.write_text("NOT-RUN only\n")
    errors = rn.scan_run(run_dir, counter)["errors"]
    assert errors["fail"] == 0 and errors["not_run"] == 1


def test_scan_run_with_a_missing_directory_is_empty(tmp_path):
    status = rn.scan_run(tmp_path / "nope")
    assert status["current"] == ""
    assert status["lines"] == []
    assert all(count == 0 for count in status["errors"].values())
