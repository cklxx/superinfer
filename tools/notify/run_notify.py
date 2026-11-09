#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Post hourly progress for a GPU run. Stdlib only, webhook-agnostic.

Start it next to a run and stop it when the run ends; it posts once at start, once per
`--interval` (default one hour), and once on SIGTERM/SIGINT (the exit post). The message
is built from the run directory: run id, instance/SKU, elapsed time and spend, budget
left, the current step, the last MEASURED/SUITE/AA-CELL/NOT-AA lines, and error counts.

The destination is the URL in `SUPERINFER_NOTIFY_WEBHOOK`. With no URL it prints to
stdout only. The default payload is Slack-compatible (`{"text": ...}`); `--format
generic` posts the structured object. A failed post is logged and retried on the next
tick; it never stops the run. Messages never contain the webhook URL or token-like
values.

Every message says when the next one is due, so a silent box is itself the alarm.
Spend uses `SUPERINFER_RUN_STARTED_AT` (epoch seconds or ISO-8601) when set, otherwise
the daemon's own start; the message labels which one was used.

    SUPERINFER_NOTIFY_WEBHOOK=https://... python tools/notify/run_notify.py \
        --run-dir /data/tmp/sweep --budget-min 120 --price-per-hour 0.30
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import signal
import sys
import threading
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

TAG_ORDER = ("MEASURED", "SUITE", "AA-CELL", "NOT-AA")
CURRENT_MARKERS = ("RUN:", "EXTRA:", "SUITE-LOAD:", "SUITE:", "AA-CELL:", "cell=")
SECRET_RE = re.compile(
    r"(?i)\b(api[_-]?key|token|secret|password|bearer)\b\s*[=:]\s*\S+"
)
LOG_NAMES = ("sweep.log", "suite.log", "run.log")
TAIL_BYTES = 64 * 1024
MAX_LINE = 240
DEFAULT_INTERVAL = 3600.0
POST_TIMEOUT_S = 10


def parse_started_at(value: str | None) -> float | None:
    """Parse SUPERINFER_RUN_STARTED_AT as epoch seconds or ISO-8601, else None."""
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        pass
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.timestamp()


def utc_iso(epoch: float) -> str:
    return (
        datetime.fromtimestamp(epoch, UTC)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def redact(text: str, webhook: str = "") -> str:
    """Remove the webhook URL and token-like assignments before anything is shown."""
    if webhook:
        text = text.replace(webhook, "[redacted]")
    return SECRET_RE.sub(lambda match: f"{match.group(1)}=[redacted]", text)


ERROR_MARKERS = {
    "fail": "FAIL",
    "traceback": "Traceback (most recent call last)",
    "not_run": "NOT-RUN",
    "invalid": "INVALID",
}


def log_paths(run_dir: Path) -> list[Path]:
    """The run's log files, oldest first, excluding the notifier's own log."""
    candidates = [run_dir / name for name in LOG_NAMES]
    candidates += sorted(run_dir.glob("*.log"))
    paths: list[Path] = []
    seen: set[Path] = set()
    for path in candidates:
        try:
            resolved = path.resolve()
        except OSError:
            continue
        if path.name == "notify.log" or resolved in seen or not path.is_file():
            continue
        seen.add(resolved)
        paths.append(path)
    with contextlib.suppress(OSError):
        paths.sort(key=lambda path: path.stat().st_mtime)
    return paths


class ErrorCounter:
    """Count error markers over the whole logs, resuming from per-file offsets.

    A 64 KB tail makes counts fall when old lines scroll out; resuming from the last
    offset means each line is counted once and the counts never go down. A truncated
    file restarts that file's counts from zero.
    """

    def __init__(self) -> None:
        self.offsets: dict[Path, int] = {}
        self.counts: dict[Path, dict[str, int]] = {}
        self.prefixes: dict[Path, bytes] = {}

    def update(self, paths: list[Path]) -> None:
        for path in paths:
            try:
                with path.open("rb") as handle:
                    size = os.fstat(handle.fileno()).st_size
                    prefix = handle.read(64)
                    offset = self.offsets.get(path, 0)
                    counts = self.counts.get(path)
                    rewritten = (
                        path in self.prefixes
                        and prefix[: len(self.prefixes[path])] != self.prefixes[path]
                    )
                    if counts is None or size < offset or rewritten:
                        offset = 0
                        counts = dict.fromkeys(ERROR_MARKERS, 0)
                        self.counts[path] = counts
                    self.prefixes[path] = prefix
                    if path in self.offsets and size == offset and not rewritten:
                        continue
                    handle.seek(offset)
                    data = handle.read()
            except OSError:
                continue
            if not data:
                self.offsets[path] = size
                continue
            if not data.endswith(b"\n"):
                continue  # keep the partial line for the next tick
            text = data.decode("utf-8", "replace")
            for key, marker in ERROR_MARKERS.items():
                counts[key] += sum(marker in line for line in text.splitlines())
            self.offsets[path] = size

    def totals(self) -> dict[str, int]:
        return {
            key: sum(counts[key] for counts in self.counts.values())
            for key in ERROR_MARKERS
        }


def tail_lines(run_dir: Path, limit: int = TAIL_BYTES) -> list[str]:
    """Lines from the tail of the run's logs, oldest file first."""
    lines: list[str] = []
    for path in log_paths(run_dir):
        try:
            size = path.stat().st_size
            with path.open("rb") as handle:
                handle.seek(max(0, size - limit))
                text = handle.read().decode("utf-8", "replace")
        except OSError:
            continue
        lines.extend(text.splitlines())
    return lines


def scan_run(run_dir: Path, counter: ErrorCounter | None = None) -> dict:
    """Current step, last tagged lines and whole-log error counts."""
    lines = tail_lines(run_dir)
    counter = counter or ErrorCounter()
    counter.update(log_paths(run_dir))
    errors = counter.totals()
    tagged: dict[str, str] = {}
    for line in lines:
        for tag in TAG_ORDER:
            if tag in line:
                tagged[tag] = line.strip()
    current = ""
    for line in lines:
        stripped = line.strip()
        if stripped and any(marker in stripped for marker in CURRENT_MARKERS):
            current = stripped
    if not current:
        non_empty = [line.strip() for line in lines if line.strip()]
        current = non_empty[-1] if non_empty else ""
    unique: list[str] = []
    for tag in TAG_ORDER:
        line = tagged.get(tag)
        if line and line not in unique:
            unique.append(line)
    return {
        "current": current[:MAX_LINE],
        "lines": [line[:MAX_LINE] for line in unique],
        "errors": errors,
    }


class Notifier:
    def __init__(self, args: argparse.Namespace, webhook: str):
        self.args = args
        self.webhook = webhook
        started_epoch = parse_started_at(os.environ.get("SUPERINFER_RUN_STARTED_AT"))
        if started_epoch is None:
            self.started = time.monotonic()
            self.started_source = "daemon"
        else:
            self.started = time.monotonic() - max(0.0, time.time() - started_epoch)
            self.started_source = "instance"
        self.run_id = args.run_id or args.run_dir.resolve().name or "run"
        self.instance = (
            args.instance or os.environ.get("VAST_INSTANCE_ID", "") or "unknown"
        )
        self.sku = (
            args.sku
            or os.environ.get("SUPERINFER_SKU", "")
            or os.environ.get("VAST_GPU_NAME", "")
            or "unknown"
        )
        self.error_counter = ErrorCounter()

    def elapsed_s(self) -> float:
        return time.monotonic() - self.started

    def _text(
        self,
        kind: str,
        elapsed: float,
        budget_left: float | None,
        spent: float,
        status: dict,
        next_update: str | None,
    ) -> str:
        elapsed_text = f"{elapsed:.0f}s" if elapsed < 90 else f"{elapsed / 60:.0f}m"
        if budget_left is None:
            budget_text = "n/a"
        else:
            budget_text = f"{self.args.budget_min:.0f}m total, {budget_left:.0f}m left"
        next_text = (
            "next update by n/a (run ended)"
            if next_update is None
            else f"next update by {next_update}"
        )
        parts = [
            f"[superinfer] run={self.run_id} {kind}",
            f"instance={self.instance} sku={self.sku}",
            f"elapsed={elapsed_text} ({self.started_source} start) "
            f"spend=${spent:.2f} (${self.args.price_per_hour:.2f}/h)",
            f"budget={budget_text}",
            next_text,
        ]
        if status["current"]:
            parts.append(f"current: {status['current']}")
        parts.extend(line for line in status["lines"] if line != status["current"])
        errors = status["errors"]
        parts.append(
            f"errors: fail={errors['fail']} traceback={errors['traceback']} "
            f"not_run={errors['not_run']} invalid={errors['invalid']}"
        )
        return redact("\n".join(parts), self.webhook)

    def payload(self, kind: str) -> dict:
        elapsed = self.elapsed_s()
        budget_left = (
            None
            if self.args.budget_min is None
            else self.args.budget_min - elapsed / 60.0
        )
        spent = elapsed / 3600.0 * self.args.price_per_hour
        status = scan_run(self.args.run_dir, self.error_counter)
        next_update = (
            None
            if kind == "exit"
            else utc_iso(time.time() + max(0.01, self.args.interval))
        )
        text = self._text(kind, elapsed, budget_left, spent, status, next_update)
        data = {
            "kind": kind,
            "run_id": self.run_id,
            "instance": self.instance,
            "sku": self.sku,
            "elapsed_s": round(elapsed, 1),
            "spent_usd": round(spent, 4),
            "price_per_hour": self.args.price_per_hour,
            "budget_min": self.args.budget_min,
            "budget_left_min": (None if budget_left is None else round(budget_left, 1)),
            "started_source": self.started_source,
            "next_update_utc": next_update,
            "current": redact(status["current"], self.webhook),
            "lines": [redact(line, self.webhook) for line in status["lines"]],
            "errors": status["errors"],
            "ts": datetime.now(UTC).isoformat(timespec="seconds"),
            "text": text,
        }
        if self.args.format == "generic":
            return data
        return {"text": text}


def post(payload: dict, webhook: str) -> bool:
    """POST once. Never raises, never logs the URL."""
    request = urllib.request.Request(
        webhook,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=POST_TIMEOUT_S) as response:
            response.read()
        return True
    except Exception as exc:  # a failed post must never kill the run
        reason = redact(f"{type(exc).__name__}: {exc}", webhook)
        print(f"NOTIFY: POST-FAIL {reason}", file=sys.stderr, flush=True)
        return False


def emit(notifier: Notifier, kind: str) -> None:
    payload = notifier.payload(kind)
    if not notifier.webhook:
        print(f"NOTIFY-STDOUT: kind={kind}", flush=True)
        print(payload["text"], flush=True)
        return
    ok = post(payload, notifier.webhook)
    print(f"NOTIFY: kind={kind} {'POST-OK' if ok else 'POST-FAIL'}", file=sys.stderr)


def _env_float(name: str) -> float | None:
    value = os.environ.get(name)
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path.cwd())
    parser.add_argument("--run-id", default="")
    parser.add_argument("--instance", default="")
    parser.add_argument("--sku", default="")
    parser.add_argument(
        "--price-per-hour",
        type=float,
        default=_env_float("SUPERINFER_PRICE_PER_HOUR") or 0.0,
    )
    parser.add_argument(
        "--budget-min", type=float, default=_env_float("SUPERINFER_BUDGET_MIN")
    )
    parser.add_argument("--interval", type=float, default=DEFAULT_INTERVAL)
    parser.add_argument("--format", choices=("slack", "generic"), default="slack")
    parser.add_argument(
        "--ready-file",
        type=Path,
        default=None,
        help="touch this after the start post, so a parent can wait for it",
    )
    args = parser.parse_args(argv)

    webhook = os.environ.get("SUPERINFER_NOTIFY_WEBHOOK", "").strip()
    notifier = Notifier(args, webhook)
    stop = threading.Event()

    def _stop(signum, frame):
        stop.set()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    emit(notifier, "start")
    if args.ready_file is not None:
        with contextlib.suppress(OSError):
            args.ready_file.parent.mkdir(parents=True, exist_ok=True)
            args.ready_file.write_text("")
    while not stop.wait(max(0.01, args.interval)):
        emit(notifier, "tick")
    emit(notifier, "exit")
    return 0


if __name__ == "__main__":
    sys.exit(main())
