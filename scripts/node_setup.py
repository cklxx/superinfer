"""Own setup and its bounded attempt-relative estimate, retaining the original boot clock.

Adaptive estimates use the entire payload at each observed rate, anchored to the
attempt's start minute, never to the latest sample. RX includes unrelated traffic:
this is a conservative MODEL, not verified-byte progress. Slowdowns may extend the
estimate, never past the absolute ceiling; fixed NODE_SETUP_MIN stays boot-relative.
"""

from __future__ import annotations

import argparse
import math
import os
import signal
import subprocess
import time
from contextlib import suppress
from pathlib import Path
from types import FrameType

SNAPSHOT_BYTES = 510286023000


def positive(name: str, default: int) -> int:
    value = int(os.environ.get(name, default))
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--initial", type=int, required=True)
    parser.add_argument("--rate", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    rate = None
    try:
        positive("DOWNLOAD_RATE_S", 60)
        maximum = positive("NODE_SETUP_MAX_MIN", 120)
        allowance = positive("NODE_SETUP_ALLOWANCE_MIN", 15)
        fixed = positive("NODE_SETUP_MIN", args.initial) if "NODE_SETUP_MIN" in os.environ else None
        floor = positive("DOWNLOAD_MIN_MBS", 1) if "DOWNLOAD_MIN_MBS" in os.environ else None
        if maximum <= allowance or (fixed is not None and fixed > maximum):
            raise ValueError("NODE_SETUP_MAX_MIN must exceed the allowance and cover NODE_SETUP_MIN")
        attempt = max(0, int((time.time() - args.start) // 60))
        minutes = fixed or min(maximum, attempt + args.initial)
        available = maximum - attempt - allowance
        if floor is None:
            window = maximum - allowance if fixed is not None else max(1, available)
            floor = math.ceil(SNAPSHOT_BYTES / (window * 60e6))
        if not command:
            raise ValueError("no setup command")
    except ValueError as exc:
        print(f"SETUP download: FAIL {exc}; rate not measured", flush=True)
        return 2

    def save() -> None:
        args.state.write_text(f"{minutes} {rate if rate is not None else 'unmeasured'}\n")

    def fail(reason: str) -> None:
        measured = f"{rate} MB/s" if rate is not None else "not measured"
        print(f"SETUP download: FAIL {reason}; rate {measured}", flush=True)

    save()
    if time.time() >= args.start + minutes * 60:
        fail(f"T+{minutes} passed before setup started")
        return 124
    interrupted = 0

    def interrupt(signum: int, _frame: FrameType | None) -> None:
        nonlocal interrupted
        interrupted = signum

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, interrupt)
    child = subprocess.Popen(command, start_new_session=True)
    rc = None
    first = True
    previous = ""
    try:
        while child.poll() is None:
            if interrupted:
                fail(f"interrupted by signal {interrupted}")
                rc = 128 + interrupted
                break
            try:
                sample = args.rate.read_text().strip()
            except FileNotFoundError:
                sample = ""
            if sample and sample != previous:
                previous = sample
                rate = int(sample.split()[1])  # sample epoch, integer decimal MB/s
                before = minutes
                if fixed is None:
                    estimate = attempt + math.ceil(SNAPSHOT_BYTES / max(rate, 1) / 60e6) + allowance
                    minutes = min(maximum, max(minutes, estimate))
                if first or minutes != before:
                    print(
                        f"SETUP budget: rate {rate} MB/s, floor {floor} MB/s, deadline T+{minutes} min, ceiling T+{maximum}; "
                        f"MODEL full payload from attempt T+{attempt}, not verified-byte progress",
                        flush=True,
                    )
                first = False
                save()
                if rate < floor:
                    fail(f"{rate} < {floor} MB/s: destroy the instance")
                    rc = 1
                    break
            if time.time() >= args.start + minutes * 60:
                fail(f"T+{minutes}: setup still running at the abort point")
                rc = 124
                break
            time.sleep(0.2)
        if rc is None:
            rc = child.wait()
        return rc if rc >= 0 else 128 - rc
    finally:
        # Only this invocation's process group, including the download and rate watcher.
        try:
            os.killpg(child.pid, signal.SIGTERM)
            with suppress(subprocess.TimeoutExpired):
                child.wait(timeout=2)
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.wait()
        save()


if __name__ == "__main__":
    raise SystemExit(main())
