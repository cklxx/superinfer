# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Summarise where a vLLM server's startup time went.

Engine init was ~10 of the ~40 paid bring-up minutes on 4xH200 and has never
been measured: every paid attempt so far died during it. This reads the
server's own log after it reports ready and prints one `SERVE-TIME:` line, so
the first run that does come up attributes those minutes instead of leaving
them to a guess.

Ranks run concurrently, so each phase reports the slowest rank, not the sum.
A phase vLLM did not log is `n/a`, never 0.

Usage::

    python scripts/serve_timing.py <serve.log> [ready_seconds]
"""

from __future__ import annotations

import sys
from pathlib import Path

import regex as re

# Captured from vllm 0.32.1rc1.dev537+g51d2a8559, the pinned build.
PHASES: tuple[tuple[str, str], ...] = (
    ("weights_load", r"Loading weights took ([0-9.]+) seconds"),
    ("model_load", r"Model loading took [0-9.]+ GiB memory and ([0-9.]+) seconds"),
    ("compile", r"torch\.compile took ([0-9.]+) s in total"),
    ("cudagraph", r"Graph capturing finished in ([0-9.]+) secs"),
    ("kernel_warmup", r"JIT kernel warmup finished in ([0-9.]+)s"),
    ("engine_init", r"init engine \([^)]*\) took ([0-9.]+) s"),
)


def summarize(log_text: str, ready_s: float | None = None) -> str:
    parts = []
    if ready_s is not None:
        parts.append(f"ready={float(ready_s):.0f}s")
    for name, pattern in PHASES:
        found = [float(m) for m in re.findall(pattern, log_text)]
        parts.append(f"{name}={max(found):.1f}s" if found else f"{name}=n/a")
    return "SERVE-TIME: " + " ".join(parts)


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: serve_timing.py <serve.log> [ready_seconds]")
    log = Path(sys.argv[1])
    if not log.is_file():
        print("SERVE-TIME: no serve log")
        return
    ready = float(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] else None
    print(summarize(log.read_text(errors="replace"), ready))


if __name__ == "__main__":
    main()
