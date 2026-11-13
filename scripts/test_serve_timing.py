# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The startup breakdown must come from the server's own log, or say n/a."""

# ruff: noqa: E501 -- the log fixture below is a verbatim capture; rewrapping
# it would stop it testing the lines vLLM actually writes.

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location(
        "serve_timing", ROOT / "scripts/serve_timing.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


summarize = _load().summarize

# Captured verbatim from a real server start on the pinned venv
# (vllm 0.32.1rc1.dev537+g51d2a8559, RTX 4070 Ti SUPER, 2026-11-14).
REAL_LOG = """
(EngineCore pid=3597475) INFO 11-14 01:17:49 [base_loader.py:82] Initializing model took 0.790026 seconds
(EngineCore pid=3597475) INFO 11-14 01:17:49 [default_loader.py:506] Loading weights took 0.20 seconds
(EngineCore pid=3597475) INFO 11-14 01:17:51 [model_runner.py:431] Model loading took 0.93 GiB memory and 2.496688 seconds
(EngineCore pid=3597475) INFO 11-14 01:17:52 [monitor.py:40] [backbone] Starting torch.compile
(EngineCore pid=3597475) INFO 11-14 01:18:01 [monitor.py:62] [backbone] torch.compile took 8.86 s in total
(EngineCore pid=3597475) INFO 11-14 01:18:04 [model_runner.py:1156] Graph capturing finished in 2 secs, took 0.26 GiB
(EngineCore pid=3597475) INFO 11-14 01:18:04 [kernel_warmup.py:192] JIT kernel warmup finished in 0.00s.
(EngineCore pid=3597475) INFO 11-14 01:18:09 [model_runner.py:1156] Graph capturing finished in 3 secs, took 0.18 GiB
(EngineCore pid=3597475) INFO 11-14 01:18:10 [core.py:397] init engine (profile, create kv cache, warmup model) took 19.75 s (compilation: 8.86 s)
"""


def test_every_phase_is_read_from_a_real_log():
    line = summarize(REAL_LOG, ready_s=40)
    assert "ready=40s" in line
    assert "weights_load=0.2s" in line
    assert "model_load=2.5s" in line
    assert "compile=8.9s" in line
    assert "engine_init=19.8s" in line
    assert "n/a" not in line


def test_concurrent_ranks_report_the_slowest_not_the_sum():
    # Four ranks load in parallel on 4xH200: adding their times would invent
    # minutes that never elapsed.
    log = "\n".join(
        f"(EngineCore pid={i}) Loading weights took {t} seconds"
        for i, t in enumerate((610.0, 598.1, 604.4, 612.9))
    )
    assert "weights_load=612.9s" in summarize(log)


def test_a_phase_the_server_never_logged_is_not_zero():
    # A server that died before cudagraph capture must not report 0s capture.
    line = summarize("Loading weights took 4.00 seconds\n")
    assert "weights_load=4.0s" in line
    assert "cudagraph=n/a" in line
    assert "engine_init=n/a" in line


def test_an_empty_log_reports_nothing_measured():
    line = summarize("")
    assert line.startswith("SERVE-TIME:")
    assert "0.0s" not in line
