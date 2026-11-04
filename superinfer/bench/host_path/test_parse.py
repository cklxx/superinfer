# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU check of parse.py on a hand-built nsys sqlite subset; run with
.venv/bin/python -I on this file. Two worker processes reuse the same CUDA
correlation ids, as real traces do, so a per-process key is required."""

import sqlite3
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import parse  # noqa: E402

US = 1000


def gtid(pid: int, tid: int) -> int:
    return (pid << 24) | tid


def build(path: Path) -> None:
    con = sqlite3.connect(path)
    con.executescript(
        """
        create table StringIds (id integer, value text);
        create table NVTX_EVENTS (start integer, end integer, eventType integer,
            text text, textId integer, globalTid integer);
        create table CUPTI_ACTIVITY_KIND_RUNTIME (start integer, end integer,
            correlationId integer, globalTid integer);
        create table CUPTI_ACTIVITY_KIND_GRAPH_TRACE (start integer, end integer,
            correlationId integer, globalPid integer);
        """
    )
    nvtx, runtime, graphs = [], [], []
    engine = gtid(10, 10)
    # Engine step 1: schedule 100, submit 20 (ends at 120 us).
    nvtx += [
        (0, 400 * US, "engine_core: step 1", engine),
        (0, 100 * US, "engine_core: schedule", engine),
        (100 * US, 120 * US, "engine_core: submit", engine),
    ]
    for rank, pid in ((0, 20), (1, 30)):
        main, out = gtid(pid, pid), gtid(pid, pid + 1)
        for n in (1, 2):
            t = (n - 1) * 1000 * US + 130 * US  # step start
            nvtx += [
                (t - 30 * US, t, f"worker {rank}: wait rpc", main),
                (t, t + 400 * US, f"worker {rank}: execute_model {n}", main),
                (t, t + 300 * US, "runner: prepare_inputs", main),
                (t + 300 * US, t + 310 * US, "runner: graph replay", main),
                (t + 450 * US, t + 600 * US, f"worker {rank}: sample_tokens {n}", main),
                (t + 450 * US, t + 460 * US, "runner: post_forward graph", main),
                (t + 460 * US, t + 560 * US, "runner: draft", main),
                (t + 600 * US, t + 650 * US, f"worker {rank}: output sync", out),
            ]
            # The same correlation ids in both processes.
            runtime += [
                (t + 305 * US, t + 306 * US, 2 * n, main),
                (t + 455 * US, t + 456 * US, 2 * n + 1, main),
            ]
            graphs += [
                (t + 320 * US, t + 420 * US, 2 * n, pid << 24),
                (t + 470 * US, t + 500 * US, 2 * n + 1, pid << 24),
            ]
    con.executemany(
        "insert into NVTX_EVENTS values (?, ?, 59, ?, null, ?)",
        nvtx + [(5, None, "Python Periodic Sampling", engine)],
    )
    con.executemany("insert into CUPTI_ACTIVITY_KIND_RUNTIME values (?,?,?,?)", runtime)
    con.executemany(
        "insert into CUPTI_ACTIVITY_KIND_GRAPH_TRACE values (?,?,?,?)", graphs
    )
    con.commit()


def main() -> None:
    with tempfile.TemporaryDirectory() as d:
        trace = Path(d) / "t.sqlite"
        build(trace)
        rows, cols = parse.analyze(trace)
        assert len(rows) == 4, rows
        by = {(r["rank"], r["step"]): r for r in rows}
        for rank in (0, 1):
            first, second = by[(rank, 1)], by[(rank, 2)]
            # Each rank sees only its own two graph replays per step.
            assert abs(first["gpu_span_us"] - 180) < 1e-6, first
            assert abs(first["gpu_busy_us"] - 130) < 1e-6, first
            assert abs(first["host:prepare_inputs"] - 300) < 1e-6
            assert abs(first["host:draft"] - 100) < 1e-6
            assert abs(first["host:wait rpc"] - 30) < 1e-6
            assert abs(first["host:output sync"] - 50) < 1e-6
            assert "gap_us" not in first
            # Step 2 GPU starts at 1000+130+320; step 1 ended at 130+500.
            assert abs(second["gap_us"] - 820) < 1e-6, second
            # The gap: draft 60 (to 690), sync none on main, wait 30, prep 300,
            # replay 10 (to 1440), and untracked for the rest.
            assert abs(second["gap:draft"] - 60) < 1e-6, second
            assert abs(second["gap:wait rpc"] - 30) < 1e-6, second
            assert abs(second["gap:prepare_inputs"] - 300) < 1e-6, second
            assert abs(second["gap:untracked"] - (820 - 60 - 30 - 300 - 10)) < 1e-6
            assert first["engine_step"] == 1 and abs(first["dispatch_us"] - 10) < 1e-6
            assert abs(first["engine:schedule"] - 100) < 1e-6
        out = parse.summarize(rows, cols, "t.sqlite")
        assert "| gap_us | 2 | 820.0 |" in out, out
    print("HOST-PATH PARSE TEST PASS")


if __name__ == "__main__":
    main()
