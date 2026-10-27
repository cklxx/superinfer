"""The base bench shares the smoke report and measures both layouts, with honest CPU/alpha provenance."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/bench-w4a8.sh"


def _bench(tmp_path: Path, *args: str, py: str | Path = sys.executable, runs: Path | None = None) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "PY": str(py),
        "RUNS": str(runs or tmp_path / "runs"),
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "CUDA_VISIBLE_DEVICES": "",
    }
    return subprocess.run(["bash", str(SCRIPT), *args], cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)


def test_bench_two_cpu_layouts_emit_the_smoke_fields_and_the_measured_alpha(tmp_path: Path) -> None:
    done = _bench(tmp_path, "--dry-run", "--prompt", "1", "--out", "2", "--warmup", "0", "--reps", "1")
    assert done.returncode == 0, done.stdout + done.stderr
    reports = [json.loads(line.removeprefix("REPORT ")) for line in done.stdout.splitlines() if line.startswith("REPORT ")]
    assert len(reports) == 2
    assert [r["layout"] for r in reports] == [[1, 1, 1], [8, 8, 8]]
    assert [r["collective_count"] for r in reports] == [0, 81]
    assert [r["collective_ms"] for r in reports] == [0, 2.80908]
    # Report the largest card: uneven Engram row cuts put it 264 B above the design's rank-0 number.
    assert reports[1]["target_stored_bytes_per_card"] == 64_776_101_896
    assert reports[0]["target_mapped_weight_bytes_per_card"] == 61_804_632_576
    for r in reports:
        for key in ("ttft_ms", "itl_p50_ms", "itl_p95_ms", "decode_tok_s", "e2e_tok_s"):
            assert r[key] > 0, key
        assert r["collective_alpha_us"] == 34.68
        assert r["peak_hbm_bytes"] is None and r["runtime"] == "cpu" and r["dry_run"]
        assert r["measurement_scope"] == "tiny CPU synthetic" and "estimate" in r["collective_time_source"]
        assert r["deterministic"] and r["out_lengths"] == [2] and len(r["first_ids"]) == 2
        if r["cards"] == 1:
            # generated fixture has no Engram module; the device plan omits hc (hc_mult 4), recorded as refused
            assert r["target_device_refusal"].startswith("hc refused: hc_mult 4")
            assert "Engram refused" not in r["target_device_refusal"]
        else:
            assert "Engram refused" in r["target_device_refusal"]
    (artifact,) = (tmp_path / "runs").glob("bench-w4a8-*/report.jsonl")
    assert [json.loads(line) for line in artifact.read_text().splitlines()] == reports
    last = done.stdout.strip().splitlines()[-1]
    assert last.startswith("BENCH-W4A8: DRY-RUN PASS mpk/cpu bf16 activations, w4a8 weights, in "), last
    assert last.endswith("; layouts (1, 1, 1), (8, 8, 8)"), last


@pytest.mark.parametrize(
    "body, reason",
    [
        ("exit 3", "exit 3 without a verdict"),
        ("exit 0", "exit 0 without a verdict line"),
        ("kill -SEGV $$", "killed by signal 11"),
        ("echo 'CUDA error: out of memory'; echo 'BENCH-W4A8: PASS bad'", "out of memory"),
    ],
)
def test_bench_shell_breaks_always_print_fail(tmp_path: Path, body: str, reason: str) -> None:
    py = tmp_path / "stand-in-python"
    py.write_text("#!/usr/bin/env bash\nexport TMPDIR=/data/tmp\n" + body + "\n")
    py.chmod(0o755)
    done = _bench(tmp_path, "--dry-run", py=py)
    assert done.returncode != 0
    last = done.stdout.strip().splitlines()[-1]
    assert last.startswith("BENCH-W4A8: FAIL ") and reason in last, done.stdout


def test_bench_setup_failure_is_also_a_fail_line(tmp_path: Path) -> None:
    blocked = tmp_path / "file"
    blocked.write_text("cannot create a directory below a file")
    done = _bench(tmp_path, "--dry-run", runs=blocked)
    assert done.returncode != 0
    assert done.stdout.strip().splitlines()[-1].startswith("BENCH-W4A8: FAIL ")


@pytest.mark.parametrize("args", [("--out", "1"), ("--reps", "0"), ("--warmup", "-1"), ("--unknown",)])
def test_bench_invalid_protocol_is_a_fail_line(tmp_path: Path, args: tuple[str, ...]) -> None:
    done = _bench(tmp_path, "--dry-run", *args)
    assert done.returncode == 1
    assert done.stdout.strip().splitlines()[-1].startswith("BENCH-W4A8: FAIL "), done.stdout


@pytest.mark.parametrize("text, reason", [(None, "absent.md"), ("no measured alpha", "cannot read the measured alpha"),
                                          ("# Measured NCCL: 0 µs per 10,240 B allreduce\n", "invalid measured alpha 0.0")])
def test_bench_missing_or_changed_alpha_source_fails_closed(tmp_path: Path, text: str | None, reason: str) -> None:
    path = tmp_path / "absent.md"
    if text is not None:
        path = tmp_path / "alpha.md"
        path.write_text(text)
    done = _bench(tmp_path, "--dry-run", "--alpha-report", str(path))
    last = done.stdout.strip().splitlines()[-1]
    assert done.returncode == 1 and last.startswith("BENCH-W4A8: FAIL ") and reason in last, done.stdout


def test_bench_caller_supplies_alpha_to_every_report(tmp_path: Path) -> None:
    path = tmp_path / "measured.md"
    path.write_text("# Measured NCCL: 17.34 µs per 10,240 B allreduce\n")
    done = _bench(tmp_path, "--dry-run", "--alpha-report", str(path),
                  "--prompt", "1", "--out", "2", "--warmup", "0", "--reps", "1")
    assert done.returncode == 0, done.stdout + done.stderr
    reports = [json.loads(line[7:]) for line in done.stdout.splitlines() if line.startswith("REPORT ")]
    assert len(reports) == 2
    assert [r["collective_alpha_us"] for r in reports] == [17.34, 17.34]
    assert [r["alpha_us"] for r in reports] == [17.34, 17.34]
    assert [r["collective_ms"] for r in reports] == [0, 1.40454]
    assert [r["collective_ms_per_token"] for r in reports] == [0, 1.4045]
    assert "[layout (8, 8, 8)]; layouts (1, 1, 1), (8, 8, 8)" in done.stdout.splitlines()[-1]


def test_bench_wall_clock_cap_is_a_fail_verdict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    py = tmp_path / "sleep-python"
    py.write_text("#!/usr/bin/env bash\nexport TMPDIR=/data/tmp\nexec sleep 30\n")
    py.chmod(0o755)
    monkeypatch.setenv("W4A8_CAP_MIN", "0.001")
    done = _bench(tmp_path, "--dry-run", py=py)
    assert done.returncode != 0
    assert done.stdout.strip().splitlines()[-1].startswith("BENCH-W4A8: FAIL wall-clock cap of 0.001 min reached")


def test_bench_missing_interpreter_prints_fail(tmp_path: Path) -> None:
    done = _bench(tmp_path, "--dry-run", py=tmp_path / "absent-python")
    assert done.returncode != 0
    assert done.stdout.strip().splitlines()[-1].startswith("BENCH-W4A8: FAIL ")
