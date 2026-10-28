"""node-profile.sh's public CPU replay excludes launch-zero warm-up from profiler cost."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def replay(tmp_path: Path, launches: list[tuple[int, str, float]]) -> subprocess.CompletedProcess:
    log = tmp_path / "rank-0.stdout"
    log.write_text("".join(
        f"MPK-PROFILE launch {n} rank 0 recording {mode}: 96 positions in 1.0 s, {ms:.3f} ms per position\n"
        for n, mode, ms in launches
    ))
    return subprocess.run(
        ["bash", str(ROOT / "scripts/node-profile.sh"), "--launch-cost", str(log)],
        env={**os.environ, "PY": sys.executable}, text=True, capture_output=True, check=False,
    )


def test_first_off_launch_is_warmup_not_profiler_savings(tmp_path: Path) -> None:
    done = replay(tmp_path, [(0, "off", 14.136), (1, "on", 6.876), (2, "off", 6.848)])
    assert done.returncode == 0, done.stdout + done.stderr
    assert "MPK-PROFILE-COST: PASS 6.848 ms off, 6.876 ms on per position (+0.4%)" in done.stdout
    assert "10.492" not in done.stdout and "-34.5%" not in done.stdout


@pytest.mark.parametrize("launches", [
    [(0, "off", 14.136), (1, "on", 6.876)],
    [(0, "on", 14.136), (2, "off", 6.848)],
    [],
])
def test_missing_warm_pair_fails(tmp_path: Path, launches: list[tuple[int, str, float]]) -> None:
    done = replay(tmp_path, launches)
    assert done.returncode == 1
    assert "MPK-PROFILE-COST: FAIL" in done.stdout
    assert "no warm recording off/on launch pair" in done.stderr
    assert "PASS" not in done.stdout


def test_remaining_launches_use_medians(tmp_path: Path) -> None:
    done = replay(tmp_path, [(0, "off", 100), (1, "on", 9), (2, "off", 6), (3, "on", 11), (4, "off", 10)])
    assert done.returncode == 0, done.stdout + done.stderr
    assert "8.000 ms off, 10.000 ms on per position (+25.0%)" in done.stdout
