"""The device-free compile gate refuses missing compilers and empty job counts, never SKIPs."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("args", "message"),
    [(["--nvcc", "/does-not-exist/si-nvcc"], "HARNESS-BUILD: FAIL nvcc missing"), (["--jobs", "0"], "must be > 0")],
)
def test_build_refuses_unrunnable_configuration(tmp_path: Path, args: list[str], message: str) -> None:
    done = subprocess.run(
        [sys.executable, "-m", "superinfer.mpk.adapters.mirage.harness_build", "--out", str(tmp_path), *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert done.returncode != 0
    assert message in done.stdout + done.stderr
    assert "HARNESS-BUILD: PASS" not in done.stdout and "SKIP" not in done.stdout
