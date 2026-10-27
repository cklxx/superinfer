"""Real device-free launch guards: no substitute CUDA, interpreter, or Mirage runtime."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/run-v41-mpk.sh"


def test_missing_interpreter_is_not_a_ledger_stop_rule(tmp_path):
    result = subprocess.run(["bash", str(SCRIPT), "--smoke"], capture_output=True, text=True, cwd=ROOT,
                            env={**os.environ, "PY": str(tmp_path / "absent"), "RUNS": str(tmp_path / "runs")}, timeout=10)
    assert result.returncode == 1
    assert "no python at" in result.stderr
    assert not (tmp_path / "runs").exists()


def test_smoke_does_not_silently_ignore_model_or_reference():
    for extra in (["/absent/checkpoint"], ["--ref-url", "http://127.0.0.1:30002"]):
        result = subprocess.run(["bash", str(SCRIPT), "--smoke", *extra], capture_output=True, text=True,
                                cwd=ROOT, timeout=10)
        assert result.returncode == 2 and "usage:" in result.stderr
