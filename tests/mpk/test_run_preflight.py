"""The session refuses Engram before reading any checkpoint payload or touching a device."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from superinfer.mpk.builders.weights import FIXTURE_CONFIG

ROOT = Path(__file__).resolve().parents[2]


def test_run_script_books_early_engram_refusal_with_zero_spend(tmp_path):
    # Only config.json exists: no tokenizer, shard header or checkpoint payload can have been loaded.
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_bytes(FIXTURE_CONFIG.read_bytes())
    result = subprocess.run(["bash", str(ROOT / "scripts/run-v41-mpk.sh"), str(model)], cwd=ROOT,
                            env={**os.environ, "PY": sys.executable, "RUNS": str(tmp_path / "runs")},
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 3, result.stdout + result.stderr
    assert "STEP preflight exit=3" in result.stdout and "s REFUSED" in result.stdout
    assert "FAIL" not in result.stdout and "=== deepinfer" not in result.stdout
    row = json.loads((tmp_path / "runs/ledger.jsonl").read_text().splitlines()[-1])
    assert (row["verdict"], row["step_reached"], row["gpu_min"]) == ("REFUSED", "preflight", 0)
