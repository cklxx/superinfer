"""The session refuses Engram before reading any checkpoint payload or touching a device."""

from __future__ import annotations

import builtins
import json
import os
import subprocess
import sys
from pathlib import Path

from superinfer.mpk.adapters.mirage import run_preflight
from superinfer.mpk.builders.weights import FIXTURE_CONFIG

ROOT = Path(__file__).resolve().parents[2]


def test_release_preflight_refuses_in_one_line_without_loading(monkeypatch, capsys):
    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        assert name != "torch" and ".runtime" not in name, name
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    assert run_preflight.main([]) == 3
    line = capsys.readouterr().out.strip()
    assert line.startswith("REFUSED: Engram layers 1,14 lookups not run;")
    assert "\n" not in line
    for fact in ("366.22 GiB", "45.78 GiB per rank over 8", "82.10 GiB", "111.62 GiB budget", "29.52 GiB headroom"):
        assert fact in line


def test_preflight_dry_rehearsal_audits_the_default_device_refusal(capsys):
    assert run_preflight.main(["--dry-run"]) == 0
    assert "REFUSED: Engram layers 1,14" in capsys.readouterr().out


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
