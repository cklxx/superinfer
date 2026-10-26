"""Real device-free launch guards: no substitute CUDA, interpreter, or Mirage runtime."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from superinfer.mpk.adapters.mirage import run_preflight
from superinfer.mpk.builders.weights import write_synthetic

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/run-v41-mpk.sh"


def port_guard(*ports: str) -> subprocess.CompletedProcess:
    script = SCRIPT.read_text()
    start = script.index("ports_free() {")
    end = script.index("\n}\n", start) + 3
    return subprocess.run(["bash", "-uc", script[start:end] + '\nports_free', "port-guard"],
                          env={**os.environ, "PY": sys.executable, "DEEPINFER_PORT": ports[0], "MPK_PORT": ports[1]},
                          capture_output=True, text=True, timeout=10)


def test_non_http_listener_is_not_a_free_port():
    # Nothing accepts or speaks HTTP. The old curl guard either missed this or waited indefinitely.
    with socket.socket() as listener:
        listener.bind(("0.0.0.0", 0))
        listener.listen()
        port = str(listener.getsockname()[1])
        result = port_guard(port, "30001" if port != "30001" else "30002")
    assert result.returncode == 1, result.stdout + result.stderr
    assert f"port {port} is in use or unavailable:" in result.stdout


@pytest.mark.parametrize("ports", [("0", "30001"), ("30001", "30001"), ("oops", "30001"), ("30000", "65536")])
def test_invalid_ports_fail_before_device_discovery(ports):
    result = port_guard(*ports)
    assert result.returncode == 1 and "ports refused:" in result.stdout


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


def test_smoke_plan_audits_engram_and_enforces_the_actual_head_budget(tmp_path, capsys):
    checkpoint = write_synthetic(tmp_path / "syn4", layers=4, experts=8, seed=0)
    record = tmp_path / "plan.json"
    assert run_preflight.main(["--smoke-checkpoint", str(checkpoint), "--record", str(record)]) == 0
    lines = capsys.readouterr().out
    assert "smoke full-plan Engram audit: MPK wiring: Engram refused:" in lines
    assert "smoke head plan PASS (5 ops; no Engram lookups; all weights mapped)" in lines
    saved = json.loads(record.read_text())
    assert saved["device_weight_bytes"] == 2647664640
    assert saved["head_plan"]["engram_layer_ids"] == []
    assert run_preflight.main(["--smoke-checkpoint", str(checkpoint), "--budget-gb", "1"]) == 1
    assert "REFUSED: planned smoke weights 2.648 GB exceed the 1 GB budget" in capsys.readouterr().out
    for budget in ("nan", "inf", "0", "-1"):
        assert run_preflight.main(["--smoke-checkpoint", str(checkpoint), "--budget-gb", budget]) == 1
        assert "budget must be finite and positive" in capsys.readouterr().out


def test_header_audit_does_not_import_torch_or_native_runtime(tmp_path):
    # Import evidence comes from a fresh process, not monkeypatched modules or device properties.
    checkpoint = write_synthetic(tmp_path / "syn4", layers=4, experts=8, seed=0)
    code = """
import sys
from pathlib import Path
from superinfer.mpk.adapters.mirage.run_preflight import smoke_plan
assert smoke_plan(Path(sys.argv[1]), 66) == 0
assert 'torch' not in sys.modules
assert not any(name.startswith('superinfer.mpk.adapters.mirage.runtime') for name in sys.modules)
"""
    subprocess.run([sys.executable, "-c", code, str(checkpoint)], cwd=ROOT, check=True, timeout=30)
