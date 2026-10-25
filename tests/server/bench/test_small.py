"""bench/small/: every op's torch impl matches its fp32 reference on CPU, and run_all writes the artifacts.

Runs in a subprocess so torch never enters this process (tests/server/adapter asserts it is absent).
The CUDA timings and the Triton impls are exercised by `bench/small/run_all.py --device cuda`.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
EXPECTED = {"causal_conv1d", "fused_norm_quant", "fused_rope_cast", "fused_topk_remap", "group_quant", "kpool_compress",
            "kv_insert", "rmsnorm", "rope_fp8", "situ_and_mul", "topk"}


@pytest.mark.skipif(importlib.util.find_spec("torch") is None or importlib.util.find_spec("triton") is None,
                    reason="bench/small needs torch and triton")
def test_run_all_on_cpu_checks_every_shape_and_writes_json(tmp_path):
    run = subprocess.run([sys.executable, "bench/small/run_all.py", "--device", "cpu", "--iters", "1",
                          "--rounds", "1", "--out", str(tmp_path)], cwd=ROOT, capture_output=True, text=True,
                         timeout=300)
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
    summary = json.loads((tmp_path / "all.json").read_text())
    assert set(summary["ops"]) == EXPECTED
    assert summary["device"]["device"] == "cpu"
    assert summary["rows"] and all(r["ok"] and r["impl"] == "torch" for r in summary["rows"])
    for name in EXPECTED:
        per_op = json.loads((tmp_path / f"{name}.json").read_text())
        assert per_op["op"] == name and per_op["rows"] == [r for r in summary["rows"] if r["op"] == name]
