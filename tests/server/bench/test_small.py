"""bench/small/: every op's torch impl matches its fp32 reference on CPU, and run_all writes the artifacts.

The CUDA timings and the Triton impls are exercised by `bench/small/run_all.py --device cuda`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

SMALL = Path(__file__).resolve().parents[3] / "bench" / "small"
sys.path.insert(0, str(SMALL))

import run_all  # noqa: E402

EXPECTED = {"causal_conv1d", "group_quant", "kpool_compress", "kv_insert", "rmsnorm", "rope_fp8", "situ_and_mul",
            "topk"}


def test_every_op_is_discovered_with_a_torch_impl_and_a_tolerance():
    ops = run_all.discover()
    assert {op.name for op in ops} == EXPECTED
    for op in ops:
        assert "torch" in op.impls and op.shapes and op.tol >= 0


def test_run_all_on_cpu_checks_every_shape_and_writes_json(tmp_path):
    assert run_all.main(["--device", "cpu", "--iters", "1", "--rounds", "1", "--out", str(tmp_path)]) == 0
    summary = json.loads((tmp_path / "all.json").read_text())
    assert set(summary["ops"]) == EXPECTED
    assert summary["device"]["device"] == "cpu"
    assert all(r["ok"] and r["impl"] == "torch" for r in summary["rows"])
    shapes = {op.name: len(op.shapes) for op in run_all.discover()}
    assert len(summary["rows"]) == sum(shapes.values())
    for name in EXPECTED:
        assert json.loads((tmp_path / f"{name}.json").read_text())["op"] == name
