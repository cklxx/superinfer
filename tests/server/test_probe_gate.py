"""scripts/probe_gate.py: the on-node gate over the probe rows the real V4.1 checkpoint needs on SM90."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parents[2]
MODEL = ROOT / "tests/server/models/checkpoints/deepseek_v4_1"
REQUIRED = ("deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous", "tile_kernels.mhc", "deep_gemm.fp8_fp4_mqa_logits",
            "deep_gemm.fp8_fp4_paged_mqa_logits", "deep_gemm.fp8_einsum", "deep_ep.EPBuffer")


def run(tmp_path: Path, statuses: dict[str, str]) -> subprocess.CompletedProcess[str]:
    rows = tmp_path / "probe.jsonl"
    rows.write_text("".join(json.dumps({"model_family": "deepseek_v4_1", "kernel": k, "status": s}) + "\n"
                            for k, s in statuses.items()))
    return subprocess.run([sys.executable, str(ROOT / "scripts/probe_gate.py"), "--model", str(MODEL),
                           "--probe-jsonl", str(rows)], capture_output=True, text=True, timeout=60)


def test_all_required_rows_ok_passes(tmp_path):
    result = run(tmp_path, dict.fromkeys(REQUIRED, "ok"))
    assert result.returncode == 0, result.stdout
    assert result.stdout.splitlines()[-1] == "PROBE-GATE: PASS — 12 pass, 0 warn, 0 fail"


def test_missing_fp8_moe_kernel_fails_and_paged_index_falls_back(tmp_path):
    statuses = dict.fromkeys(REQUIRED, "ok") | {"deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous": "not_built",
                                                  "deep_gemm.fp8_fp4_paged_mqa_logits": "unsupported_arch"}
    result = run(tmp_path, statuses)
    assert result.returncode == 1
    assert "FAIL moe: m_grouped_fp8_fp4_gemm_nt_contiguous is not_built and no usable fallback" in result.stdout
    assert "WARN decode_index: fp8_fp4_paged_mqa_logits is unsupported_arch; running on fallback" in result.stdout
    assert result.stdout.splitlines()[-1] == "PROBE-GATE: FAIL — 10 pass, 1 warn, 1 fail"


def test_ep_needs_deepep(tmp_path):
    result = run(tmp_path, dict.fromkeys(REQUIRED[:-1], "ok"))
    assert "FAIL expert_parallel: deep_ep.EPBuffer (missing) for --ep 8" in result.stdout
