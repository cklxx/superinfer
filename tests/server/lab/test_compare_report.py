from __future__ import annotations

import io
import json
import subprocess
import sys

import pytest

from lab import compare, report
from lab import run as runner
from lab.backends import FakeBackend
from lab.config import REPO, load

from ._support import SHIPPED, clean_git, write_config


def _dry(tmp_path, path, backend=None):
    return runner.run_experiment(load(path), backend or FakeBackend(), tmp_path / "runs", git=clean_git)[0]


@pytest.fixture
def sm100_runs(tmp_path):
    """Same experiment on SM100: default attention (fused) vs an override to flash_mla, attention under test."""
    common = {"platform": "sm100", "precision": {}, "roles_under_test": ["attention"]}
    base = _dry(tmp_path, write_config(tmp_path, "m2_attention", **common))
    fallback = _dry(tmp_path, write_config(tmp_path, "m2_attention", **common, kernel_overrides={"attention": "torch_sparse_attention"}))
    return base, fallback


def test_override_to_the_fallback_is_worse_on_latency(sm100_runs):
    base, fallback = sm100_runs
    [block] = compare.compare_runs([base, fallback])
    assert block["kernel_changes"] == ["attention: fused_norm_rope_attn_rope_cast -> torch_sparse_attention"]
    assert "config differs from the baseline's" in block["notes"]
    verdicts = {r["rule"]: r["verdict"] for r in block["rows"]}
    assert verdicts == {"attention_correct": "inconclusive", "attention_chain_latency": "worse"}
    [reverse] = compare.compare_runs([fallback, base])
    assert {r["rule"]: r["verdict"] for r in reverse["rows"]}["attention_chain_latency"] == "better"


def test_compare_cli_prints_a_verdict_per_rule(sm100_runs):
    base, fallback = sm100_runs
    out = io.StringIO()
    assert compare.main([str(base), str(fallback), str(base)], stdout=out) == 1  # one rule is worse
    text = out.getvalue()
    assert text.count("| rule | metric |") == 2  # one table per candidate run
    assert "**worse**" in text and "**inconclusive**" in text
    for line in text.splitlines():
        if line.startswith("| attention"):
            assert line.count("|") == 10  # no stray pipes inside cells


def test_identical_runs_are_inconclusive(tmp_path):
    a, b = _dry(tmp_path, SHIPPED[0]), _dry(tmp_path, SHIPPED[0])
    [block] = compare.compare_runs([a, b])
    assert {r["verdict"] for r in block["rows"]} == {"inconclusive"} and block["notes"] == []


def test_every_candidate_is_paired(tmp_path):
    """M7 times two candidates per point; both are compared, neither overwrites the other."""
    m7 = next(p for p in SHIPPED if p.stem == "m7_low_m")
    [block] = compare.compare_runs([_dry(tmp_path, m7), _dry(tmp_path, m7)])
    assert {r["pairs"] for r in block["rows"]} == {70}


def test_compare_refuses_mismatched_inputs(tmp_path):
    m1 = _dry(tmp_path, next(p for p in SHIPPED if p.stem == "m1_gemm"))
    m3 = _dry(tmp_path, next(p for p in SHIPPED if p.stem == "m3_indexer"))
    for argv, message in (([str(m1), str(m3)], "baseline is 'm1_gemm'"), ([str(m1)], "at least one more"),
                          ([str(m1), str(tmp_path)], "not a run directory")):
        out = io.StringIO()
        assert compare.main(argv, stdout=out) == 3 and message in out.getvalue()


def test_aborted_runs_are_flagged_in_the_comparison(tmp_path):
    a = _dry(tmp_path, SHIPPED[0])
    b = _dry(tmp_path, SHIPPED[0], FakeBackend(nan_at=frozenset({5})))
    [block] = compare.compare_runs([a, b])
    assert any(n.startswith("candidate aborted: non-finite") for n in block["notes"])
    assert {r["rule"]: r["verdict"] for r in block["rows"]}["fp8_gemm_correct"] == "worse"


def test_report_renders_a_markdown_block(tmp_path):
    run_dir = _dry(tmp_path, next(p for p in SHIPPED if p.stem == "m7_low_m"))
    out = io.StringIO()
    assert report.main([str(run_dir)], stdout=out) == 0
    text = out.getvalue()
    assert text.startswith("### M7 — m7_low_m")
    assert "**SYNTHETIC**" in text and "| absorb_einsum | `fp8_einsum_bf16_out` | yes | yes |" in text
    assert "| low_m_accuracy — max(rms_rel_err) |" in text and "PASS" in text
    assert "`deep_gemm.bf16_gemm_nt` | 35 |" in text and "`torch.matmul bf16 (cuBLASLt)` | 35 |" in text
    assert str(run_dir / "summary.json") in text
    assert report.main([str(tmp_path)], stdout=io.StringIO()) == 3


def test_report_of_a_serve_run_shows_the_four_numbers(tmp_path):
    run_dir = _dry(tmp_path, next(p for p in SHIPPED if p.stem == "s3_serve"))
    summary = json.loads((run_dir / "summary.json").read_text())
    records = [json.loads(line) for line in (run_dir / "records.jsonl").read_text().splitlines()]
    text = report.render(run_dir, summary, records)
    assert "median ttft_ms | median itl_p50_ms | median itl_p95_ms | median accepted_tok_s" in text


def test_compare_and_report_scripts_run(tmp_path):
    a, b = _dry(tmp_path, SHIPPED[0]), _dry(tmp_path, SHIPPED[0])
    for script, args in (("compare.py", [str(a), str(b)]), ("report.py", [str(a)])):
        proc = subprocess.run([sys.executable, str(REPO / "lab" / script), *args], cwd=tmp_path,
                              capture_output=True, text=True, timeout=120)
        assert proc.returncode == 0, proc.stderr
