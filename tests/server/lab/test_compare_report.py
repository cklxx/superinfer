from __future__ import annotations

import io
import json
import subprocess
import sys

import pytest

from lab import compare, report
from lab import run as runner
from lab import backends
from lab.backends import FakeBackend
from lab.config import REPO, load, resolve_kernels

from ._support import clean_git, profile_options, shipped, write_config


def _dry(tmp_path, path, backend=None):
    return runner.run_experiment(load(path), backend or FakeBackend(), tmp_path / "runs", git=clean_git)[0]


SM100 = {"platform": "sm100", "precision": {}, "roles_under_test": ["attention"]}


def _sm100_attention(tmp_path):
    """SM100's default attention option (probed) and its in-tree fallback, from the profile."""
    options = profile_options(load(write_config(tmp_path, "m2_attention", **SM100)), "attention")
    assert options[0].probe is not None
    return options[0].kernel, next(o.kernel for o in options if o.probe is None)


@pytest.fixture
def sm100_runs(tmp_path):
    """Same experiment on SM100: default attention vs an override to its fallback, attention under test."""
    _, fallback_kernel = _sm100_attention(tmp_path)
    base = _dry(tmp_path, write_config(tmp_path, "m2_attention", **SM100))
    fallback = _dry(tmp_path, write_config(tmp_path, "m2_attention", **SM100, kernel_overrides={"attention": fallback_kernel}))
    return base, fallback


def test_override_to_the_fallback_is_worse_on_latency(sm100_runs, tmp_path):
    base, fallback = sm100_runs
    [block] = compare.compare_runs([base, fallback])
    default_kernel, fallback_kernel = _sm100_attention(tmp_path)
    assert block["kernel_changes"] == [f"attention: {default_kernel} -> {fallback_kernel}"]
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
    a, b = _dry(tmp_path, shipped("m1_gemm")), _dry(tmp_path, shipped("m1_gemm"))
    [block] = compare.compare_runs([a, b])
    assert {r["verdict"] for r in block["rows"]} == {"inconclusive"} and block["notes"] == []


def test_every_candidate_is_paired(tmp_path):
    """M7 times two candidates per point; both are compared, neither overwrites the other."""
    m7 = shipped("m7_low_m")
    [block] = compare.compare_runs([_dry(tmp_path, m7), _dry(tmp_path, m7)])
    experiment = load(m7)
    assert {r["pairs"] for r in block["rows"]} == {len(experiment.points()) * len(experiment.seeds) * len(backends._M7_CANDIDATES)}


def test_compare_refuses_mismatched_inputs(tmp_path):
    m1 = _dry(tmp_path, shipped("m1_gemm"))
    m3 = _dry(tmp_path, shipped("m3_indexer"))
    for argv, message in (([str(m1), str(m3)], "baseline is 'm1_gemm'"), ([str(m1)], "at least one more"),
                          ([str(m1), str(tmp_path)], "not a run directory")):
        out = io.StringIO()
        assert compare.main(argv, stdout=out) == 3 and message in out.getvalue()


def test_aborted_runs_are_flagged_in_the_comparison(tmp_path):
    a = _dry(tmp_path, shipped("m1_gemm"))
    b = _dry(tmp_path, shipped("m1_gemm"), FakeBackend(nan_at=frozenset({5})))
    [block] = compare.compare_runs([a, b])
    assert any(n.startswith("candidate aborted: non-finite") for n in block["notes"])
    gated = next(r for r in load(shipped("m1_gemm")).rules if r.threshold is not None)
    assert {r["rule"]: r["verdict"] for r in block["rows"]}[gated.name] == "worse"


def test_report_renders_a_markdown_block(tmp_path):
    experiment = load(shipped("m7_low_m"))
    run_dir = _dry(tmp_path, experiment.path)
    out = io.StringIO()
    assert report.main([str(run_dir)], stdout=out) == 0
    text = out.getvalue()
    assert text.startswith(f"### {experiment.experiment_id} — {experiment.name}")
    assert "**SYNTHETIC**" in text
    for role in experiment.roles_under_test:
        assert f"| {role} | `{resolve_kernels(experiment)[role].kernel}` |" in text
    assert all(f"| {r.name} — {r.aggregate}({r.metric}) |" in text for r in experiment.rules) and "PASS" in text
    per_candidate = len(experiment.points()) * len(experiment.seeds)
    assert all(f"`{c}` | {per_candidate} |" in text for c in backends._M7_CANDIDATES)
    assert str(run_dir / "summary.json") in text
    assert report.main([str(tmp_path)], stdout=io.StringIO()) == 3


def test_report_of_a_serve_run_shows_the_four_numbers(tmp_path):
    run_dir = _dry(tmp_path, shipped("s3_serve"))
    summary = json.loads((run_dir / "summary.json").read_text())
    records = [json.loads(line) for line in (run_dir / "records.jsonl").read_text().splitlines()]
    text = report.render(run_dir, summary, records)
    assert "median ttft_ms | median itl_p50_ms | median itl_p95_ms | median accepted_tok_s" in text


def test_compare_and_report_scripts_run(tmp_path):
    a, b = _dry(tmp_path, shipped("m1_gemm")), _dry(tmp_path, shipped("m1_gemm"))
    for script, args in (("compare.py", [str(a), str(b)]), ("report.py", [str(a)])):
        proc = subprocess.run([sys.executable, str(REPO / "lab" / script), *args], cwd=tmp_path,
                              capture_output=True, text=True, timeout=120)
        assert proc.returncode == 0, proc.stderr
