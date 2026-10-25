"""The comparison and report CLIs consume artifacts emitted by the run CLI."""

import pytest

pytestmark = pytest.mark.portable  # CR-MPKRT-2: needs no device runtime adapter


def test_compare_cli_verdicts_and_refusals(lab_cli, experiment_run, tmp_path):
    _, baseline = experiment_run()
    _, candidate = experiment_run()
    result = lab_cli("compare", baseline, candidate)
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"baseline  {baseline}" in result.stdout
    assert f"candidate {candidate}" in result.stdout
    assert "| rule | metric | better | baseline | candidate |" in result.stdout
    assert "**inconclusive**" in result.stdout
    for metric in ("ttft_ms", "itl_p50_ms", "itl_p95_ms", "accepted_tok_s"):
        assert metric in result.stdout

    # A narrower synthetic role configuration produces a slower comparable run.
    _, slower = experiment_run(roles_under_test=["attention"])
    regression = lab_cli("compare", baseline, slower)
    assert regression.returncode == 1, regression.stdout + regression.stderr
    assert f"candidate {slower}" in regression.stdout
    assert "**worse**" in regression.stdout
    _, candidate = experiment_run("m2_attention")
    cases = (
        ((baseline, candidate), "baseline is 's3_serve'"),
        ((baseline,), "at least one more"),
        ((baseline, tmp_path / "missing"), "not a run directory"),
    )
    for arguments, reason in cases:
        result = lab_cli("compare", *arguments)
        context = f"{reason}: {result.stdout}{result.stderr}"
        assert result.returncode == 3, context
        assert result.stdout.startswith("REFUSED:"), context
        assert reason in result.stdout, context


def test_report_cli_metrics_and_missing_artifacts(lab_cli, experiment_run, tmp_path):
    _, directory = experiment_run()
    result = lab_cli("report", directory)
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.startswith("### S3 — s3_serve")
    assert "**SYNTHETIC**" in result.stdout
    assert "median ttft_ms | median itl_p50_ms | median itl_p95_ms | median accepted_tok_s | max peak HBM GB" in result.stdout
    assert str(directory / "summary.json") in result.stdout
    row = next(line for line in result.stdout.splitlines() if line.startswith("| `server` |"))
    values = [float(cell.strip()) for cell in row.split("|")[3:-1]]
    ttft, p50, p95, tokens_per_second, peak_hbm = values
    assert ttft > 0 and p95 >= p50 > 0 and tokens_per_second > 0 and peak_hbm > 0
    result = lab_cli("report", tmp_path / "missing")
    assert result.returncode == 3
    assert result.stdout.startswith("REFUSED:")
    assert "not a run directory" in result.stdout
