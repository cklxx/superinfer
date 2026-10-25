"""The run CLI publishes synthetic measurement artifacts or an explicit refusal."""

import io
import json
import math
from pathlib import Path

import yaml

from lab import run


ROOT = Path(__file__).resolve().parents[3]
CONFIGS = ROOT / "lab" / "configs"


def test_run_cli_publishes_measurements(experiment_run):
    result, directory = experiment_run()
    assert "RUN s3_serve (S3)" in result.stdout
    assert "SYNTHETIC" in result.stdout and "COMPLETE" in result.stdout
    assert str(directory / "records.jsonl") in result.stdout
    summary = json.loads((directory / "summary.json").read_text())
    assert summary["status"] == "complete" and summary["synthetic"] is True
    records = [json.loads(line) for line in (directory / "records.jsonl").read_text().splitlines()]
    assert records
    for record in records:
        assert record["status"] == "ok"
        for metric in ("ttft_ms", "itl_p50_ms", "itl_p95_ms", "accepted_tok_s", "peak_hbm_bytes"):
            assert math.isfinite(record[metric]) and record[metric] > 0
        assert record["itl_p95_ms"] >= record["itl_p50_ms"]


def test_run_cli_reports_refusals_failed_rules_and_aborts(tmp_path, monkeypatch):
    # Git is the only substituted collaborator; native-protocol refusal needs no device.
    monkeypatch.setattr(run, "git_state", lambda: ("0" * 40, ["?? uncommitted-input"]))
    invalid = tmp_path / "invalid.yaml"
    invalid.write_text("kind: unsupported\n")
    cases = (
        ([str(invalid), "--dry-run", "--allow-dirty"], "expected kernel or serve"),
        ([str(CONFIGS / "s3_serve.yaml"), "--dry-run"], "git tree is dirty"),
        ([str(CONFIGS / "s3_serve.yaml"), "--allow-dirty"], "needs --url"),
        ([str(CONFIGS / "m_precision.yaml"), "--allow-dirty"], "native measurement backend"),
    )
    output = tmp_path / "runs"
    for arguments, reason in cases:
        stdout = io.StringIO()
        assert run.main([*arguments, "--out", str(output)], stdout=stdout) == 3
        assert stdout.getvalue().startswith("REFUSED:") and reason in stdout.getvalue()
    assert not output.exists()

    for outcome, expected_code in (("failed", 1), ("aborted", 2)):
        data = yaml.safe_load((CONFIGS / "s3_serve.yaml").read_text())
        if outcome == "failed":
            data["decision_rules"][0]["threshold"] = 1
        else:
            data["abort"]["max_peak_hbm_gb"] = 1
        config = tmp_path / f"{outcome}.yaml"
        config.write_text(yaml.safe_dump(data))
        destination = tmp_path / outcome
        stdout = io.StringIO()
        assert run.main([str(config), "--dry-run", "--allow-dirty", "--out", str(destination)],
                        stdout=stdout) == expected_code
        summary_path, = destination.glob("*/summary.json")
        summary = json.loads(summary_path.read_text())
        if outcome == "failed":
            assert summary["status"] == "complete"
            assert any(rule["status"] == "FAIL" for rule in summary["evaluations"])
            assert "FAIL" in stdout.getvalue()
        else:
            assert summary["status"] == "aborted" and "peak HBM" in summary["abort_reason"]
            assert "ABORTED" in stdout.getvalue()
