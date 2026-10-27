"""The run CLI publishes synthetic measurement artifacts."""

import json
import math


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
