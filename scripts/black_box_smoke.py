"""Run a fixed load through the lab CLI and print its four metric families.

All measurements are SYNTHETIC. They exercise the config -> run -> artifact
boundary without making GPU performance claims.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("ttft_ms", "itl_p50_ms", "itl_p95_ms", "accepted_tok_s", "peak_hbm_bytes")
# Expectations for these fixed synthetic loads, not a device performance SLA.
BOUNDS = ((20, 60), (0.5, 10), (0.5, 12), (100, 1500), (0, 119.8e9))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=("serve", "short", "speculation"))
    args = parser.parse_args()
    input_length, output_length = (128, 32) if args.scenario == "short" else (2048, 256)
    drafts = (0, 1, 3, 5) if args.scenario == "speculation" else (None,)
    repetitions = 10 if args.scenario == "speculation" else 5
    expected = Counter(
        (1, input_length, output_length, draft, 0, repetition)
        for draft in drafts for repetition in range(repetitions)
    )
    config = ROOT / "lab/configs" / ("m-spec.yaml" if args.scenario == "speculation" else "s3_serve.yaml")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "", "ROCR_VISIBLE_DEVICES": ""}
    with tempfile.TemporaryDirectory(prefix="bbtests-smoke-") as temporary:
        work = Path(temporary)
        if args.scenario == "short":
            data = yaml.safe_load(config.read_text())
            data.update(name="black_box_short", experiment="BB-SHORT")
            data["sweep"] = {"batch_sizes": [1], "input_lengths": [128], "output_lengths": [32]}
            config = work / "short.yaml"
            config.write_text(yaml.safe_dump(data))
        result = subprocess.run(
            [sys.executable, "lab/run.py", str(config), "--dry-run", "--allow-dirty", "--out", str(work / "runs")],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=60,
        )
        if result.returncode:
            print(result.stdout + result.stderr, file=sys.stderr)
            return result.returncode
        summaries = list((work / "runs").glob("*/summary.json"))
        if len(summaries) != 1:
            raise ValueError("smoke must produce exactly one run artifact")
        summary_path = summaries[0]
        summary = json.loads(summary_path.read_text())
        if not summary["synthetic"] or summary["status"] != "complete" or summary["errors"]:
            raise ValueError("expected a complete synthetic run without errors")
        rows = [json.loads(line) for line in summary_path.with_name("records.jsonl").read_text().splitlines()]
        if len(rows) != expected.total() or any(
            summary[key] != expected.total() for key in ("records", "measurements", "measurements_planned")
        ):
            raise ValueError("measurement count does not match the fixed load")
        observed = Counter(
            (row["point"]["batch"], row["point"]["input_len"], row["point"]["output_len"],
             row["point"].get("draft"), row["seed"], row["repetition"])
            for row in rows
        )
        if observed != expected:
            raise ValueError("measurement identities do not match the fixed load")
        groups = defaultdict(list)
        for row in rows:
            if row["status"] != "ok" or not row["synthetic"]:
                raise ValueError("expected successful synthetic measurements")
            for key, (lower, upper) in zip(METRICS, BOUNDS, strict=True):
                value = row[key]
                if not isinstance(value, (int, float)) or not math.isfinite(value) or not lower < value < upper:
                    raise ValueError(f"{key}: expected {lower} < value < {upper}, got {value!r}")
            if row["itl_p95_ms"] < row["itl_p50_ms"]:
                raise ValueError("inter-token p95 must be at least p50")
            groups[row["point"].get("draft", 0)].append(row)
        for draft, measurements in sorted(groups.items()):
            values = {key: round(statistics.median(row[key] for row in measurements), 4) for key in METRICS[:-1]}
            values["peak_hbm_bytes"] = max(row["peak_hbm_bytes"] for row in measurements)
            print(json.dumps({"scenario": args.scenario, "synthetic": True, "draft_tokens": draft,
                              "measurements": len(measurements), **values, "expectation": "PASS"}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
