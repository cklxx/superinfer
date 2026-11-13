# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deliverable A must report what was measured, and nothing more."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
RENDERER = ROOT / "tools/sweep/render_deliverable_a.py"


def _load():
    spec = importlib.util.spec_from_file_location("render_deliverable_a", RENDERER)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


load_cells = _load().load_cells
render = _load().render

BASE = {
    "schema_version": 1,
    "run_id": "aa-session-1",
    "config": "dspark-tp4-overlay@abc1234",
    "model": "deepseek-ai/DeepSeek-V4.1-Flash",
    "model_revision": "314113f",
    "plan_hash": "ph",
    "serving_hash": "sh",
    "sampling_profile": "aa",
    "runs": 1,
    "requests": [],
}


def write_cell(root: Path, workload: str, c: int, **over: object) -> None:
    record = {
        **BASE,
        "workload": workload,
        "concurrency": c,
        "cell": f"aa-{workload}-c{c}",
        "headline": True,
        "num_prompts": 10,
        "wall_clock_s": 100.0,
        "output_tokens_total": 40000,
        "speed_p50": 40.0,
        "speed_mean": 39.0,
        "aggregate_throughput": 400.0,
        "endpoint_failures": 0,
        "client_failures": 0,
    }
    record.update(over)
    path = root / "cells" / f"aa-{workload}-c{c}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record))


def test_cells_are_ordered_by_input_length_then_concurrency(tmp_path):
    for workload, c in (("10k", 10), ("1k", 1), ("10k", 1), ("1k", 10)):
        write_cell(tmp_path, workload, c)
    rows = [c["cell"] for c in load_cells(tmp_path)]
    assert rows == ["aa-1k-c1", "aa-1k-c10", "aa-10k-c1", "aa-10k-c10"]


def test_an_unmeasured_input_length_is_named_not_zero(tmp_path):
    write_cell(tmp_path, "1k", 1)
    text = render(load_cells(tmp_path), None)
    assert "Input lengths not measured in this run: 100k, 10k" in text
    assert "| 100k |" not in text


def test_errors_are_summed_from_both_failure_kinds(tmp_path):
    write_cell(tmp_path, "1k", 1, endpoint_failures=2, client_failures=3)
    text = render(load_cells(tmp_path), None)
    assert "| 5 |" in text
    assert "5 errors across all requests" in text


def test_the_sample_size_and_one_run_caveat_are_stated(tmp_path):
    # A 10-prompt cell is a thin sample; the report must say so rather than
    # letting the number read like an AA-published figure.
    write_cell(tmp_path, "1k", 1, num_prompts=10)
    text = render(load_cells(tmp_path), None)
    assert "Sample size per cell: [10] prompts" in text
    assert "this is one run" in text
    assert "not as an AA-published figure" in text


def test_the_report_does_not_claim_hardware_it_cannot_know(tmp_path):
    # The records name the config, not the host: the first desktop dry run
    # rendered a header that said "pinned stack on 4xH200 SXM".
    write_cell(tmp_path, "1k", 1, config="desktop-dryrun-stock@51d2a8559")
    text = render(load_cells(tmp_path), None)
    assert "4xH200" not in text
    assert "desktop-dryrun-stock@51d2a8559" in text
    assert "Cold start is excluded" in text


def test_a_missing_cells_directory_fails_loudly(tmp_path):
    with pytest.raises(SystemExit):
        load_cells(tmp_path)
