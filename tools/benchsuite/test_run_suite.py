# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the task-suite runner: scoring, aggregation, pricing honesty, missing data."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

RUNNER = Path(__file__).resolve().parents[2] / "tools/benchsuite/run_suite.py"
_spec = importlib.util.spec_from_file_location("run_suite", RUNNER)
rs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rs)


# ---------------------------------------------------------------- scoring
def test_exact_match_ignores_case_and_padding_and_accepts_a_list():
    assert rs.score_exact_match("  Paris\n", "paris")
    assert rs.score_exact_match("Paris", ["london", "Paris"])
    assert not rs.score_exact_match("Paris, France", "Paris")


def test_numeric_uses_the_last_number_and_the_reference_precision():
    assert rs.score_numeric("so the answer is 42", 42)
    assert rs.score_numeric("roughly 3.14159, so 3.14", "3.14")
    assert not rs.score_numeric("no number here", 42)
    assert not rs.score_numeric("answer 43", 42)


def test_state_match_allows_extra_keys_but_requires_each_expected_one():
    assert rs.score_state_match('{"a": 1, "b": 2}', {"a": 1})
    assert not rs.score_state_match('{"a": 2}', {"a": 1})
    assert not rs.score_state_match("not json", {"a": 1})


def test_a_scorer_that_is_not_implemented_fails_loudly():
    with pytest.raises(KeyError):
        rs.SCORERS["does-not-exist"]()


# ---------------------------------------------------------------- aggregation
def _row(workload, passed, wall, tin=100, tout=50, status="VALID"):
    return {"workload": workload, "status": status, "passed": passed,
            "wall_s": wall, "tokens_in": tin, "tokens_out": tout}


def test_aggregate_reports_accuracy_time_cost_and_counts_invalid_as_not_passed():
    rows = [
        _row("math", True, 1.0), _row("math", False, 3.0),
        _row("math", True, 2.0, status="INVALID"),
    ]
    summary = rs.aggregate(rows, price_in=3.0, price_out=15.0, repeats=1)
    row = summary["rows"][0]
    assert row["valid"] == 2
    assert row["accuracy"] == 0.5           # the INVALID task neither passes nor enters the denominator
    assert row["time_per_task_s"] == 2.0    # median of the two valid walls
    expected = ((100 * 3 + 50 * 15) / 1e6) * 2 / 2
    assert row["cost_per_task_usd"] == round(expected, 6)


def test_without_a_price_cost_is_none_rather_than_a_plausible_rate():
    summary = rs.aggregate([_row("math", True, 1.0)], price_in=0.0, price_out=0.0, repeats=1)
    assert summary["rows"][0]["cost_per_task_usd"] is None
    assert "UNPRICED" in "\n".join(rs.verdict_lines(summary))


def test_a_workload_with_no_valid_task_prints_not_run_not_zero_accuracy():
    summary = rs.aggregate([_row("tool-use", False, 0.0, status="INVALID")], 0, 0, 1)
    line = rs.verdict_lines(summary)[0]
    assert "NOT-RUN" in line and "accuracy" not in line


def test_verdict_line_carries_provenance_and_the_valid_counts():
    summary = rs.aggregate([_row("math", True, 1.5), _row("math", False, 2.5)], 1.0, 1.0, 3)
    line = rs.verdict_lines(summary)[0]
    assert "accuracy=0.5000" in line and "valid=2/2" in line and "MEASURED(" in line


# ---------------------------------------------------------------- suite definition
def test_the_shipped_suite_has_four_workloads_each_with_a_scorer_and_a_check():
    suite = json.loads((RUNNER.parent / "suite.json").read_text())
    names = [w["name"] for w in suite["workloads"]]
    assert names == ["code-edit", "repo-qa", "tool-use", "math"]
    for workload in suite["workloads"]:
        assert workload["scorer"] in set(rs.SCORERS) | {"test-pass"}
        assert "check" in workload["fields"]
        assert workload["kind"] in ("single-turn", "multi-step")


def test_a_missing_dataset_yields_no_tasks_so_the_runner_says_not_run(tmp_path):
    workload = {"name": "math", "dataset": "data/nope.jsonl", "tasks": 5}
    assert rs.load_workload(workload, tmp_path) == []
