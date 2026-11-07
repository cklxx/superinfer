# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the sweep driver: plan validation, param files, verdicts, the knee."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "sweep"))
import run_plan  # noqa: E402

PLAN = Path(__file__).resolve().parents[2] / "tools" / "sweep" / "plan.json"


def test_the_shipped_plan_has_eighteen_cells_and_validates():
    plan = run_plan.load_plan(PLAN)
    assert len(plan["bench"]) == 18
    assert {c["max_concurrency"] for c in plan["bench"]} == {1, 2, 4, 8, 16, 32}
    assert {c["random_input_len"] for c in plan["bench"]} == {1024, 10240, 75776}


def test_a_cell_missing_concurrency_is_rejected(tmp_path):
    plan = json.loads(PLAN.read_text())
    del plan["bench"][0]["max_concurrency"]
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    with pytest.raises(SystemExit, match="misses max_concurrency"):
        run_plan.load_plan(path)


def test_bench_params_carry_common_flags_and_a_unique_result_file(tmp_path):
    plan = run_plan.load_plan(PLAN)
    rows = run_plan.bench_params(plan, tmp_path)
    assert len(rows) == 18
    assert all(row["metric_percentiles"] == "50,90,95,99" for row in rows)
    assert len({row["result_filename"] for row in rows}) == 18
    assert rows[0]["result_dir"] == str(tmp_path / "bench")


def test_sweep_command_uses_one_server_and_our_param_files(tmp_path):
    plan = run_plan.load_plan(PLAN)
    cmd = run_plan.sweep_command(plan, tmp_path, tmp_path / "s.json", tmp_path / "b.json")
    joined = " ".join(cmd)
    assert cmd[:4] == ["vllm", "bench", "sweep", "serve"]
    assert "--serve-params" in cmd and "--bench-params" in cmd
    assert "--experiment-name" in cmd
    assert joined.count("vllm serve") == 1
    assert "{model}" not in joined  # the model arrives through the parameter file


def test_a_percentile_is_read_from_vllms_pair_list():
    assert run_plan._percentile([[50.0, 30.2], [95.0, 88.1]], 95) == 88.1
    assert run_plan._percentile([[50.0, 30.2]], 95) is None
    assert run_plan._percentile(None, 50) is None


def test_verdict_lines_carry_the_file_as_provenance(tmp_path):
    cells = {
        "1K-c8": {
            "ttft_p50_ms": 30.2, "ttft_p95_ms": 88.1, "itl_p50_ms": 3.17,
            "tput": 452.0, "completed": 80, "file": "1K-c8.json",
        },
        "1K-c1": {
            "ttft_p50_ms": 30.4, "ttft_p95_ms": None, "itl_p50_ms": 3.2,
            "tput": 120.0, "completed": 80, "file": "1K-c1.json",
        },
    }
    lines = run_plan.verdict_lines(cells)
    assert len(lines) == 2
    assert "ttft_p95=88.10ms" in lines[1]
    assert "ttft_p95=n/a" in lines[0]  # a missing percentile must not print a fake number
    assert all("MEASURED(" in line for line in lines)


def test_the_knee_is_the_cell_with_the_highest_throughput():
    cells = {
        "a": {"tput": 120.0, "file": "a.json"},
        "b": {"tput": 452.0, "file": "b.json"},
        "c": {"tput": 388.0, "file": "c.json"},
    }
    assert run_plan.summary_row(cells) == "SWEEP-KNEE: cell=b tput=452.00tok/s MEASURED(b.json)"
    assert "FAIL" in run_plan.summary_row({"a": {"file": "a.json"}})
