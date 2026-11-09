# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Black-box checks for the AA workload sweep driver, all on CPU.

The contract under test: the plan yields one cell per (runnable AA workload,
concurrency), the AA metrics come from the per-request arrays rather than the summary
fields, and anything that does not reproduce an AA workload prints NOT-AA with a reason
instead of a number.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import run_plan as rp

PLAN = Path(__file__).with_name("plan.json")
DRIVER = Path(__file__).with_name("run_plan.py")


@pytest.fixture(scope="module")
def plan() -> dict:
    return rp.load_plan(PLAN)


def make_result(
    *,
    ttft: float | list[float],
    tokens: int | list[int],
    itl: float | list[float],
    input_tokens: int | list[int] = 1000,
    name: str = "aa-1k-c1",
) -> dict:
    ttfts = [ttft] if isinstance(ttft, (int, float)) else ttft
    outputs = [tokens] if isinstance(tokens, int) else tokens
    spans = [itl] if isinstance(itl, (int, float)) else itl
    inputs = (
        [input_tokens] * len(ttfts) if isinstance(input_tokens, int) else input_tokens
    )
    assert len(ttfts) == len(outputs) == len(spans) == len(inputs)
    return {
        "ttfts": ttfts,
        "itls": [[span] * (count - 1) for span, count in zip(spans, outputs)],
        "output_lens": outputs,
        "input_lens": inputs,
        "file": f"{name}.json",
    }


def cell_map(plan: dict) -> dict[str, dict]:
    cells, _ = rp.bench_cells(plan)
    return {cell["_benchmark_name"]: cell for cell in cells}


def test_cells_are_workloads_times_the_concurrency_axis(plan):
    cells, skipped = rp.bench_cells(plan)
    assert len(cells) == 3 * len(plan["aa"]["concurrency"]) == 15
    assert [workload["id"] for workload in skipped] == ["vision"]
    names = [cell["_benchmark_name"] for cell in cells]
    assert len(set(names)) == len(names)
    assert names[:3] == ["aa-1k-c1", "aa-1k-c4", "aa-1k-c8"]
    assert "aa-vision-c1" not in names
    by_name = {cell["_benchmark_name"]: cell for cell in cells}
    assert by_name["aa-1k-c1"]["random_input_len"] == 1000
    assert by_name["aa-1k-c1"]["random_output_len"] == 1000
    assert by_name["aa-10k-c10"]["random_input_len"] == 10000
    assert by_name["aa-100k-c16"]["random_output_len"] == 2000
    assert by_name["aa-1k-c10"]["_concurrency"] == 10


def test_bench_params_carry_the_shape_and_drop_internal_keys(plan, tmp_path):
    cells, _ = rp.bench_cells(plan)
    rows = rp.bench_params(plan, tmp_path, cells)
    assert len(rows) == 15
    assert all(row["save_detailed"] is True for row in rows)
    assert all("_workload" not in row and "_concurrency" not in row for row in rows)
    shapes = {(row["random_input_len"], row["random_output_len"]) for row in rows}
    assert shapes == {(1000, 1000), (10000, 1500), (100000, 2000)}
    assert {row["max_concurrency"] for row in rows} == {1, 4, 8, 10, 16}
    assert {row["result_filename"] for row in rows} == {
        f"{row['_benchmark_name']}.json" for row in rows
    }


def test_aa_metrics_are_per_request_p50s():
    result = make_result(ttft=[0.5, 1.5], tokens=[101, 51], itl=[0.01, 0.02])
    metrics = rp.aa_metrics(result)
    assert metrics is not None
    assert metrics["requests"] == 2
    assert metrics["ttft_p50_ms"] == pytest.approx(1000.0)
    assert metrics["output_speed_p50"] == pytest.approx(75.0)
    assert metrics["total_response_100_ms"] == pytest.approx(2500.0)
    assert metrics["e2e_p50_ms"] == pytest.approx(2000.0)
    assert metrics["output_tokens_p50"] == pytest.approx(76.0)
    assert metrics["input_tokens_p50"] == pytest.approx(1000.0)
    assert metrics["chunk_gap"] == 0


def test_aa_metrics_flags_bundled_chunks():
    result = make_result(ttft=0.5, tokens=101, itl=0.02)
    result["itls"] = [[0.02] * 50]
    metrics = rp.aa_metrics(result)
    assert metrics["chunk_gap"] == 1
    assert metrics["output_speed_p50"] == pytest.approx(100.0)


def test_aa_metrics_needs_the_per_request_arrays():
    summary_only = {
        "median_ttft_ms": 10.0,
        "median_tpot_ms": 2.0,
        "completed": 8,
    }
    assert rp.aa_metrics(summary_only) is None


def test_shape_check_uses_the_aa_input_and_output_minimums(plan):
    workload = next(w for w in plan["aa"]["workloads"] if w["id"] == "1k")
    good = rp.aa_metrics(make_result(ttft=0.5, tokens=1000, itl=0.001))
    assert rp._shape_problem(workload, good) is None

    short = rp.aa_metrics(make_result(ttft=0.5, tokens=999, itl=0.001))
    assert "below the AA minimum 1000" in rp._shape_problem(workload, short)

    wide = rp.aa_metrics(
        make_result(ttft=0.5, tokens=1000, itl=0.001, input_tokens=1200)
    )
    assert "outside ~1000" in rp._shape_problem(workload, wide)

    within = rp.aa_metrics(
        make_result(ttft=0.5, tokens=1000, itl=0.001, input_tokens=1090)
    )
    assert rp._shape_problem(workload, within) is None

    assert "no per-request" in rp._shape_problem(workload, None)


def test_aa_line_reports_aa_metrics_for_an_aa_scenario(plan):
    cells = cell_map(plan)
    result = make_result(ttft=0.5, tokens=1000, itl=0.001, name="aa-1k-c1")
    lines = rp.aa_lines({"aa-1k-c1": cells["aa-1k-c1"]}, {"aa-1k-c1": result}, plan)
    assert len(lines) == 1
    line = lines[0]
    assert line.startswith("AA-CELL:")
    assert "workload=1k" in line
    assert "concurrency=1" in line
    assert "scenario=single" in line
    assert "aa_scenario_published=true" in line
    assert "ttft_p50_ms=500.00" in line
    assert "output_speed_p50=1000.00tok/s" in line
    assert "total_response_100_ms=600.00" in line
    assert "e2e_p50_ms=1499.00" in line
    assert "requests=1 runs=1" in line
    assert "answer_tokens=unverified" in line
    assert "window=single-boot" in line
    assert "MEASURED(aa-1k-c1.json)" in line


def test_parallel_and_throughput_scenarios_are_labelled(plan):
    cells = cell_map(plan)
    parallel = make_result(ttft=0.5, tokens=1000, itl=0.001, name="aa-1k-c10")
    line = rp.aa_lines(
        {"aa-1k-c10": cells["aa-1k-c10"]}, {"aa-1k-c10": parallel}, plan
    )[0]
    assert "scenario=parallel" in line
    assert "aa_scenario_published=true" in line

    axis = make_result(
        ttft=0.5,
        tokens=1500,
        itl=0.001,
        input_tokens=10000,
        name="aa-10k-c10",
    )
    line = rp.aa_lines({"aa-10k-c10": cells["aa-10k-c10"]}, {"aa-10k-c10": axis}, plan)[
        0
    ]
    assert "scenario=throughput" in line
    assert "aa_scenario_published=false" in line


def test_a_missing_cell_is_not_aa(plan):
    cells = cell_map(plan)
    line = rp.aa_lines({"aa-1k-c1": cells["aa-1k-c1"]}, {}, plan)[0]
    assert line.startswith("NOT-AA:")
    assert "reason=no result JSON" in line


def test_a_cell_below_the_answer_minimum_is_not_aa(plan):
    cells = cell_map(plan)
    result = make_result(ttft=0.5, tokens=999, itl=0.001)
    line = rp.aa_lines({"aa-1k-c1": cells["aa-1k-c1"]}, {"aa-1k-c1": result}, plan)[0]
    assert line.startswith("NOT-AA:")
    assert "below the AA minimum 1000" in line
    assert "AA-CELL" not in line


def test_vision_is_not_aa_with_its_reason(plan):
    _, skipped = rp.bench_cells(plan)
    lines = rp.not_aa_lines(skipped)
    assert len(lines) == 1
    assert lines[0].startswith("NOT-AA: workload=vision")
    assert "language_model_only=true" in lines[0]


def test_the_map_prints_every_definition_and_metric(plan):
    text = "\n".join(rp.aa_map_lines(plan))
    for workload in ("1k", "10k", "100k", "vision"):
        assert f"workload={workload} " in text
    for metric in (
        "metric=ttft ",
        "metric=output_speed ",
        "metric=total_response_100 ",
        "metric=e2e ",
        "metric=time_to_first_answer_token ",
        "metric=answer_tokens ",
    ):
        assert metric in text
    assert "status=NOT-AA" in text
    assert "cells=none status=NOT-AA" in text
    assert "workload=vision status=NOT-AA" in text
    assert "aggregation=" in text
    assert "prompt=" in text


def test_throughput_is_separate_from_the_aa_metrics(plan):
    cells = cell_map(plan)
    result = make_result(ttft=0.5, tokens=1000, itl=0.001)
    result.update(
        {
            "tput": 123.0,
            "req_tput": 0.1,
            "ttft_p50_ms": 500.0,
            "ttft_p95_ms": 700.0,
            "completed": 32,
        }
    )
    lines = rp.throughput_lines({"aa-1k-c1": cells["aa-1k-c1"]}, {"aa-1k-c1": result})
    assert "THROUGHPUT: cell=aa-1k-c1" in lines[0]
    assert "ours, not an AA metric" in lines[0]
    knees = rp.summary_rows({"aa-1k-c1": cells["aa-1k-c1"]}, {"aa-1k-c1": result})
    assert knees[0].startswith("SWEEP-KNEE: workload=1k")
    assert "axis=throughput" in knees[0]


def test_read_cell_accepts_percentile_lists(tmp_path):
    path = tmp_path / "cell.json"
    path.write_text(
        json.dumps(
            {
                "percentiles_ttft_ms": [[50, 10.0], [95, 20.0]],
                "median_itl_ms": 2.0,
                "median_e2el_ms": 100.0,
                "output_throughput": 5.0,
                "completed": 1,
            }
        )
    )
    cell = rp.read_cell(path)
    assert cell["ttft_p50_ms"] == 10.0
    assert cell["ttft_p95_ms"] == 20.0
    assert cell["e2e_p50_ms"] == 100.0
    assert cell["tput"] == 5.0


def test_read_cell_accepts_flat_percentile_keys(tmp_path):
    path = tmp_path / "cell.json"
    path.write_text(
        json.dumps(
            {
                "p50_ttft_ms": 10.0,
                "p95_ttft_ms": 20.0,
                "median_itl_ms": 2.0,
                "median_e2e_ms": 100.0,
            }
        )
    )
    cell = rp.read_cell(path)
    assert cell["ttft_p50_ms"] == 10.0
    assert cell["ttft_p95_ms"] == 20.0
    assert cell["e2e_p50_ms"] == 100.0


def test_legacy_bench_plan_is_rejected(tmp_path):
    legacy = tmp_path / "plan.json"
    legacy.write_text(
        json.dumps(
            {
                "budget_min": 1,
                "serve": {},
                "bench": [{"_benchmark_name": "1K-c1"}],
                "extra": [],
            }
        )
    )
    with pytest.raises(SystemExit) as exc:
        rp.load_plan(legacy)
    assert "legacy" in str(exc.value)


def test_workload_order_is_enforced(plan, tmp_path):
    broken = json.loads(PLAN.read_text())
    broken["aa"]["workloads"] = list(reversed(broken["aa"]["workloads"]))
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(broken))
    with pytest.raises(SystemExit) as exc:
        rp.load_plan(path)
    assert "exactly" in str(exc.value)


def test_dry_run_prints_the_mapping_and_writes_the_params(tmp_path):
    out = tmp_path / "sweep"
    proc = subprocess.run(
        [
            sys.executable,
            str(DRIVER),
            "--plan",
            str(PLAN),
            "--out",
            str(out),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    text = proc.stdout
    assert "AA-MAP: source=" in text
    assert "NOT-AA: workload=vision" in text
    assert "PLAN: workloads=4 runnable=3" in text
    assert "cells=15" in text
    assert "AA-CELL: SKIP(dry-run)" in text
    assert "SWEEP-RUN: SKIP(dry-run)" in text
    assert "EXTRA: step=real160-p95 SKIP(dry-run)" in text
    assert "PLAN-DONE:" in text

    rows = json.loads((out / "bench-params.json").read_text())
    assert len(rows) == 15
    assert all(row["save_detailed"] is True for row in rows)
    assert not any("_workload" in row for row in rows)
    serve = json.loads((out / "serve-params.json").read_text())
    assert len(serve) == 1
    assert serve[0]["language_model_only"] is True


def test_merge_runs_pools_the_requests_and_medians_the_summaries():
    first = make_result(ttft=0.5, tokens=101, itl=0.01, name="run=0")
    second = make_result(ttft=1.5, tokens=51, itl=0.02, name="run=1")
    first["tput"] = 100.0
    second["tput"] = 200.0
    merged = rp.merge_runs([first, second])
    assert merged["runs"] == 2
    assert merged["tput"] == 150.0
    metrics = rp.aa_metrics(merged)
    assert metrics["requests"] == 2
    assert metrics["ttft_p50_ms"] == pytest.approx(1000.0)
    assert metrics["output_speed_p50"] == pytest.approx(75.0)


def test_run_paths_keeps_every_run_of_a_cell(tmp_path):
    base = tmp_path / "results" / "exp" / "SERVE--serve-BENCH-aa-1k-c1"
    base.mkdir(parents=True)
    (base / "run=0.json").write_text("{}")
    (base / "run=1.json").write_text("{}")
    other = tmp_path / "results" / "exp" / "SERVE--serve-BENCH-aa-1k-c4"
    other.mkdir()
    (other / "run=0.json").write_text("{}")
    paths = rp.run_paths(tmp_path, "aa-1k-c1")
    assert [path.name for path in paths] == ["run=0.json", "run=1.json"]


def test_main_reads_the_sweep_runs_not_only_the_last(tmp_path):
    out = tmp_path / "sweep"
    run_dir = out / "results" / "exp" / "SERVE--serve-BENCH-aa-1k-c1"
    run_dir.mkdir(parents=True)
    for number, tokens in enumerate((1000, 1000)):
        run = make_result(
            ttft=0.5 + number * 0.1,
            tokens=tokens,
            itl=0.001,
            name=f"run={number}",
        )
        run["tput"] = 100.0 + number
        (run_dir / f"run={number}.json").write_text(json.dumps(run))
    env = {**os.environ, "VAST_INSTANCE_ID": ""}
    proc = subprocess.run(
        [
            sys.executable,
            str(DRIVER),
            "--plan",
            str(PLAN),
            "--out",
            str(out),
            "--skip-sweep",
            "--skip-extra",
        ],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    assert "runs=2" in proc.stdout
    assert "MEASURED(aa-1k-c1 x2)" in proc.stdout


def test_start_notify_waits_for_the_start_post(tmp_path, monkeypatch):
    monkeypatch.delenv("SUPERINFER_NOTIFY_WEBHOOK", raising=False)
    process = rp.start_notify(tmp_path, {"budget_min": 5}, True)
    try:
        assert process is not None
        assert (tmp_path / "notify.ready").exists()
    finally:
        rp.stop_notify(process)
