# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Black-box checks for the AA workload sweep driver, all on CPU.

The contract under test: discovery uses the sweep's own directory layout, endpoint
failures count as 0 tok/s and stay in N, a short cell is FAIL rather than MEASURED,
stale results are refused, timeouts kill the process group, and every failure type
makes the driver exit nonzero.
"""

from __future__ import annotations

import gzip
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest
import run_plan as rp

TOOLS = Path(__file__).resolve().parent
PLAN = TOOLS / "plan.json"
DRIVER = TOOLS / "run_plan.py"
TESTDATA = TOOLS / "testdata"
REPO = TOOLS.parents[1]


# ---------------------------------------------------------------- sweep helpers
@pytest.fixture(scope="module")
def real_sweep():
    """Load the real sweep path helpers; the test tree must not drift from them."""
    saved = {
        name: sys.modules.get(name)
        for name in (
            "vllm",
            "vllm.utils",
            "vllm.benchmarks",
            "vllm.benchmarks.sweep",
            "vllm.utils.argparse_utils",
            "vllm.utils.import_utils",
            "requests",
        )
    }
    root = REPO / "vllm/benchmarks/sweep"
    for name in ("vllm", "vllm.utils", "vllm.benchmarks", "vllm.benchmarks.sweep"):
        module = types.ModuleType(name)
        module.__path__ = []
        sys.modules[name] = module
    argparse_utils = types.ModuleType("vllm.utils.argparse_utils")
    argparse_utils.FlexibleArgumentParser = object
    import_utils = types.ModuleType("vllm.utils.import_utils")
    import_utils.PlaceholderModule = lambda name: None
    sys.modules["vllm.utils.argparse_utils"] = argparse_utils
    sys.modules["vllm.utils.import_utils"] = import_utils
    sys.modules["requests"] = types.ModuleType("requests")
    loaded = {}
    for name in ("utils", "param_sweep", "server", "serve"):
        spec = importlib.util.spec_from_file_location(
            f"vllm.benchmarks.sweep.{name}", root / f"{name}.py"
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        loaded[name] = module
    try:
        yield {
            "base": loaded["serve"]._get_comb_base_path,
            "run": loaded["serve"]._get_comb_run_path,
            "item": loaded["param_sweep"].ParameterSweepItem,
        }
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def cell_base(real_sweep, out: Path, plan: dict, cell_name: str) -> Path:
    item = real_sweep["item"]
    return real_sweep["base"](
        out / "results" / rp.experiment_name(plan),
        item({"_benchmark_name": rp._serve_name(plan)}),
        item({"_benchmark_name": cell_name}),
    )


# ---------------------------------------------------------------- fixtures
def _write_fake_venv(directory: Path) -> Path:
    bin_dir = directory / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    python = bin_dir / "python"
    python.write_text("#!/bin/sh\nexit 0\n")
    python.chmod(0o755)
    vllm = bin_dir / "vllm"
    vllm.write_text("#!/bin/sh\nexit 0\n")
    vllm.chmod(0o755)
    return bin_dir


def _prompt_dir(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    for source in TESTDATA.glob("aa-prompts-*"):
        (directory / source.name).write_bytes(source.read_bytes())
    return directory


def _copy_plan(
    tmp_path: Path,
    *,
    venv: Path | None = None,
    prompt_dir: Path | None = None,
    **updates,
) -> Path:
    plan = json.loads(PLAN.read_text())
    plan["prompt_dir"] = str(prompt_dir or _prompt_dir(tmp_path / "prompts"))
    plan["serving"]["mode"] = "stock"
    venv_root = venv or _write_fake_venv(tmp_path / "venv")
    python = venv_root / "python"
    if not python.exists():
        python = venv_root / "bin" / "python"
    plan["serving"]["venv_py"] = str(python)
    plan["self_destruct"] = False
    plan["extra"] = []
    plan.update(updates)
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    return path


def _run_main(
    plan_path: Path,
    out: Path,
    *args: str,
    env_extra: dict | None = None,
    timeout: float = 120,
) -> subprocess.CompletedProcess:
    env = {**os.environ, "VAST_INSTANCE_ID": ""}
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [
            sys.executable,
            str(DRIVER),
            "--plan",
            str(plan_path),
            "--out",
            str(out),
            *args,
        ],
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )


def make_result(
    *,
    ttft: float | list[float],
    tokens: int | list[int],
    itl: float | list[float],
    input_tokens: int | list[int] = 1000,
    errors: list[str | None] | None = None,
    name: str = "aa-1k-c1",
) -> dict:
    lengths = [
        len(value)
        for value in (ttft, tokens, itl, input_tokens)
        if isinstance(value, list)
    ]
    count = lengths[0] if lengths else 1
    ttfts = [ttft] * count if isinstance(ttft, (int, float)) else ttft
    outputs = [tokens] * count if isinstance(tokens, int) else tokens
    spans = [itl] * count if isinstance(itl, (int, float)) else itl
    inputs = [input_tokens] * count if isinstance(input_tokens, int) else input_tokens
    assert len(ttfts) == len(outputs) == len(spans) == len(inputs)
    return {
        "ttfts": ttfts,
        "itls": [[span] * max(count - 1, 0) for span, count in zip(spans, outputs)],
        "output_lens": outputs,
        "input_lens": inputs,
        "errors": errors or [None] * len(ttfts),
        "num_prompts": len(ttfts),
        "file": f"{name}.json",
    }


def cell_map(plan: dict) -> dict[str, dict]:
    cells, _ = rp.bench_cells(plan)
    return {cell["_benchmark_name"]: cell for cell in cells}


def write_cell(
    real_sweep,
    out: Path,
    plan: dict,
    cell_name: str,
    result: dict,
    *,
    runs: int = 1,
) -> None:
    base = cell_base(real_sweep, out, plan, cell_name)
    base.mkdir(parents=True, exist_ok=True)
    for number in range(runs):
        run = dict(result)
        run["num_prompts"] = result["num_prompts"]
        (base / f"run={number}.json").write_text(json.dumps(run))


def write_all_valid(real_sweep, out: Path, plan: dict, *, runs: int = 1) -> None:
    for cell in rp.bench_cells(plan)[0]:
        workload = cell["_workload"]
        count = cell["num_prompts"]
        result = make_result(
            ttft=0.5,
            tokens=[workload["output_len"]] * count,
            itl=0.001,
            input_tokens=[workload["input_len"]] * count,
            name=cell["_benchmark_name"],
        )
        result["output_throughput"] = 100.0
        result["request_throughput"] = 1.0
        result["completed"] = count
        write_cell(real_sweep, out, plan, cell["_benchmark_name"], result)


# ---------------------------------------------------------------- plan and cells
@pytest.fixture(scope="module")
def plan() -> dict:
    return rp.load_plan(PLAN)


def test_cells_are_workloads_times_the_concurrency_axis(plan):
    cells, skipped = rp.bench_cells(plan)
    assert len(cells) == 3 * len(plan["aa"]["concurrency"]) == 15
    assert [workload["id"] for workload in skipped] == ["vision"]
    names = [cell["_benchmark_name"] for cell in cells]
    assert len(set(names)) == len(names)
    assert names[:3] == ["aa-1k-c1", "aa-1k-c4", "aa-1k-c8"]
    assert "aa-vision-c1" not in names
    assert {cell["_concurrency"] for cell in cells} == {1, 4, 8, 10, 16}


def test_bench_params_use_custom_prompts_and_drop_stale_result_wiring(tmp_path):
    plan = rp.load_plan(_copy_plan(tmp_path))
    cells, _ = rp.bench_cells(plan)
    prompts, problems, missing = rp.prepare_prompts(plan, tmp_path / "out", False)
    assert problems == [] and missing == []
    rows = rp.bench_params(plan, cells, prompts)
    assert len(rows) == 15
    assert all(row["dataset_name"] == "custom" for row in rows)
    assert all(row["no_oversample"] is True for row in rows)
    assert all(row["skip_chat_template"] is True for row in rows)
    assert all("result_dir" not in row for row in rows)
    assert all("result_filename" not in row for row in rows)
    assert all("random_input_len" not in row for row in rows)
    assert all("random_output_len" not in row for row in rows)
    shapes = {(row["custom_output_len"]) for row in rows}
    assert shapes == {1000, 1500, 2000}
    assert {row["max_concurrency"] for row in rows} == {1, 4, 8, 10, 16}
    assert all(row["temperature"] == 0.6 for row in rows)
    assert all(row["top_p"] == 1.0 for row in rows)
    by_path = {row["dataset_path"] for row in rows}
    assert len(by_path) == 3
    assert all(path.endswith(".jsonl") for path in by_path)


def test_prompt_files_are_unique_and_counted(tmp_path):
    plan_path = _copy_plan(tmp_path)
    plan = rp.load_plan(plan_path)
    usable, problems, missing = rp.prepare_prompts(plan, tmp_path / "out", False)
    assert problems == [] and missing == []
    assert usable["1k"].is_file()
    assert usable["1k"].suffix == ".jsonl"
    source = Path(plan["prompt_dir"]) / "aa-prompts-1k.jsonl.gz"
    assert source.exists()
    with gzip.open(source, "rt", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    assert len(rows) == 32
    assert len({row["prompt"] for row in rows}) == 32


def test_too_few_unique_prompts_is_a_preflight_problem(tmp_path):
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    for wid in ("1k", "10k", "100k"):
        with gzip.open(prompts / f"aa-prompts-{wid}.jsonl.gz", "wt") as handle:
            handle.write(json.dumps({"prompt": "only one"}) + "\n")
    plan = rp.load_plan(_copy_plan(tmp_path, prompt_dir=prompts))
    _, problems, missing = rp.prepare_prompts(plan, tmp_path / "out", False)
    assert missing == []
    assert any("unique prompts" in problem for problem in problems)


def test_gzip_prompts_are_decompressed_for_the_custom_loader(tmp_path):
    prompts = tmp_path / "prompts"
    prompts.mkdir()
    for wid, count in (("1k", 32), ("10k", 16), ("100k", 16)):
        with gzip.open(prompts / f"aa-prompts-{wid}.jsonl.gz", "wt") as handle:
            for index in range(count):
                handle.write(json.dumps({"prompt": f"{wid}-{index}"}) + "\n")
    plan = rp.load_plan(_copy_plan(tmp_path, prompt_dir=prompts))
    usable, problems, missing = rp.prepare_prompts(plan, tmp_path / "out", False)
    assert problems == [] and missing == []
    assert usable["1k"].suffix == ".jsonl"
    assert usable["1k"].is_file()


# ---------------------------------------------------------------- discovery
def test_comb_paths_match_the_sweep_helpers(real_sweep, tmp_path):
    experiment = tmp_path / "results" / "exp"
    for serve, cell in (
        ("dspark-tp4-pinned", "aa-1k-c1"),
        ("serve/with/slash", "aa-100k-c16"),
        ("quoted'name", "cell'quote"),
    ):
        expected = real_sweep["base"](
            experiment,
            real_sweep["item"]({"_benchmark_name": serve}),
            real_sweep["item"]({"_benchmark_name": cell}),
        )
        assert rp._comb_base_path(experiment, serve, cell) == expected
    assert rp._comb_run_path(experiment, 3) == real_sweep["run"](experiment, 3)
    assert rp._comb_run_path(experiment, 3).name == "run=3.json"


def test_run_paths_finds_every_run_and_skips_failure_and_summary(real_sweep, tmp_path):
    plan = rp.load_plan(_copy_plan(tmp_path))
    base = cell_base(real_sweep, tmp_path / "out", plan, "aa-1k-c1")
    base.mkdir(parents=True)
    for name in ("run=0.json", "run=1.json", "run=10.json"):
        (base / name).write_text("{}")
    for name in (
        "run=2.failure.json",
        "summary.json",
        "warmup.json",
        "notes.json",
    ):
        (base / name).write_text("{}")
    paths = rp.run_paths(
        tmp_path / "out" / "results" / rp.experiment_name(plan),
        rp._serve_name(plan),
        "aa-1k-c1",
    )
    assert [path.name for path in paths] == ["run=0.json", "run=1.json", "run=10.json"]


def test_collect_results_reports_failure_files_as_failed_not_measured(
    real_sweep, tmp_path
):
    plan = rp.load_plan(_copy_plan(tmp_path))
    out = tmp_path / "out"
    base = cell_base(real_sweep, out, plan, "aa-1k-c1")
    base.mkdir(parents=True)
    (base / "run=0.failure.json").write_text(
        json.dumps(
            {"run_number": 0, "error_type": "CalledProcessError", "error": "rc=1"}
        )
    )
    cells, _ = rp.bench_cells(plan)
    results, failed = rp.collect_results(out, plan, cells)
    assert "aa-1k-c1" in failed
    assert "CalledProcessError" in failed["aa-1k-c1"]
    assert "aa-1k-c1" not in results


def test_server_failure_file_marks_every_unmeasured_cell(real_sweep, tmp_path):
    plan = rp.load_plan(_copy_plan(tmp_path))
    out = tmp_path / "out"
    experiment = out / "results" / rp.experiment_name(plan)
    experiment.mkdir(parents=True)
    (experiment / f"SERVE-{rp._serve_name(plan)}-failure.json").write_text(
        json.dumps({"error_type": "RuntimeError", "error": "server died"})
    )
    cells, _ = rp.bench_cells(plan)
    _, failed = rp.collect_results(out, plan, cells)
    assert len(failed) == len(cells)
    assert all("server died" in reason for reason in failed.values())


# ---------------------------------------------------------------- AA metrics
def test_failed_requests_are_zero_speed_and_stay_in_n():
    result = make_result(
        ttft=[0.5, 0.0, 0.0, 0.0],
        tokens=[100, 0, 0, 0],
        itl=[0.01, 0.0, 0.0, 0.0],
        input_tokens=[1000] * 4,
        errors=[
            None,
            "Too Many Requests: rate limited",
            "TimeoutError: Timeout awaiting response",
            "Never received a valid chunk to calculate TTFT.",
        ],
    )
    result["itls"] = [[0.01] * 99, [], [], []]
    metrics = rp.aa_metrics(result, 100)
    assert metrics["requests"] == 4
    assert metrics["http_429"] == 1
    assert metrics["timeout"] == 1
    assert metrics["failed"] == 1
    success = 100 / (0.5 + 0.99)
    assert metrics["output_speed_p50"] == 0.0  # three zeros out of four
    assert metrics["output_speed_mean"] == pytest.approx(success / 4)
    assert metrics["ttft_p50_ms"] == pytest.approx(500.0)
    assert metrics["e2e_p50_ms"] == pytest.approx(1490.0)


def test_output_speed_includes_ttft():
    result = make_result(ttft=0.5, tokens=100, itl=0.01)
    metrics = rp.aa_metrics(result, 100)
    assert metrics["output_speed_p50"] == pytest.approx(100 / 1.49)
    assert metrics["output_speed_mean"] == pytest.approx(100 / 1.49)
    assert metrics["total_response_100_ms"] == pytest.approx(
        500.0 + 100.0 / (100 / 1.49) * 1000.0
    )


def test_two_successes_use_p50_and_mean_over_requests():
    result = make_result(
        ttft=[0.5, 1.5], tokens=[101, 51], itl=[0.01, 0.02], input_tokens=1000
    )
    metrics = rp.aa_metrics(result, None)
    first = 101 / (0.5 + 100 * 0.01)
    second = 51 / (1.5 + 50 * 0.02)
    assert metrics["output_speed_p50"] == pytest.approx((first + second) / 2)
    assert metrics["output_speed_mean"] == pytest.approx((first + second) / 2)
    assert metrics["ttft_p50_ms"] == pytest.approx(1000.0)
    assert metrics["e2e_p50_ms"] == pytest.approx((1500.0 + 2500.0) / 2)
    assert metrics["chunk_gap"] == 0


def test_aa_metrics_needs_the_per_request_arrays():
    assert rp.aa_metrics({"median_ttft_ms": 10.0, "completed": 8}) is None


# ---------------------------------------------------------------- cell checks
def test_a_short_cell_is_fail_and_a_short_request_is_fail(plan):
    cells = cell_map(plan)
    cell = cells["aa-1k-c1"]
    workload = cell["_workload"]
    short = rp.aa_metrics(make_result(ttft=0.5, tokens=3, itl=0.001), 1000)
    assert rp.cell_problem(workload, cell, short) == (
        "FAIL",
        "requests=1 != num_prompts=32",
    )
    full = rp.aa_metrics(
        make_result(ttft=0.5, tokens=[1000] * 31 + [999], itl=0.001, input_tokens=1000),
        1000,
    )
    kind, reason = rp.cell_problem(workload, cell, full)
    assert kind == "FAIL" and "fixed output length 1000" in reason


def test_output_minimum_is_ours_and_input_shape_stays_not_aa(plan):
    cell = cell_map(plan)["aa-1k-c1"]
    workload = cell["_workload"]
    good = rp.aa_metrics(
        make_result(ttft=0.5, tokens=[1000] * 32, itl=0.001, input_tokens=1090), 1000
    )
    assert rp.cell_problem(workload, cell, good) is None
    wide = rp.aa_metrics(
        make_result(ttft=0.5, tokens=[1000] * 32, itl=0.001, input_tokens=1200), 1000
    )
    kind, reason = rp.cell_problem(workload, cell, wide)
    assert kind == "NOT-AA" and "outside ~1000" in reason
    assert rp.cell_problem(workload, cell, None)[0] == "NOT-AA"


def test_aa_line_reports_speed_p50_mean_throughput_and_failure_counts(plan):
    cells = cell_map(plan)
    count = cells["aa-1k-c1"]["num_prompts"]
    result = make_result(
        ttft=[0.5] * count,
        tokens=[1000] * count,
        itl=[0.001] * count,
        input_tokens=1000,
        errors=[None] * (count - 1) + ["Too Many Requests"],
        name="aa-1k-c1",
    )
    result["itls"][-1] = []
    result["tput"] = 321.0
    result["num_prompts"] = count
    lines, failures = rp.aa_lines(
        {"aa-1k-c1": cells["aa-1k-c1"]},
        {"aa-1k-c1": result},
        plan,
        {"config": "dspark-tp4-overlay@abc123"},
        {},
    )
    assert failures == 0
    line = lines[0]
    assert line.startswith("AA-CELL:")
    assert "workload=1k" in line and "concurrency=1" in line
    assert "config=dspark-tp4-overlay@abc123" in line
    assert "output_speed_p50=" in line and "output_speed_mean=" in line
    assert "throughput=321.00tok/s" in line
    assert f"requests={count} failed=0 http_429=1 timeout=0" in line
    assert "answer_tokens=unverified" in line
    assert "sampling=temperature:0.6,top_p:1.0" in line


def test_a_missing_cell_is_not_aa_and_counts_as_a_failure(plan):
    cells = cell_map(plan)
    lines, failures = rp.aa_lines(
        {"aa-1k-c1": cells["aa-1k-c1"]},
        {},
        plan,
        {"config": "cfg"},
        {},
    )
    assert failures == 1
    assert lines[0].startswith("NOT-AA:")
    assert "reason=no result JSON" in lines[0]


def test_a_requests_mismatch_prints_sweep_fail(plan):
    cells = cell_map(plan)
    result = make_result(ttft=0.5, tokens=1000, itl=0.001, input_tokens=1000)
    result["num_prompts"] = 1
    lines, failures = rp.aa_lines(
        {"aa-1k-c1": cells["aa-1k-c1"]},
        {"aa-1k-c1": result},
        plan,
        {"config": "cfg"},
        {},
    )
    assert failures == 1
    assert lines[0].startswith("SWEEP-FAIL:")
    assert "requests=1 != num_prompts=32" in lines[0]


def test_vision_is_not_aa_with_its_reason(plan):
    _, skipped = rp.bench_cells(plan)
    lines = rp.not_aa_lines(skipped)
    assert len(lines) == 1
    assert lines[0].startswith("NOT-AA: workload=vision")
    assert "language_model_only=true" in lines[0]


def test_the_map_labels_our_output_lengths_and_the_failure_rule(plan):
    text = "\n".join(rp.aa_map_lines(plan))
    assert "output_width=ours" not in text
    for metric in (
        "metric=ttft ",
        "metric=output_speed ",
        "metric=total_response_100 ",
        "metric=e2e ",
        "metric=time_to_first_answer_token ",
        "metric=answer_tokens ",
        "failures=",
    ):
        assert metric in text
    assert "(ours, not AA)" in text
    assert "endpoint failures count as 0 tok/s" in text
    assert "aa-prompts-<workload>.jsonl" in text
    assert "sampling='temperature=0.6 top_p=1.0 for reasoning models'" in text
    assert "lab-recommended value unverified" in text


def test_sampling_requires_an_openai_compatible_backend(tmp_path):
    plan = json.loads(_copy_plan(tmp_path).read_text())
    plan["bench_common"]["backend"] = "vllm"
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    with pytest.raises(SystemExit) as exc:
        rp.load_plan(path)
    assert "openai-compatible" in str(exc.value)


# ---------------------------------------------------------------- serving
def test_overlay_serving_applies_an_explicit_env_and_names_the_config(plan, tmp_path):
    venv = _write_fake_venv(tmp_path / "venv")
    overlay_plan = json.loads(json.dumps(plan))
    overlay_plan["serving"]["venv_py"] = str(venv / "python")
    serving = rp.resolve_serving(overlay_plan, "overlay", tmp_path, dry_run=False)
    assert serving["mode"] == "overlay"
    assert serving["config"].startswith("dspark-tp4-overlay@")
    assert serving["env"]["PYTHONPATH"].endswith("serving/python")
    assert serving["env"]["SUPERINFER_MOE_GEMM"] == "1"
    assert serving["env"]["SUPERINFER_ATTN_LAYER"] == "0"
    assert serving["env"]["VLLM_USE_RUST_FRONTEND"] == "1"
    assert serving["vllm_bin"].endswith("bin/vllm")
    assert "pins.yaml:60" in serving["env_sources"]["VLLM_USE_RUST_FRONTEND"]
    assert "superinfer_flags.py" in serving["env_sources"]["SUPERINFER_MOE_GEMM"]
    assert "superinfer_flags.py" in serving["env_sources"]["PYTHONPATH"]
    assert serving["env_defaults"] == []


def test_stock_serving_is_explicit_and_drops_superinfer_switches(plan, tmp_path):
    serving = rp.resolve_serving(plan, "stock", tmp_path, dry_run=False)
    assert serving["mode"] == "stock"
    assert serving["config"].startswith("dspark-tp4-stock@")
    assert not any(key.startswith("SUPERINFER_") for key in serving["env"])
    assert "PYTHONPATH" not in serving["env"]
    assert "SUPERINFER_MOE_GEMM" in serving["env_stock_skipped"]
    lines = "\n".join(rp.serving_lines(serving))
    assert "mode=stock" in lines and "stock wheel baseline" in lines
    assert "SERVING: sampling temperature=0.6 top_p=1.0" in lines


def test_an_env_value_without_a_source_stays_at_the_code_default(plan, tmp_path):
    venv = _write_fake_venv(tmp_path / "venv")
    overlay_plan = json.loads(json.dumps(plan))
    overlay_plan["serving"]["venv_py"] = str(venv / "python")
    del overlay_plan["serving"]["_source"]["VLLM_USE_RUST_FRONTEND"]
    serving = rp.resolve_serving(overlay_plan, "overlay", tmp_path, dry_run=False)
    assert "VLLM_USE_RUST_FRONTEND" not in serving["env"]
    assert "VLLM_USE_RUST_FRONTEND" in serving["env_defaults"]
    lines = "\n".join(rp.serving_lines(serving))
    assert "SERVING: default VLLM_USE_RUST_FRONTEND" in lines
    assert "code default" in lines


def test_a_source_for_an_unset_env_key_is_rejected(plan, tmp_path):
    venv = _write_fake_venv(tmp_path / "venv")
    overlay_plan = json.loads(json.dumps(plan))
    overlay_plan["serving"]["venv_py"] = str(venv / "python")
    overlay_plan["serving"]["_source"]["NOT_SET"] = "typo"
    with pytest.raises(SystemExit) as exc:
        rp.resolve_serving(overlay_plan, "overlay", tmp_path, dry_run=False)
    assert "not set" in str(exc.value)


def test_serving_names_the_measured_config_in_every_line(plan):
    serving = {"config": "dspark-tp4-overlay@deadbee"}
    cells = cell_map(plan)
    result = make_result(ttft=0.5, tokens=[1000] * 32, itl=0.001, input_tokens=1000)
    lines, _ = rp.aa_lines(
        {"aa-1k-c1": cells["aa-1k-c1"]}, {"aa-1k-c1": result}, plan, serving, {}
    )
    assert "config=dspark-tp4-overlay@deadbee" in lines[0]
    throughput = rp.throughput_lines(
        {"aa-1k-c1": cells["aa-1k-c1"]},
        {"aa-1k-c1": result},
        serving["config"],
    )
    assert "config=dspark-tp4-overlay@deadbee" in throughput[0]


# ---------------------------------------------------------------- extras
def test_extra_expectation_rejects_nan_and_accepts_a_finite_value(tmp_path):
    (tmp_path / "al").mkdir()
    (tmp_path / "al" / "nan.txt").write_text("AL synthetic: nan over 300 drafts\n")
    (tmp_path / "al" / "ok.txt").write_text("AL standard: 3.512 over 300 drafts\n")
    bad = {
        "expect": {
            "regex": [
                {
                    "path": str(tmp_path / "al" / "nan.txt"),
                    "pattern": "^AL [a-z]+: (\\S+) over ",
                    "number_group": 1,
                }
            ]
        }
    }
    good = {
        "expect": {
            "regex": [
                {
                    "path": str(tmp_path / "al" / "ok.txt"),
                    "pattern": "^AL [a-z]+: (\\S+) over ",
                    "number_group": 1,
                }
            ]
        }
    }
    assert "not finite" in rp.expectation_problem(bad, tmp_path)
    assert rp.expectation_problem(good, tmp_path) is None


def test_extra_expectation_requires_a_parseable_file(tmp_path):
    (tmp_path / "broken.json").write_text("{not json")
    step = {"expect": {"json": [str(tmp_path / "broken.json")]}}
    assert "does not parse" in rp.expectation_problem(step, tmp_path)
    step = {"expect": {"files": [str(tmp_path / "missing.txt")]}}
    assert "missing expected file" in rp.expectation_problem(step, tmp_path)


# ---------------------------------------------------------------- main
def test_dry_run_prints_the_mapping_and_writes_the_params(tmp_path):
    template = json.loads(PLAN.read_text())
    template["prompt_dir"] = str(tmp_path / "no-prompts")
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(template))
    out = tmp_path / "sweep"
    proc = _run_main(plan_path, out, "--dry-run")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    text = proc.stdout
    assert "AA-MAP: source=" in text
    assert "SERVING: mode=overlay" in text
    assert "PROMPTS: MISSING workload=1k" in text
    assert "NOT-AA: workload=vision" in text
    assert "PLAN: workloads=4 runnable=3" in text
    assert "cells=15" in text
    assert "AA-CELL: SKIP(dry-run)" in text
    assert "SWEEP-RUN: SKIP(dry-run)" in text
    assert "EXTRA: step=real-al SKIP(dry-run)" in text
    assert "PLAN-DONE:" in text
    rows = json.loads((out / "bench-params.json").read_text())
    assert len(rows) == 15
    assert all(row["dataset_name"] == "custom" for row in rows)
    assert all("result_dir" not in row for row in rows)
    serve = json.loads((out / "serve-params.json").read_text())
    assert serve[0]["revision"] == "314113f8a7dadb388215396ba5fbee2c610a04d6"
    serving = json.loads((out / "serving.json").read_text())
    assert serving["mode"] == "overlay"
    assert serving["preflight"] == "SKIP(dry-run)"
    assert serving["model"]["id"] == "deepseek-ai/DeepSeek-V4.1-Flash"
    assert serving["model"]["revision"] == "314113f8a7dadb388215396ba5fbee2c610a04d6"
    assert "unverified" in serving["model"]["note"]
    assert serving["env_sources"]["VLLM_USE_RUST_FRONTEND"]
    assert serving["sampling"]["temperature"] == 0.6
    assert serving["sampling"]["top_p"] == 1.0


def test_a_real_run_with_a_missing_prompt_file_refuses_to_start(tmp_path):
    plan_path = _copy_plan(tmp_path, prompt_dir=tmp_path / "no-prompts")
    out = tmp_path / "out"
    proc = _run_main(plan_path, out, "--skip-sweep", "--skip-extra")
    assert proc.returncode != 0
    assert "prompt set missing for workload 1k" in proc.stdout
    assert "SERVING: FAIL" in proc.stdout
    assert "PLAN-DONE" not in proc.stdout


def test_stale_output_dir_is_refused(real_sweep, tmp_path):
    plan_path = _copy_plan(tmp_path)
    plan = rp.load_plan(plan_path)
    experiment = tmp_path / "out" / "results" / rp.experiment_name(plan)
    experiment.mkdir(parents=True)
    proc = _run_main(plan_path, tmp_path / "out", "--skip-sweep", "--skip-extra")
    assert proc.returncode != 0
    assert "stale output dir" in proc.stdout


def test_a_complete_run_exits_zero(real_sweep, tmp_path):
    plan_path = _copy_plan(tmp_path)
    plan = rp.load_plan(plan_path)
    out = tmp_path / "out"
    write_all_valid(real_sweep, out, plan)
    proc = _run_main(plan_path, out, "--skip-sweep", "--reuse-results", "--skip-extra")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout.count("AA-CELL:") == 15
    assert "PLAN-DONE:" in proc.stdout


def test_a_missing_cell_makes_the_exit_nonzero(real_sweep, tmp_path):
    plan_path = _copy_plan(tmp_path)
    plan = rp.load_plan(plan_path)
    out = tmp_path / "out"
    write_all_valid(real_sweep, out, plan)
    base = cell_base(real_sweep, out, plan, "aa-10k-c8")
    for path in base.glob("run=*.json"):
        path.unlink()
    proc = _run_main(plan_path, out, "--skip-sweep", "--reuse-results", "--skip-extra")
    assert proc.returncode != 0
    assert "NOT-AA: workload=10k cell=aa-10k-c8" in proc.stdout
    assert "cells FAIL/NOT-AA" in proc.stdout


def test_a_cell_with_fewer_requests_than_num_prompts_exits_nonzero(
    real_sweep, tmp_path
):
    plan_path = _copy_plan(tmp_path)
    plan = rp.load_plan(plan_path)
    out = tmp_path / "out"
    write_all_valid(real_sweep, out, plan)
    short = make_result(
        ttft=0.5, tokens=[1000, 1000, 1000], itl=0.001, input_tokens=1000
    )
    write_cell(real_sweep, out, plan, "aa-1k-c1", short)
    proc = _run_main(plan_path, out, "--skip-sweep", "--reuse-results", "--skip-extra")
    assert proc.returncode != 0
    assert "SWEEP-FAIL: workload=1k cell=aa-1k-c1" in proc.stdout
    assert "requests=3 != num_prompts=32" in proc.stdout


def test_a_failure_file_makes_the_exit_nonzero(real_sweep, tmp_path):
    plan_path = _copy_plan(tmp_path)
    plan = rp.load_plan(plan_path)
    out = tmp_path / "out"
    write_all_valid(real_sweep, out, plan)
    base = cell_base(real_sweep, out, plan, "aa-1k-c4")
    (base / "run=0.failure.json").write_text(
        json.dumps({"error_type": "TimeoutExpired", "error": "bench hung"})
    )
    proc = _run_main(plan_path, out, "--skip-sweep", "--reuse-results", "--skip-extra")
    assert proc.returncode != 0
    assert "SWEEP-FAIL:" in proc.stdout and "TimeoutExpired" in proc.stdout


def test_an_extra_that_writes_nothing_fails_the_run(real_sweep, tmp_path):
    plan_path = _copy_plan(
        tmp_path,
        extra=[
            {
                "name": "no-output",
                "why": "regression",
                "cmd": ["bash", "-c", "exit 0"],
                "expect": {"json": ["{out}/missing.json"]},
            }
        ],
    )
    plan = rp.load_plan(plan_path)
    out = tmp_path / "out"
    write_all_valid(real_sweep, out, plan)
    proc = _run_main(plan_path, out, "--skip-sweep", "--reuse-results")
    assert proc.returncode != 0
    assert "EXTRA: step=no-output FAIL" in proc.stdout
    assert "EXTRA FAIL no-output" in proc.stdout


def test_a_budget_stop_makes_the_exit_nonzero(real_sweep, tmp_path):
    plan_path = _copy_plan(
        tmp_path,
        budget_min=0.0001,
        extra=[{"name": "later", "cmd": ["bash", "-c", "exit 0"]}],
    )
    plan = rp.load_plan(plan_path)
    out = tmp_path / "out"
    write_all_valid(real_sweep, out, plan)
    proc = _run_main(plan_path, out, "--skip-sweep", "--reuse-results")
    assert proc.returncode != 0
    assert "BUDGET: STOP" in proc.stdout


def test_needs_server_extras_are_not_run_without_a_server(real_sweep, tmp_path):
    plan_path = _copy_plan(
        tmp_path,
        extra=[
            {
                "name": "needs-8000",
                "needs_server": True,
                "cmd": ["bash", "-c", "exit 0"],
            }
        ],
    )
    plan = rp.load_plan(plan_path)
    out = tmp_path / "out"
    write_all_valid(real_sweep, out, plan)
    proc = _run_main(plan_path, out, "--skip-sweep", "--reuse-results")
    assert proc.returncode == 0, proc.stdout
    assert "EXTRA: step=needs-8000 NOT-RUN" in proc.stdout


def test_a_hanging_sweep_is_killed_and_exits_nonzero(tmp_path):
    venv = tmp_path / "venv"
    bin_dir = _write_fake_venv(venv)
    (bin_dir / "vllm").write_text(
        "#!/bin/sh\n"
        "echo '[BEGIN BENCHMARK]'\n"
        "echo \"Benchmark overrides: {'_benchmark_name': 'aa-1k-c1'}\"\n"
        "sleep 600\n"
    )
    (bin_dir / "vllm").chmod(0o755)
    plan_path = _copy_plan(tmp_path, venv=venv, budget_min=0.05, cell_timeout_min=0.02)
    out = tmp_path / "out"
    started = time.monotonic()
    proc = _run_main(plan_path, out, "--skip-extra", timeout=60)
    elapsed = time.monotonic() - started
    assert proc.returncode != 0
    assert "TIMEOUT" in proc.stdout
    assert elapsed < 30
    assert (out / "sweep.log").exists()


def test_sigterm_kills_the_sweep_and_runs_the_instance_stop(tmp_path):
    venv = tmp_path / "venv"
    bin_dir = _write_fake_venv(venv)
    (bin_dir / "vllm").write_text("#!/bin/sh\necho '[BEGIN BENCHMARK]'\nsleep 600\n")
    (bin_dir / "vllm").chmod(0o755)
    fake_bin = tmp_path / "fakebin"
    fake_bin.mkdir()
    record = tmp_path / "vastai-called"
    vastai = fake_bin / "vastai"
    vastai.write_text(
        f'#!/bin/sh\necho "$@" > {record}\necho "$VAST_API_KEY" >> {record}\nexit 0\n'
    )
    vastai.chmod(0o755)
    plan_path = _copy_plan(tmp_path, venv=venv, budget_min=10, cell_timeout_min=10)
    plan = json.loads(plan_path.read_text())
    plan["self_destruct"] = True
    plan_path.write_text(json.dumps(plan))
    env = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "CONTAINER_ID": "12345",
        "CONTAINER_API_KEY": "instance-key",
    }
    proc = subprocess.Popen(
        [
            sys.executable,
            str(DRIVER),
            "--plan",
            str(plan_path),
            "--out",
            str(tmp_path / "out"),
            "--skip-extra",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    time.sleep(2.0)
    proc.send_signal(signal.SIGTERM)
    stdout, stderr = proc.communicate(timeout=60)
    assert proc.returncode != 0, stdout + stderr
    assert record.exists()
    lines = record.read_text().splitlines()
    assert lines[0] == "stop instance 12345"
    assert lines[1] == "instance-key"
    assert "SELF-DESTRUCT: PASS" in stdout
