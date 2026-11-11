# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deterministic CPU tests for the AA-shaped scorecard and reference profile."""

from __future__ import annotations

import importlib.util
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCORECARD = ROOT / "tools/benchsuite/aa_scorecard.py"
REFERENCE = ROOT / "tools/benchsuite/data/aa-reference/deepseek-v4.1-flash-1017.json"
BASE_DURATION = {"1k": 10.0, "10k": 20.0, "100k": 40.0}
AGENTIC_TIME = 2.0
OUTPUT_TOKENS = 1000
AGENTIC_OUTPUT = 100
N_REQUESTS = 4


def _load():
    spec = importlib.util.spec_from_file_location("aa_scorecard_under_test", SCORECARD)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


scorecard = _load()


def _write_cell(
    run_dir: Path,
    workload: str,
    concurrency: int,
    speed_scale: float = 1.0,
    failures: int = 0,
    vary: bool = False,
    null_failure_duration: bool = False,
    subdir: str = "",
) -> Path:
    requests = []
    total_duration = 0.0
    for index in range(N_REQUESTS):
        factor = 1.0 + (0.1 * (index % 3) if vary else 0.0)
        duration = BASE_DURATION[workload] * speed_scale * factor
        total_duration += duration
        ok = index >= failures
        requests.append(
            {
                "request_id": f"run{index}-p{index}",
                "output_tokens": OUTPUT_TOKENS if ok else None,
                "duration_s": (None if not ok and null_failure_duration else duration),
                "ok": ok,
                "error_kind": None if ok else "http_500",
                "endpoint_failure": not ok,
            }
        )
    cell = {
        "workload": workload,
        "concurrency": concurrency,
        "requests": requests,
        "wall_clock_s": total_duration,
    }
    directory = run_dir / "sweep" / subdir
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{workload}-c{concurrency}.json"
    path.write_text(json.dumps(cell), encoding="utf-8")
    return path


def _write_replay(
    run_dir: Path,
    concurrency: int,
    speed_scale: float = 1.0,
    token_scale: float = 1.0,
) -> None:
    sessions = []
    for index in range(N_REQUESTS):
        sessions.append(
            {
                "session_id": f"s{index}",
                "ok": True,
                "endpoint_failure": False,
                "client_invalid": False,
                "scored_output_tokens": AGENTIC_OUTPUT,
                "answered_output_tokens": AGENTIC_OUTPUT,
                "answering_time_s": AGENTIC_TIME * speed_scale,
                "prompt_tokens": 1000,
                "cached_input_tokens": 900,
                "turns": [
                    {
                        "turn": 0,
                        "completion_tokens": int(AGENTIC_OUTPUT * token_scale),
                        "cap_hit": False,
                    }
                ],
            }
        )
    replay = run_dir / "replay" / f"c{concurrency}"
    replay.mkdir(parents=True)
    (replay / "sessions.jsonl").write_text(
        "\n".join(json.dumps(session) for session in sessions) + "\n",
        encoding="utf-8",
    )
    (replay / "summary.json").write_text(
        json.dumps(
            {
                "concurrency": concurrency,
                "wall_clock_s": AGENTIC_TIME * speed_scale,
                "natural_length": True,
            }
        ),
        encoding="utf-8",
    )


def _write_suite(
    run_dir: Path,
    correct_scale: float = 1.0,
    token_scale: float = 1.0,
) -> None:
    rows = []
    for workload in ("math", "science"):
        for concurrency in (1, 10):
            for task in range(N_REQUESTS):
                correct = task < int(N_REQUESTS * correct_scale)
                rows.append(
                    {
                        "workload": workload,
                        "c": concurrency,
                        "task": task,
                        "task_id": f"{workload}-{task}",
                        "repeat": 0,
                        "correct": correct,
                        "status": "VALID" if correct else "INVALID",
                        "prompt_tokens": 100,
                        "cached_tokens": 90,
                        "completion_tokens": int(50 * token_scale),
                        "reasoning_tokens": 20,
                        "request_spans_s": [1.0, 2.0],
                        "tool_time_s": 0.0,
                    }
                )
    (run_dir / "suite").mkdir()
    (run_dir / "suite" / "tasks.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )


def _write_manifest(
    run_dir: Path,
    name: str,
    model_revision: str = "rev-1",
    node_usd_per_hour: float = 2.0,
) -> None:
    manifest = {
        "run_id": name,
        "model": "DeepSeek V4.1 Flash 1017",
        "model_revision": model_revision,
        "sampling_profile": "aa",
        "reference_profile": "deepseek-v4.1-flash-1017",
        "suite_hash": "suite-1",
        "plan_hash": f"plan-{name}",
        "node_usd_per_hour": node_usd_per_hour,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def make_run(
    tmp_path: Path,
    name: str,
    speed_scale: float = 1.0,
    correct_scale: float = 1.0,
    token_scale: float = 1.0,
    failures: int = 0,
    model_revision: str = "rev-1",
    vary: bool = False,
) -> Path:
    run_dir = tmp_path / name
    (run_dir / "sweep").mkdir(parents=True)
    for concurrency in (1, 10):
        for workload in ("1k", "10k", "100k"):
            _write_cell(
                run_dir,
                workload,
                concurrency,
                speed_scale=speed_scale,
                failures=failures if workload == "1k" else 0,
                vary=vary,
            )
        _write_replay(
            run_dir, concurrency, speed_scale=speed_scale, token_scale=token_scale
        )
    _write_suite(run_dir, correct_scale=correct_scale, token_scale=token_scale)
    _write_manifest(run_dir, name, model_revision=model_revision)
    return run_dir


@pytest.fixture
def reference():
    return scorecard.load_reference(REFERENCE)


def test_reference_reproduces_aa_time_and_cost(reference):
    time_s = scorecard.reference_time_per_task(reference, 1.0, 144.56)
    assert time_s == pytest.approx(961.244, rel=0.001)
    cost, basis, _label = scorecard.reference_api_cost(reference, 1.0)
    assert cost == pytest.approx(0.602105, rel=0.01)
    assert basis == "published_cost_times_r"
    assert reference["reference"]["output_speed_tok_s"]["value"] == 144.564
    assert sum(item["weight"]["value"] for item in reference["evals"]) == 1.0
    assert reference["reference"]["total_tasks"]["value"] == 5156


def _walk_leaves(node):
    if isinstance(node, dict):
        if "value" in node and "tag" in node:
            yield node
        for value in node.values():
            yield from _walk_leaves(value)
    elif isinstance(node, list):
        for value in node:
            yield from _walk_leaves(value)


def test_reference_leaves_carry_provenance(reference):
    leaves = list(_walk_leaves(reference))
    assert len(leaves) > 40
    for leaf in leaves:
        assert leaf["tag"] in {"VERIFIED", "COMPUTED", "UNKNOWN"}
        assert leaf["fetched_at"] == "2026-11-09"
        if leaf["tag"] in {"VERIFIED", "COMPUTED"}:
            assert leaf.get("url")
        if leaf["value"] is None:
            assert leaf.get("reason")


def test_failures_count_as_zero_and_lower_s(tmp_path, reference):
    clean = make_run(tmp_path, "clean")
    failing = make_run(tmp_path, "failing", failures=2)
    clean_score = scorecard.score_run(clean, reference, samples=20, seed=0)
    fail_score = scorecard.score_run(failing, reference, samples=20, seed=0)
    clean_time = clean_score["per_concurrency"]["1"]["primary"]["time_per_index_task_s"]
    fail_time = fail_score["per_concurrency"]["1"]["primary"]["time_per_index_task_s"]
    assert fail_time["s_ours_tok_s"] < clean_time["s_ours_tok_s"]
    assert fail_time["value"] > clean_time["value"]


def test_failed_session_counts_only_answered_requests():
    session = {
        "session_id": "s",
        "ok": False,
        "endpoint_failure": True,
        "client_invalid": False,
        "scored_output_tokens": 50,
        "answering_time_s": 5.0,
        "turns": [{"request_s": 99.0, "error": "HTTPError"}],
    }
    stats = scorecard.compute_replay_session(session)
    assert stats["answered_output_tokens"] == 50
    assert stats["answering_time_s"] == 5.0
    assert stats["speed_tok_s"] == 10.0
    derived = dict(session)
    derived.pop("answering_time_s")
    derived["turns"] = [
        {
            "request_s": 5.0,
            "error": None,
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            "shape_ok": True,
            "prompt_ok": None,
            "ttft_s": 1.0,
            "wall_s": 5.0,
            "cache_ok": True,
        }
    ]
    assert scorecard.compute_replay_session(derived)["answering_time_s"] == 5.0


def test_cached_tokens_are_priced_separately():
    reference = {
        "prices_usd_per_mtok": {
            "input": {"value": 0.30},
            "cached_input": {"value": 0.006},
            "output": {"value": 1.20},
        },
        "evals": [
            {
                "id": "x",
                "weight": {"value": 1.0},
                "input_tokens_per_task": {"value": 500_000},
                "cached_tokens_per_task": {"value": 500_000},
                "output_tokens_per_task": {"value": 1_000_000},
                "cost_per_task_usd": {"value": 0.0},
            }
        ],
    }
    cost, basis, _label = scorecard.reference_api_cost(reference, 1.0)
    assert basis == "token_formula"
    assert cost == pytest.approx(1.353)


def test_equal_weight_workload_averaging(tmp_path, reference):
    run_dir = make_run(tmp_path, "equal")
    result = scorecard.score_run(run_dir, reference, samples=20, seed=0)
    time_metric = result["per_concurrency"]["1"]["primary"]["time_per_index_task_s"]
    assert time_metric["workload_speeds_tok_s"] == {
        "1k": 100.0,
        "10k": 50.0,
        "100k": 25.0,
        "agentic": 50.0,
    }
    assert time_metric["s_ours_tok_s"] == pytest.approx(56.25)


def test_missing_sweep_cell_is_explicitly_no_data(tmp_path, reference):
    run_dir = make_run(tmp_path, "missing")
    (run_dir / "sweep" / "1k-c1.json").unlink()
    result = scorecard.score_run(run_dir, reference, samples=20, seed=0)
    block = result["per_concurrency"]["1"]
    assert block["primary"]["time_per_index_task_s"]["status"] == "NO-DATA"
    assert "1k" in block["primary"]["time_per_index_task_s"]["reason"]
    assert block["status"] == "NO-DATA"


def test_suite_null_correct_counts_wrong_but_is_reported():
    rows = [
        {
            "workload": "math",
            "c": 1,
            "task": 0,
            "task_id": "math-0",
            "repeat": 0,
            "correct": None,
            "status": "NOT-DISPATCHED",
            "prompt_tokens": 0,
            "cached_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": None,
            "request_spans_s": [],
            "tool_time_s": 0.0,
        },
        {
            "workload": "math",
            "c": 1,
            "task": 1,
            "task_id": "math-1",
            "repeat": 0,
            "correct": None,
            "status": "TRUNCATED",
            "prompt_tokens": 0,
            "cached_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": None,
            "request_spans_s": [],
            "tool_time_s": 0.0,
        },
        {
            "workload": "math",
            "c": 1,
            "task": 2,
            "task_id": "math-2",
            "repeat": 0,
            "correct": True,
            "status": "VALID",
            "prompt_tokens": 10,
            "cached_tokens": 9,
            "completion_tokens": 5,
            "reasoning_tokens": 2,
            "request_spans_s": [1.0],
            "tool_time_s": 0.0,
        },
    ]
    stats = scorecard.suite_stats(rows, 1)
    workload = stats["workloads"]["math"]
    assert workload["accuracy"] == pytest.approx(1 / 3)
    assert workload["never_dispatched"] == 1
    assert workload["truncated"] == 1


def test_faster_with_more_failures_cannot_be_better(tmp_path, reference):
    baseline = make_run(tmp_path, "base_err")
    candidate = make_run(tmp_path, "cand_err", speed_scale=0.5, failures=1)
    result = scorecard.compare_runs(candidate, baseline, reference, samples=50, seed=0)
    block = result["per_concurrency"]["1"]
    assert block["gates"]["error_rate"]["status"] == "FAIL"
    assert block["verdict"] == "WORSE(gate:error_rate)"


def test_faster_with_lower_accuracy_cannot_be_better(tmp_path, reference):
    baseline = make_run(tmp_path, "base_acc")
    candidate = make_run(tmp_path, "cand_acc", speed_scale=0.5, correct_scale=0.5)
    result = scorecard.compare_runs(candidate, baseline, reference, samples=50, seed=0)
    block = result["per_concurrency"]["1"]
    assert block["gates"]["accuracy"]["status"] == "FAIL"
    assert "accuracy" in block["verdict"]
    assert block["verdict"].startswith("WORSE(")


def test_token_profile_change_blocks_better(tmp_path, reference):
    baseline = make_run(tmp_path, "base_tok")
    candidate = make_run(tmp_path, "cand_tok", speed_scale=0.5, token_scale=1.2)
    result = scorecard.compare_runs(candidate, baseline, reference, samples=50, seed=0)
    block = result["per_concurrency"]["1"]
    assert block["gates"]["token_profile"]["status"] == "FAIL"
    assert "TOKEN-PROFILE-CHANGED" in block["gates"]["token_profile"]["reason"]
    assert block["verdict"].startswith("WORSE(gate:")


def test_equal_gates_and_faster_is_better(tmp_path, reference):
    baseline = make_run(tmp_path, "base_better")
    candidate = make_run(tmp_path, "cand_better", speed_scale=0.5)
    result = scorecard.compare_runs(candidate, baseline, reference, samples=50, seed=0)
    block = result["per_concurrency"]["1"]
    assert block["verdict"] == "BETTER"
    assert block["primary_delta"]["time_delta_s"]["value"] < 0
    assert block["primary_delta"]["self_hosted_delta_usd"]["value"] < 0
    assert block["primary_delta"]["r_joint"] is True
    assert block["primary_delta"]["aggregate_basis"] == "run wall clock"


def test_metadata_mismatch_is_not_comparable(tmp_path, reference):
    baseline = make_run(tmp_path, "base_meta")
    candidate = make_run(tmp_path, "cand_meta", speed_scale=0.5, model_revision="other")
    result = scorecard.compare_runs(candidate, baseline, reference, samples=20, seed=0)
    assert result["metadata_gate"]["status"] == "FAIL"
    assert result["per_concurrency"]["1"]["verdict"] == "NOT-COMPARABLE"


def test_bootstrap_is_deterministic(tmp_path, reference):
    baseline = make_run(tmp_path, "base_det", vary=True)
    candidate = make_run(tmp_path, "cand_det", speed_scale=0.5, vary=True)
    first = scorecard.compare_runs(candidate, baseline, reference, samples=100, seed=7)
    second = scorecard.compare_runs(candidate, baseline, reference, samples=100, seed=7)
    assert (
        first["per_concurrency"]["1"]["primary_delta"]
        == second["per_concurrency"]["1"]["primary_delta"]
    )


def test_markdown_has_primary_constraints_diagnostics(tmp_path, reference):
    run_dir = make_run(tmp_path, "md")
    result = scorecard.score_run(run_dir, reference, samples=20, seed=0)
    markdown = scorecard.render_scorecard_markdown(result)
    assert "### PRIMARY" in markdown
    assert "### CONSTRAINTS" in markdown
    assert "### DIAGNOSTICS" in markdown
    assert "not AA-measured" in markdown
    assert "ours, not AA" in markdown
    assert "5-day" in markdown
    for block in result["per_concurrency"].values():
        assert block["primary"]["time_per_index_task_s"]["label"]
        assert block["primary"]["cost_per_index_task_usd"]["api_price"]["label"]
        assert block["primary"]["cost_per_index_task_usd"]["self_hosted"]["label"]
        assert block["constraints"]["accuracy"]["label"]
        assert block["constraints"]["error_rate"]["label"]


def test_cli_writes_score_and_compare(tmp_path, reference, capsys):
    baseline = make_run(tmp_path, "cli_base")
    candidate = make_run(tmp_path, "cli_cand", speed_scale=0.5)
    out = tmp_path / "score"
    assert (
        scorecard.main(
            [
                "score",
                "--run-dir",
                str(baseline),
                "--out",
                str(out),
                "--bootstrap-samples",
                "20",
            ]
        )
        == 0
    )
    assert (out / "scorecard.json").exists()
    assert (out / "scorecard.md").exists()
    compare_out = tmp_path / "compare"
    assert (
        scorecard.main(
            [
                "compare",
                "--candidate",
                str(candidate),
                "--baseline",
                str(baseline),
                "--out",
                str(compare_out),
                "--bootstrap-samples",
                "20",
            ]
        )
        == 0
    )
    assert (compare_out / "compare.json").exists()
    assert (compare_out / "compare.md").exists()
    assert "SCORECARD" in capsys.readouterr().out


def test_cli_exit_codes_and_no_data_for_missing_inputs(tmp_path, capsys):
    assert scorecard.main([]) == 2
    assert scorecard.main(["score"]) == 2
    empty = tmp_path / "empty"
    empty.mkdir()
    out = tmp_path / "empty-scorecard"
    assert scorecard.main(["score", "--run-dir", str(empty), "--out", str(out)]) == 3
    data = json.loads((out / "scorecard.json").read_text())
    for concurrency in ("1", "10"):
        block = data["per_concurrency"][concurrency]
        assert block["status"] == "NO-DATA"
        metrics = [
            block["primary"]["time_per_index_task_s"],
            block["primary"]["cost_per_index_task_usd"]["api_price"],
            block["primary"]["cost_per_index_task_usd"]["self_hosted"],
            block["constraints"]["accuracy"],
            block["constraints"]["error_rate"],
        ]
        for metric in metrics:
            assert metric["status"] == "NO-DATA"
            assert metric["value"] is None
    assert "NO-DATA" in (out / "scorecard.md").read_text()
    compare_out = tmp_path / "empty-compare"
    assert (
        scorecard.main(
            [
                "compare",
                "--candidate",
                str(empty),
                "--baseline",
                str(empty),
                "--out",
                str(compare_out),
            ]
        )
        == 4
    )
    no_suite = make_run(tmp_path, "no_suite")
    (no_suite / "suite" / "tasks.jsonl").unlink()
    assert (
        scorecard.main(
            [
                "score",
                "--run-dir",
                str(no_suite),
                "--out",
                str(tmp_path / "no-suite-out"),
            ]
        )
        == 3
    )
    no_node = make_run(tmp_path, "no_node")
    manifest_path = no_node / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.pop("node_usd_per_hour")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert (
        scorecard.main(
            [
                "score",
                "--run-dir",
                str(no_node),
                "--out",
                str(tmp_path / "no-node-out"),
            ]
        )
        == 3
    )
    capsys.readouterr()


def test_a_c10_only_suite_still_measures_api_cost_at_c1(tmp_path, reference):
    # The session runs the suite at c=10 only. The API-price formula uses AA's
    # published per-eval cost and the token ratio, not suite rows at each
    # concurrency, so a single-concurrency suite must not make c=1 NO-DATA.
    run_dir = make_run(tmp_path, "c10suite")
    path = run_dir / "suite/tasks.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    path.write_text(
        "\n".join(json.dumps(row) for row in rows if row["c"] == 10) + "\n",
        encoding="utf-8",
    )
    result = scorecard.score_run(run_dir, reference, samples=20, seed=0)
    block = result["per_concurrency"]["1"]
    api = block["primary"]["cost_per_index_task_usd"]["api_price"]
    assert api["status"] == "MEASURED"
    assert api["value"] == pytest.approx(0.602105, rel=0.01)
    assert block["constraints"]["accuracy"]["status"] == "NO-DATA"
    out = tmp_path / "c10suite-out"
    assert scorecard.main(["score", "--run-dir", str(run_dir), "--out", str(out)]) == 0


def test_invalid_rows_do_not_enter_r_and_fail_the_suite_gate(tmp_path, reference):
    baseline = make_run(tmp_path, "invalid_base")
    candidate = make_run(tmp_path, "invalid_cand", speed_scale=0.5)

    def invalidate(row):
        if row["workload"] == "math" and row["task"] == 0:
            row.update(
                status="INVALID",
                correct=False,
                completion_tokens=100,
            )

    _rewrite_suite(candidate, invalidate)
    result = scorecard.compare_runs(candidate, baseline, reference, samples=50, seed=0)
    block = result["per_concurrency"]["1"]
    token = block["gates"]["token_profile"]
    assert token["r"] == pytest.approx(1.0)
    assert token["ci"] == pytest.approx([1.0, 1.0])
    failures = block["gates"]["suite-failures"]
    assert failures["status"] == "FAIL"
    assert failures["candidate"] == pytest.approx(1 / 8)
    assert failures["baseline"] == pytest.approx(0.0)
    assert "suite-failures" in block["verdict"]
    assert block["verdict"] != "BETTER"


def test_token_ci_excluding_one_flags_a_small_change(tmp_path, reference):
    baseline = make_run(tmp_path, "ci_base")
    candidate = make_run(tmp_path, "ci_cand", token_scale=0.97)
    result = scorecard.compare_runs(candidate, baseline, reference, samples=50, seed=0)
    token = result["per_concurrency"]["1"]["gates"]["token_profile"]
    # Class A (replay) scales 100 -> 97; class L (math/science long
    # answers) scales 50 -> 48; the weights are renormalised over the two
    # present classes.
    expected = (0.847 * 0.97 + 0.123 * 0.96) / (0.847 + 0.123)
    assert token["r"] == pytest.approx(expected)
    assert token["classes"]["A"]["r"] == pytest.approx(0.97)
    assert token["classes"]["L"]["r"] == pytest.approx(0.96)
    assert token["classes"]["C"]["status"] == "NO-DATA"
    assert token["ci"][1] < 1.0
    assert token["status"] == "FAIL"
    assert token["reason"] == "TOKEN-PROFILE-CHANGED"
    assert result["per_concurrency"]["1"]["verdict"] != "BETTER"


def test_compare_uses_the_c10_ratio_at_c1_and_labels_it(tmp_path, reference):
    baseline = make_run(tmp_path, "c10_ratio_base")
    candidate = make_run(tmp_path, "c10_ratio_cand", speed_scale=0.5)
    for run_dir in (baseline, candidate):
        path = run_dir / "suite/tasks.jsonl"
        rows = [
            json.loads(line) for line in path.read_text().splitlines() if line.strip()
        ]
        path.write_text(
            "\n".join(json.dumps(row) for row in rows if row["c"] == 10) + "\n",
            encoding="utf-8",
        )
        # c=1 is the fixed-length speed arm: it carries no natural-length
        # tokens, so the token ratio must come from the c=10 arm.
        path = run_dir / "replay" / "c1" / "summary.json"
        summary = json.loads(path.read_text())
        summary["natural_length"] = False
        path.write_text(json.dumps(summary), encoding="utf-8")
    result = scorecard.compare_runs(candidate, baseline, reference, samples=50, seed=0)
    block = result["per_concurrency"]["1"]
    token = block["gates"]["token_profile"]
    assert token["status"] == "PASS"
    assert token["r"] == pytest.approx(1.0)
    assert token["source_concurrency"] == 10
    assert "measured at c=10" in token["label"]
    candidate_api = result["candidate_scorecard"]["per_concurrency"]["1"]["primary"][
        "cost_per_index_task_usd"
    ]["api_price"]
    assert candidate_api["status"] == "MEASURED"
    assert candidate_api["source_concurrency"] == 10
    time_metric = result["candidate_scorecard"]["per_concurrency"]["1"]["primary"][
        "time_per_index_task_s"
    ]
    assert time_metric["r"] == pytest.approx(1.0)
    assert time_metric["token_ratio_source_concurrency"] == 10
    assert "measured at c=10" in time_metric["token_ratio_label"]


def test_compare_carries_the_c10_accuracy_gate_to_c1(tmp_path, reference):
    baseline = make_run(tmp_path, "acc_carry_base")
    candidate = make_run(tmp_path, "acc_carry_cand", speed_scale=0.5)
    for run_dir in (baseline, candidate):
        path = run_dir / "suite/tasks.jsonl"
        rows = [
            json.loads(line) for line in path.read_text().splitlines() if line.strip()
        ]
        path.write_text(
            "\n".join(json.dumps(row) for row in rows if row["c"] == 10) + "\n",
            encoding="utf-8",
        )
    result = scorecard.compare_runs(candidate, baseline, reference, samples=50, seed=0)
    block = result["per_concurrency"]["1"]
    accuracy = block["gates"]["accuracy"]
    assert accuracy["status"] == "PASS"
    assert accuracy["source_concurrency"] == 10
    assert "accuracy measured at c=10" in accuracy["label"]
    assert block["verdict"] == "BETTER"
    out = tmp_path / "acc-carry-compare"
    assert (
        scorecard.main(
            [
                "compare",
                "--candidate",
                str(candidate),
                "--baseline",
                str(baseline),
                "--out",
                str(out),
                "--bootstrap-samples",
                "20",
            ]
        )
        == 0
    )


def test_compare_accuracy_stays_not_comparable_without_suite_rows(tmp_path, reference):
    baseline = make_run(tmp_path, "acc_none_base")
    candidate = make_run(tmp_path, "acc_none_cand", speed_scale=0.5)
    for run_dir in (baseline, candidate):
        (run_dir / "suite/tasks.jsonl").write_text("", encoding="utf-8")
    result = scorecard.compare_runs(candidate, baseline, reference, samples=50, seed=0)
    accuracy = result["per_concurrency"]["1"]["gates"]["accuracy"]
    assert accuracy["status"] == "NOT-COMPARABLE"
    assert "no rows at any concurrency" in accuracy["reason"]


def test_cli_exit_4_for_worse_compare(tmp_path):
    baseline = make_run(tmp_path, "exit_base")
    candidate = make_run(tmp_path, "exit_cand", speed_scale=0.5, correct_scale=0.5)
    out = tmp_path / "worse-compare"
    assert (
        scorecard.main(
            [
                "compare",
                "--candidate",
                str(candidate),
                "--baseline",
                str(baseline),
                "--out",
                str(out),
                "--bootstrap-samples",
                "20",
            ]
        )
        == 4
    )
    data = json.loads((out / "compare.json").read_text())
    assert data["per_concurrency"]["1"]["verdict"].startswith("WORSE")


def test_cli_aa_missing_inputs_exit_3(tmp_path):
    empty = tmp_path / "aa-empty"
    empty.mkdir()
    out = tmp_path / "aa-empty-out"
    assert (
        scorecard.main(
            [
                "aa",
                "--run-a",
                str(empty),
                "--run-b",
                str(empty),
                "--out",
                str(out),
                "--bootstrap-samples",
                "20",
            ]
        )
        == 3
    )
    data = json.loads((out / "aa-calibration.json").read_text())
    for block in data["per_concurrency"].values():
        assert block["status"] != "MEASURED"


def test_reference_cost_fallback_uses_published_cost(reference):
    cost, basis, label = scorecard.reference_api_cost(reference, 1.0)
    assert basis == "published_cost_times_r"
    assert "per-eval input/cached tokens not published" in label
    assert cost == pytest.approx(0.60212)


def make_manifest_run(tmp_path: Path, name: str) -> Path:
    """Build the sweep driver's cells/ + sweep-manifest.json layout."""
    run_dir = make_run(tmp_path, name)
    for path in (run_dir / "sweep").glob("*.json"):
        path.unlink()
    cell_paths = []
    for concurrency in (1, 10):
        for workload in ("1k", "10k", "100k"):
            path = _write_cell(run_dir, workload, concurrency, subdir="cells")
            cell_paths.append(f"cells/{path.name}")
    diagnostic = _write_cell(run_dir, "1k", 4, subdir="cells")
    cell_paths.append(f"cells/{diagnostic.name}")
    manifest = json.loads((run_dir / "manifest.json").read_text())
    manifest.pop("node_usd_per_hour", None)
    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    sweep_manifest = {
        "schema_version": 1,
        "run_id": name,
        "model": manifest["model"],
        "model_revision": manifest["model_revision"],
        "sampling_profile": manifest["sampling_profile"],
        "node_usd_per_hour": 2.0,
        "headline_concurrency": 10,
        "cells": cell_paths,
    }
    (run_dir / "sweep" / "sweep-manifest.json").write_text(
        json.dumps(sweep_manifest), encoding="utf-8"
    )
    return run_dir


def test_sweep_manifest_layout_and_node_price_fallback(tmp_path, reference):
    run_dir = make_manifest_run(tmp_path, "manifest_layout")
    result = scorecard.score_run(run_dir, reference, samples=20, seed=0)
    assert set(result["per_concurrency"]) == {"1", "10"}
    block = result["per_concurrency"]["1"]
    assert block["primary"]["time_per_index_task_s"]["status"] == "MEASURED"
    self_metric = block["primary"]["cost_per_index_task_usd"]["self_hosted"]
    assert self_metric["status"] == "MEASURED"
    assert self_metric["node_usd_per_hour"] == 2.0
    assert block["status"] == "MEASURED"


def test_sweep_manifest_missing_listed_cell_is_no_data(tmp_path, reference):
    run_dir = make_manifest_run(tmp_path, "manifest_missing_cell")
    (run_dir / "sweep" / "cells" / "1k-c1.json").unlink()
    result = scorecard.score_run(run_dir, reference, samples=20, seed=0)
    assert any("missing sweep cell" in error for error in result["errors"])
    block = result["per_concurrency"]["1"]
    assert block["primary"]["time_per_index_task_s"]["status"] == "NO-DATA"
    assert block["status"] == "NO-DATA"


def test_failed_request_without_duration_stays_zero():
    cell = {
        "workload": "1k",
        "concurrency": 1,
        "wall_clock_s": 40.0,
        "requests": [
            {
                "request_id": f"p{index}",
                "output_tokens": None if index >= 2 else 1000,
                "duration_s": None if index >= 2 else 10.0,
                "ok": index < 2,
                "error_kind": None if index < 2 else "http_5xx",
                "endpoint_failure": index >= 2,
            }
            for index in range(4)
        ],
    }
    stats = scorecard.compute_sweep_cell(cell)
    assert stats["median_speed_tok_s"] == pytest.approx(50.0)
    assert stats["endpoint_failures"] == 2
    assert stats["missing_failure_durations"] == 2


def _update_manifest(run_dir: Path, **fields) -> None:
    path = run_dir / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest.update(fields)
    path.write_text(json.dumps(manifest), encoding="utf-8")


def _rewrite_suite(run_dir: Path, mutate) -> None:
    path = run_dir / "suite" / "tasks.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for row in rows:
        mutate(row)
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def test_replay_aggregate_uses_the_run_wall_clock():
    sessions = [
        {
            "session_id": str(index),
            "ok": True,
            "answered_output_tokens": 5000,
            "answering_time_s": 100.0,
            "started_at": 0.0,
            "ended_at": 100.0,
        }
        for index in range(10)
    ]
    stats = scorecard.compute_replay_stats(sessions, wall_clock_s=100.0)
    assert stats["median_speed_tok_s"] == pytest.approx(50.0)
    assert stats["aggregate_speed_tok_s"] == pytest.approx(500.0)
    assert stats["aggregate_basis"] == "run_wall_clock"
    from_timestamps = scorecard.compute_replay_stats(sessions)
    assert from_timestamps["aggregate_speed_tok_s"] == pytest.approx(500.0)
    without_wall = [
        {
            "session_id": str(index),
            "ok": True,
            "answered_output_tokens": 5000,
            "answering_time_s": 100.0,
        }
        for index in range(10)
    ]
    missing = scorecard.compute_replay_stats(without_wall)
    assert missing["aggregate_speed_tok_s"] is None


def _mark_client_failures(cell: dict, count: int) -> dict:
    for request in cell["requests"][:count]:
        request.update(
            ok=False,
            output_tokens=None,
            error_kind="http_4xx",
            endpoint_failure=False,
        )
    return cell


def test_sweep_client_failure_invalidates_s_and_exits_3(tmp_path, reference):
    run_dir = make_run(tmp_path, "client_sweep")
    path = run_dir / "sweep" / "1k-c1.json"
    cell = json.loads(path.read_text())
    cell["requests"].append(
        {
            "request_id": "client",
            "output_tokens": None,
            "duration_s": 10.0,
            "ok": False,
            "error_kind": "http_4xx",
            "endpoint_failure": False,
        }
    )
    cell["wall_clock_s"] += 10.0
    path.write_text(json.dumps(cell), encoding="utf-8")
    result = scorecard.score_run(run_dir, reference, samples=20, seed=0)
    block = result["per_concurrency"]["1"]
    assert block["primary"]["time_per_index_task_s"]["status"] == "NO-DATA"
    assert (
        "INVALID(client-failures)"
        in block["primary"]["time_per_index_task_s"]["reason"]
    )
    assert (
        block["primary"]["cost_per_index_task_usd"]["self_hosted"]["status"]
        == "NO-DATA"
    )
    out = tmp_path / "client-sweep-out"
    assert scorecard.main(["score", "--run-dir", str(run_dir), "--out", str(out)]) == 3


def test_replay_client_failure_invalidates_s(tmp_path, reference):
    run_dir = make_run(tmp_path, "client_replay")
    path = run_dir / "replay" / "c1" / "sessions.jsonl"
    sessions = [
        json.loads(line) for line in path.read_text().splitlines() if line.strip()
    ]
    sessions[0].update(ok=False, client_invalid=True)
    path.write_text(
        "\n".join(json.dumps(session) for session in sessions) + "\n",
        encoding="utf-8",
    )
    result = scorecard.score_run(run_dir, reference, samples=20, seed=0)
    time_metric = result["per_concurrency"]["1"]["primary"]["time_per_index_task_s"]
    assert time_metric["status"] == "NO-DATA"
    assert "agentic@1" in time_metric["reason"]
    assert "INVALID(client-failures)" in time_metric["reason"]


def test_slower_candidate_with_4xx_is_not_better(tmp_path, reference):
    baseline = make_run(tmp_path, "client_base")
    candidate = make_run(tmp_path, "client_cand", speed_scale=1.03, vary=True)
    for concurrency in (1, 10):
        for workload in ("1k", "10k", "100k"):
            path = candidate / "sweep" / f"{workload}-c{concurrency}.json"
            cell = json.loads(path.read_text())
            order = sorted(
                range(len(cell["requests"])),
                key=lambda index: cell["requests"][index]["duration_s"],
                reverse=True,
            )
            for index in order[: len(order) // 2]:
                cell["requests"][index].update(
                    ok=False,
                    output_tokens=None,
                    error_kind="http_4xx",
                    endpoint_failure=False,
                )
            path.write_text(json.dumps(cell), encoding="utf-8")
    result = scorecard.compare_runs(candidate, baseline, reference, samples=50, seed=0)
    block = result["per_concurrency"]["1"]
    assert block["gates"]["client-failures"]["status"] == "FAIL"
    assert block["verdict"].startswith("WORSE(")
    assert "client-failures" in block["verdict"]


def test_six_4xx_in_one_cell_fail_the_client_gate(tmp_path, reference):
    baseline = make_run(tmp_path, "client_cell_base")
    candidate = make_run(tmp_path, "client_cell_cand", speed_scale=1.03)
    requests = []
    for index in range(16):
        ok = index >= 6
        requests.append(
            {
                "request_id": f"run0-p{index}",
                "output_tokens": 1000 if ok else None,
                "duration_s": 10.0,
                "ok": ok,
                "error_kind": None if ok else "http_4xx",
                "endpoint_failure": False,
            }
        )
    cell = {
        "workload": "100k",
        "concurrency": 1,
        "wall_clock_s": 160.0,
        "requests": requests,
    }
    (candidate / "sweep" / "100k-c1.json").write_text(
        json.dumps(cell), encoding="utf-8"
    )
    scored = scorecard.score_run(candidate, reference, samples=20, seed=0)
    assert (
        scored["per_concurrency"]["1"]["primary"]["time_per_index_task_s"]["status"]
        == "NO-DATA"
    )
    result = scorecard.compare_runs(candidate, baseline, reference, samples=50, seed=0)
    block = result["per_concurrency"]["1"]
    assert block["gates"]["client-failures"]["candidate"] == 6
    assert block["gates"]["client-failures"]["baseline"] == 0
    assert block["gates"]["client-failures"]["status"] == "FAIL"
    assert "client-failures" in block["verdict"]
    assert block["verdict"] != "BETTER"


def test_client_side_sweep_failures_are_excluded_from_s():
    cell = {
        "workload": "1k",
        "concurrency": 1,
        "wall_clock_s": 40.0,
        "requests": [
            {
                "request_id": "a",
                "ok": True,
                "output_tokens": 1000,
                "duration_s": 10.0,
                "endpoint_failure": False,
            },
            {
                "request_id": "b",
                "ok": True,
                "output_tokens": 1000,
                "duration_s": 10.0,
                "endpoint_failure": False,
            },
            {
                "request_id": "c",
                "ok": False,
                "output_tokens": None,
                "duration_s": 10.0,
                "error_kind": "shape_miss",
                "endpoint_failure": False,
            },
            {
                "request_id": "d",
                "ok": False,
                "output_tokens": None,
                "duration_s": 10.0,
                "error_kind": "http_500",
                "endpoint_failure": True,
            },
        ],
    }
    stats = scorecard.compute_sweep_cell(cell)
    assert stats["median_speed_tok_s"] == pytest.approx(100.0)
    assert stats["client_invalid"] == 1
    assert len(stats["speeds"]) == 3


def test_cap_hit_pairs_are_excluded_from_r_and_block_verdict(tmp_path, reference):
    baseline = make_run(tmp_path, "base_cap")
    candidate = make_run(tmp_path, "cand_cap", speed_scale=0.5)

    def cap_candidate(row):
        if row["workload"] == "math" and row["task"] == 0:
            row["completion_tokens"] = 100
            row["cap_hit"] = True

    def cap_baseline(row):
        if row["workload"] == "science" and row["task"] == 1:
            row["completion_tokens"] = 100
            row["finish_reason"] = "length"

    _rewrite_suite(candidate, cap_candidate)
    _rewrite_suite(baseline, cap_baseline)
    result = scorecard.compare_runs(candidate, baseline, reference, samples=50, seed=0)
    block = result["per_concurrency"]["1"]
    token = block["gates"]["token_profile"]
    assert token["r"] == pytest.approx(1.0)
    assert token["cap_hit_rate_candidate"] == pytest.approx(1 / 8)
    assert token["cap_hit_rate_baseline"] == pytest.approx(1 / 8)
    assert token["cap_hit_excluded_pairs"] == 2
    assert token["status"] == "NOT-COMPARABLE"
    assert "cap-hit" in token["reason"]
    assert block["verdict"] == "NOT-COMPARABLE(token-ratio)"
    assert "class-weighted" in token["label"]
    assert "NOT-AA-INDEX" in token["label"]


def test_capped_agentic_turn_drops_later_turns_from_class_a(tmp_path, reference):
    baseline = make_run(tmp_path, "agentic_cap_base")
    candidate = make_run(tmp_path, "agentic_cap_cand", speed_scale=0.5)

    def rewrite(run_dir, mutate):
        for concurrency in (1, 10):
            path = run_dir / "replay" / f"c{concurrency}" / "sessions.jsonl"
            sessions = [
                json.loads(line)
                for line in path.read_text().splitlines()
                if line.strip()
            ]
            for session in sessions:
                mutate(session)
            path.write_text(
                "\n".join(json.dumps(session) for session in sessions) + "\n",
                encoding="utf-8",
            )

    def turns(tokens, capped_turn=None):
        return [
            {
                "turn": index,
                "completion_tokens": value,
                "cap_hit": index == capped_turn,
            }
            for index, value in enumerate(tokens)
        ]

    rewrite(
        candidate,
        lambda session: session.update(
            turns=(
                turns([10, 20, 777], capped_turn=1)
                if session["session_id"] == "s0"
                else turns([10, 20, 999])
            )
        ),
    )
    rewrite(baseline, lambda session: session.update(turns=turns([10, 20, 999])))
    result = scorecard.compare_runs(candidate, baseline, reference, samples=20, seed=0)
    token = result["per_concurrency"]["1"]["gates"]["token_profile"]
    assert token["classes"]["A"]["r"] == pytest.approx(1.0)
    assert token["agentic_capped_sessions"] == 1
    assert token["agentic_cap_hit_excluded_turns"] == 2
    assert token["agentic_paired_turns"] == 10
    assert token["status"] == "PASS"


def test_class_a_without_agentic_pairs_is_not_comparable(tmp_path, reference):
    baseline = make_run(tmp_path, "no_agentic_base")
    candidate = make_run(tmp_path, "no_agentic_cand", speed_scale=0.5)
    for run_dir in (baseline, candidate):
        for concurrency in (1, 10):
            path = run_dir / "replay" / f"c{concurrency}" / "summary.json"
            summary = json.loads(path.read_text())
            summary["natural_length"] = False
            path.write_text(json.dumps(summary), encoding="utf-8")
    result = scorecard.compare_runs(candidate, baseline, reference, samples=20, seed=0)
    block = result["per_concurrency"]["1"]
    token = block["gates"]["token_profile"]
    assert token["status"] == "NOT-COMPARABLE"
    assert token["reason"] == "token-ratio: no agentic data"
    assert token["classes"]["A"]["status"] == "NO-DATA"
    assert block["verdict"] == "NOT-COMPARABLE(token-ratio)"
    markdown = scorecard.render_compare_markdown(result)
    assert "Token ratio by class" in markdown
    assert "| A |" in markdown


def test_natural_length_arm_beside_the_speed_arms_supplies_class_a(tmp_path, reference):
    """The session's fixed-length arms keep the speed; its natural-length arm
    at c=10 is the class-A token source (without it, NOT-COMPARABLE above)."""
    baseline = make_run(tmp_path, "arms_base")
    candidate = make_run(tmp_path, "arms_cand")
    for run_dir in (baseline, candidate):
        for concurrency in (1, 10):
            path = run_dir / "replay" / f"c{concurrency}" / "summary.json"
            summary = json.loads(path.read_text())
            summary["natural_length"] = False
            path.write_text(json.dumps(summary), encoding="utf-8")
    for run_dir, scale in ((baseline, 1.0), (candidate, 0.9)):
        natural = tmp_path / f"{run_dir.name}-natural"
        _write_replay(natural, 10, speed_scale=5.0, token_scale=scale)
        (natural / "replay" / "c10").rename(run_dir / "replay" / "natural-c10")

    replay, errors = scorecard.load_replay(baseline / "replay")
    assert errors == []
    assert replay[10]["natural_length"] is True
    assert replay[10]["token_source"] == "natural-length arm"
    assert replay[10]["median_speed_tok_s"] == pytest.approx(
        AGENTIC_OUTPUT / AGENTIC_TIME
    )
    assert replay[1]["natural_length"] is False

    result = scorecard.compare_runs(candidate, baseline, reference, samples=20, seed=0)
    token = result["per_concurrency"]["10"]["gates"]["token_profile"]
    assert token["classes"]["A"]["status"] == "MEASURED"
    assert token["classes"]["A"]["r"] == pytest.approx(0.9)


def test_pairing_uses_task_id_not_dataset_index(tmp_path, reference):
    baseline = make_run(tmp_path, "id_base")
    candidate = make_run(tmp_path, "id_cand", token_scale=1.2)

    def reverse_task_index(row):
        row["task"] = 3 - row["task"]

    _rewrite_suite(candidate, reverse_task_index)
    result = scorecard.compare_runs(candidate, baseline, reference, samples=20, seed=0)
    token = result["per_concurrency"]["1"]["gates"]["token_profile"]
    assert token["r"] == pytest.approx(1.2)
    assert token["paired_tasks"] == 8
    assert token["cap_hit_excluded_pairs"] == 0


def test_missing_task_id_is_not_comparable(tmp_path, reference):
    run_dir = make_run(tmp_path, "no_task_id")

    def drop_one_id(row):
        if row["workload"] == "math" and row["task"] == 0:
            row.pop("task_id")

    _rewrite_suite(run_dir, drop_one_id)
    result = scorecard.score_run(run_dir, reference, samples=20, seed=0)
    assert any("task_id" in error for error in result["errors"])
    assert (
        result["per_concurrency"]["1"]["constraints"]["accuracy"]["status"] == "NO-DATA"
    )


def test_aa_calibration_reports_flip_rate_and_margin(tmp_path):
    run_a = make_run(tmp_path, "aa_first")
    run_b = make_run(tmp_path, "aa_second", correct_scale=0.5)
    calibration = scorecard.aa_calibration(run_a, run_b, samples=200, seed=0)
    block = calibration["per_concurrency"]["1"]
    assert block["status"] == "MEASURED"
    assert block["pairs"] == 8
    assert block["flips"] == 4
    assert block["flip_rate"] == pytest.approx(0.5)
    assert block["p95_abs_delta"] is not None
    assert block["signed_delta_p2_5"] <= block["signed_delta_p50"]
    assert block["signed_delta_p50"] <= block["signed_delta_p97_5"]
    assert block["mean_signed_delta"] == pytest.approx(0.0, abs=0.1)
    assert block["margin_pts"] == pytest.approx(
        max(0.02, (1.645 + 1.645) * block["se"])
    )
    assert "NOT-AA-INDEX" in calibration["label"]


def test_aa_calibration_carries_c10_to_c1_and_exits_zero(tmp_path):
    run_a = make_run(tmp_path, "aa_c10_first")
    run_b = make_run(tmp_path, "aa_c10_second", correct_scale=0.5)
    for run_dir in (run_a, run_b):
        path = run_dir / "suite/tasks.jsonl"
        rows = [
            json.loads(line) for line in path.read_text().splitlines() if line.strip()
        ]
        path.write_text(
            "\n".join(json.dumps(row) for row in rows if row["c"] == 10) + "\n",
            encoding="utf-8",
        )
    out = tmp_path / "aa-c10-out"
    assert (
        scorecard.main(
            [
                "aa",
                "--run-a",
                str(run_a),
                "--run-b",
                str(run_b),
                "--out",
                str(out),
                "--bootstrap-samples",
                "50",
            ]
        )
        == 0
    )
    data = json.loads((out / "aa-calibration.json").read_text())
    block = data["per_concurrency"]["1"]
    assert block["status"] == "MEASURED"
    assert block["source_concurrency"] == 10
    assert "A/A measured at c=10" in block["label"]
    assert block["margin_pts"] > 0
    assert block["minimum_detectable_drop_pts"] > 0


def test_aa_margin_holds_five_percent_false_fail():
    n = 340
    for flip_rate in (0.05, 0.10, 0.15, 0.20):
        null = scorecard.aa_null_distribution(flip_rate, n, 2000, 0)
        margin = null["margin_pts"]
        assert null["expected_false_fail"] <= 0.06
        assert null["minimum_detectable_drop_pts"] > 0
        rng = random.Random(11)
        failures = 0
        trials = 300
        for trial in range(trials):
            baseline = {}
            candidate = {}
            for index in range(n):
                before = rng.random() < 0.5
                after = (not before) if rng.random() < flip_rate else before
                baseline[(index,)] = before
                candidate[(index,)] = after
            result = scorecard.bootstrap_accuracy_delta(candidate, baseline, 300, trial)
            failures += result["lower"] < -margin
        assert failures / trials <= 0.08


def test_compare_accuracy_margin_is_calibrated_or_explicitly_not(tmp_path, reference):
    baseline = make_run(tmp_path, "base_margin")
    candidate = make_run(tmp_path, "cand_margin", speed_scale=0.5)
    uncalibrated = scorecard.compare_runs(
        candidate, baseline, reference, samples=50, seed=0
    )
    gate = uncalibrated["per_concurrency"]["1"]["gates"]["accuracy"]
    assert gate["margin"] == pytest.approx(0.02)
    assert gate["margin_label"].startswith("margin uncalibrated (no A/A)")
    assert "expected A/A false-fail" in gate["margin_label"]
    calibrated = scorecard.compare_runs(
        candidate,
        baseline,
        reference,
        samples=50,
        seed=0,
        aa_calibration_data={
            "per_concurrency": {
                "1": {"p95_abs_delta": 0.05},
                "10": {"p95_abs_delta": 0.05},
            }
        },
    )
    gate = calibrated["per_concurrency"]["1"]["gates"]["accuracy"]
    assert gate["margin"] == pytest.approx(0.05)
    assert "A/A-calibrated margin 5.00 pts" in gate["margin_label"]
    by_flip_rate = scorecard.compare_runs(
        candidate,
        baseline,
        reference,
        samples=200,
        seed=0,
        aa_flip_rate=0.5,
        aa_pairs=8,
    )
    gate = by_flip_rate["per_concurrency"]["1"]["gates"]["accuracy"]
    expected = scorecard.aa_null_distribution(0.5, 8, 200, 0)["margin_pts"]
    assert gate["margin"] == pytest.approx(expected)
    assert "flip rate 0.5000" in gate["margin_label"]


def test_every_suite_derived_number_is_not_aa_index(tmp_path, reference):
    run_dir = make_run(tmp_path, "labels")
    result = scorecard.score_run(run_dir, reference, samples=20, seed=0)
    block = result["per_concurrency"]["1"]
    accuracy = block["constraints"]["accuracy"]
    assert "NOT-AA-INDEX" in accuracy["label"]
    for workload in accuracy["workloads"].values():
        assert "NOT-AA-INDEX" in workload["label"]
    per_workload = [item["accuracy"] for item in accuracy["workloads"].values()]
    assert accuracy["value"] == pytest.approx(sum(per_workload) / len(per_workload))
    time_metric = block["primary"]["time_per_index_task_s"]
    assert "NOT-AA-INDEX" in time_metric["token_ratio_label"]
    assert "NOT-AA-INDEX" in block["diagnostics"]["suite_wall_per_task_s_label"]
    assert block["diagnostics"]["suite_cap_hit_rate"] == 0.0


def test_cli_aa_mode(tmp_path, capsys):
    run_a = make_run(tmp_path, "cli_aa_first")
    run_b = make_run(tmp_path, "cli_aa_second", correct_scale=0.5)
    out = tmp_path / "aa-calibration"
    assert (
        scorecard.main(
            [
                "aa",
                "--run-a",
                str(run_a),
                "--run-b",
                str(run_b),
                "--out",
                str(out),
                "--bootstrap-samples",
                "50",
            ]
        )
        == 0
    )
    data = json.loads((out / "aa-calibration.json").read_text())
    assert data["per_concurrency"]["1"]["flip_rate"] == pytest.approx(0.5)
    assert "A/A calibration" in capsys.readouterr().out


def test_dataset_and_subset_hashes_gate_when_recorded(tmp_path, reference):
    baseline = make_run(tmp_path, "hash_base")
    candidate = make_run(tmp_path, "hash_cand", speed_scale=0.5)
    _update_manifest(baseline, dataset_hashes={"math": "a"}, task_subset_hash="s1")
    _update_manifest(candidate, dataset_hashes={"math": "a"}, task_subset_hash="s1")
    result = scorecard.compare_runs(candidate, baseline, reference, samples=20, seed=0)
    assert result["metadata_gate"]["status"] == "PASS"
    assert result["task_set_gate"]["status"] == "PASS"
    _update_manifest(candidate, task_subset_hash="s2")
    result = scorecard.compare_runs(candidate, baseline, reference, samples=20, seed=0)
    assert result["metadata_gate"]["status"] == "PASS"
    assert result["task_set_gate"]["status"] == "FAIL"
    assert "task_subset_hash differs" in result["task_set_gate"]["reason"]
    assert result["per_concurrency"]["1"]["verdict"] == "NOT-COMPARABLE(task-set)"
    _update_manifest(candidate, dataset_hashes={"math": "b"}, task_subset_hash="s1")
    result = scorecard.compare_runs(candidate, baseline, reference, samples=20, seed=0)
    assert "dataset_hashes differs" in result["task_set_gate"]["reason"]
    manifest_path = candidate / "manifest.json"
    candidate_manifest = json.loads(manifest_path.read_text())
    candidate_manifest.pop("task_subset_hash")
    manifest_path.write_text(json.dumps(candidate_manifest), encoding="utf-8")
    result = scorecard.compare_runs(candidate, baseline, reference, samples=20, seed=0)
    assert "task_subset_hash missing" in result["task_set_gate"]["reason"]


def test_cli_compare_reads_aa_calibration(tmp_path):
    baseline = make_run(tmp_path, "cli_margin_base")
    candidate = make_run(tmp_path, "cli_margin_cand", speed_scale=0.5)
    calibration_path = tmp_path / "calibration.json"
    calibration_path.write_text(
        json.dumps(
            {
                "per_concurrency": {
                    "1": {"p95_abs_delta": 0.05},
                    "10": {"p95_abs_delta": 0.05},
                }
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "cli_margin_out"
    assert (
        scorecard.main(
            [
                "compare",
                "--candidate",
                str(candidate),
                "--baseline",
                str(baseline),
                "--out",
                str(out),
                "--aa-calibration",
                str(calibration_path),
                "--bootstrap-samples",
                "20",
            ]
        )
        == 0
    )
    data = json.loads((out / "compare.json").read_text())
    gate = data["per_concurrency"]["1"]["gates"]["accuracy"]
    assert gate["margin"] == pytest.approx(0.05)
    assert "A/A-calibrated" in gate["margin_label"]


def test_sweep_error_kind_vocabulary():
    assert scorecard.classify_error_kind("timeout") == "endpoint"
    assert scorecard.classify_error_kind("network") == "endpoint"
    assert scorecard.classify_error_kind("http_408") == "endpoint"
    assert scorecard.classify_error_kind("http_429") == "endpoint"
    assert scorecard.classify_error_kind("http_5xx") == "endpoint"
    assert scorecard.classify_error_kind("http_4xx") == "client"
    assert scorecard.classify_error_kind("shape_miss") == "client"
    assert scorecard.classify_error_kind("missing_usage") == "client"
