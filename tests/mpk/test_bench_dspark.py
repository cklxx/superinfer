"""Black-box CLI/report tests; authored observation data tests arithmetic, never an engine substitute."""

from __future__ import annotations

import copy
import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/bench-dspark.sh"


def invoke(tmp_path: Path, *args: str) -> tuple[subprocess.CompletedProcess, list[dict]]:
    runs = tmp_path / "runs"
    env = {**os.environ, "TMPDIR": "/data/tmp", "RUNS": str(runs), "CUDA_VISIBLE_DEVICES": "",
           "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    done = subprocess.run([str(SCRIPT), *args], cwd=ROOT, capture_output=True, text=True, env=env, timeout=1800)
    paths = sorted(runs.glob("bench-dspark-*/report.jsonl"), key=lambda p: p.stat().st_mtime_ns)
    reports = [json.loads(line) for line in paths[-1].read_text().splitlines()] if paths else []
    console = max(runs.glob("bench-dspark-*/console.txt"), key=lambda p: p.stat().st_mtime_ns)
    assert console.read_text().splitlines()[-1] == done.stdout.splitlines()[-1]
    assert sum(line.startswith("DSPARK-BENCH: ") for line in done.stdout.splitlines()) == 1
    return done, reports


def observations() -> dict:
    """Small, explicitly authored step logs: one rejected prefix, then matching drafts; no runtime is mocked."""
    protocol = {"batch": 1, "prompt": 4, "out": 11, "sampling": "greedy", "warmup": 0, "reps": 1, "first_ids": 11}
    layouts = []
    for world in (1, 8):
        modes = []
        for mode, k in [("spec_fixed", k) for k in (1, 2, 4, 8)] + [("spec_confidence", 8)]:
            count, steps = 1, []
            while count < protocol["out"]:
                length = min(k if mode == "spec_fixed" else 2, protocol["out"] - count - 1)
                accepted = length if steps else 0
                draft = [9] * length
                if length and not steps:
                    draft[0] = 8
                step = {"draft_ids": draft, "target_ids": [9] * (length + 1), "confidences": [0.9] * k,
                        "accepted_tokens": accepted, "duration_ms": 2.0, "collectives": 0 if world == 1 else 92 + k,
                        "expert_ids": {str(layer): [list(range(row, row + 6)) for row in range(length + 1)]
                                       for layer in range(40)}}
                if mode == "spec_confidence":
                    step["measured_step_ms_by_L"] = [1.0, 1.1, 1.2] + [100.0] * 6
                steps.append(step)
                count += accepted + 1
            rep = {"base_ids": [9] * protocol["out"], "output_ids": [9] * protocol["out"],
                   "ttft_ms": 1.0, "steps": steps}
            modes.append({"mode": mode, "draft_tokens": k, "reps": [rep]})
        layouts.append({"world": world, "modes": modes})
    return {"engine": "mpk", "runtime": "mirage", "dtype": "bf16", "weights": "w4a8", "measured_on": "device",
            "protocol": protocol, "layouts": layouts}


def record_args(tmp_path: Path, data: dict) -> list[str]:
    path = tmp_path / "observations.json"
    path.write_text(json.dumps(data))
    return ["--observations", str(path), "--prompt", "4", "--out", "11", "--warmup", "0", "--reps", "1"]


def test_dspark_dry_run_measures_real_cpu_layouts_and_keeps_device_fields_unobserved(tmp_path: Path) -> None:
    done, reports = invoke(tmp_path, "--dry-run", "--prompt", "4", "--out", "3", "--warmup", "0", "--reps", "1")
    assert done.returncode == 0, done.stdout[-4000:]
    assert [r["world"] for r in reports] == [1, 8]
    last = done.stdout.splitlines()[-1]
    assert last.startswith("DSPARK-BENCH: PASS mpk/cpu bf16 activations, w4a8 weights, fixed k=1,2,4,8")
    assert "variable cap=8" in last and "1 card unsharded" in last and "8 cards (8, 8, 8)" in last
    assert "alpha_us=34.68 read from report JSON" in last and "n/a" in last
    assert "on-card step:" in done.stdout and "--observations FILE" in done.stdout
    assert "policy | 1 card | 8 cards" in done.stdout
    for report, collectives in zip(reports, [0, 81], strict=True):
        assert report["runtime"] == report["base"]["runtime"] == "cpu"
        assert report["base"]["decode_tok_s"] > 0 and report["base"]["itl_p50_ms"] > 0
        assert report["base"]["mode"] == "base" and report["base"]["spec_method"] is None
        assert report["base"]["peak_hbm_bytes"] is None and report["measured_on"] == "cpu"
        assert report["spec_release_collectives_per_token"] == collectives
        assert report["spec_release_collective_ms_per_token"] == pytest.approx(collectives * 34.68 / 1000)
        assert report["alpha_us"] == report["alpha_measurement"]["alpha_us"] == 34.68
        assert report["spec_topk"] == 6 and report["spec_experts"] == 384
        assert report["alpha_measurement"]["scope"].startswith("measured NCCL alpha")
        assert [s["draft_tokens"] for s in report["spec_fixed"]] == [1, 2, 4, 8]
        for spec in report["spec_fixed"] + [report["spec_confidence"]]:
            for key in ("accepted_tokens_per_step", "verified_tokens", "rejected_tokens", "verification_steps",
                        "spec_expert_token_pairs", "spec_unique_experts", "spec_wasted_expert_token_pairs",
                        "spec_decode_ms", "spec_ms_per_accepted_token", "spec_acceptance_rate",
                        "spec_collectives_per_step", "spec_collective_ms_per_step"):
                assert spec[key] is None, key
            assert spec["spec_on_card_step"] and spec["spec_method"] == "dspark"


def test_dspark_cli_counts_real_records_and_folds_only_the_recorded_collectives(tmp_path: Path) -> None:
    data = observations()
    done, reports = invoke(tmp_path, *record_args(tmp_path, data))
    assert done.returncode == 0, done.stdout[-4000:]
    assert "recorded device steps" in done.stdout.splitlines()[-1]
    for report, layout in zip(reports, data["layouts"], strict=True):
        modes = report["spec_fixed"] + [report["spec_confidence"]]
        for mode, source in zip(modes, layout["modes"], strict=True):
            assert mode["draft_tokens"] == source["draft_tokens"]
            steps = source["reps"][0]["steps"]
            verified = sum(len(s["draft_ids"]) for s in steps)
            accepted = sum(s["accepted_tokens"] for s in steps)
            assert mode["verification_steps"] == len(steps)
            assert mode["verified_tokens"] == verified
            assert mode["rejected_tokens"] == verified - accepted
            assert mode["accepted_tokens_per_step"] == accepted / len(steps)
            assert mode["spec_acceptance_rate"] == accepted / verified
            assert mode["spec_tokens_per_step"] == 10 / len(steps)
            assert mode["spec_expert_token_pairs"] == (verified + len(steps)) * 6 * 40
            assert mode["spec_wasted_expert_token_pairs"] == (verified - accepted) * 6 * 40
            assert mode["spec_decode_ms"] == 2 * len(steps)
            assert mode["spec_ms_per_accepted_token"] == 2 * len(steps) / accepted
            assert mode["spec_ms_per_committed_token"] == 2 * len(steps) / 10
            assert mode["decode_tok_s"] == round(10000 / (2 * len(steps)), 2)
            assert mode["spec_collectives_per_step"] == steps[0]["collectives"]
            assert mode["spec_collective_ms_per_step"] == pytest.approx(steps[0]["collectives"] * 34.68 / 1000)
            assert mode["spec_collective_ms_per_accepted_token"] == pytest.approx(
                sum(s["collectives"] for s in steps) * 34.68 / 1000 / accepted)
            for fanout, step in zip(mode["spec_steps"], steps, strict=True):
                assert sum(fanout["expert_token_pairs_by_rank"]) == fanout["expert_token_pairs"]
                assert fanout["target_rows"] == len(step["draft_ids"]) + 1
                assert set(fanout["unique_experts_by_layer"].values()) == {fanout["target_rows"] + 5}
            assert sum(row["verification_steps"] for row in mode["spec_by_k"].values()) == len(steps)
            assert sum(row["spec_expert_token_pairs"] for row in mode["spec_by_k"].values()) == mode["spec_expert_token_pairs"]
            assert mode["spec_ids_equal_base"] is True
        assert report["spec_confidence"]["spec_verify_len_hist"][2] > 0
        assert not any(report["spec_confidence"]["spec_verify_len_hist"][3:])


@pytest.mark.parametrize("damage, reason", [
    ("accepted", "strict greedy"), ("routes", "golden row"), ("topk", "release top-k"),
    ("layer", "every target layer"), ("output", "paired base ids"), ("collective", "release layout"),
    ("policy", "confidence policy"), ("curve", "measured step curve"), ("duration", "device duration"),
    ("missing_mode", "every fixed and variable policy"), ("nonfinite", "nonfinite JSON"),
])
def test_dspark_cli_rejects_incomplete_or_inconsistent_device_observations(tmp_path: Path, damage: str, reason: str) -> None:
    data = observations()
    step = data["layouts"][0]["modes"][0]["reps"][0]["steps"][0]
    variable = data["layouts"][0]["modes"][-1]["reps"][0]["steps"][0]
    if damage == "accepted":
        step["accepted_tokens"] = 1
    elif damage == "routes":
        step["expert_ids"]["0"].pop()
    elif damage == "topk":
        step["expert_ids"]["0"][0] = [0] * 6
    elif damage == "layer":
        del step["expert_ids"]["0"]
    elif damage == "output":
        data["layouts"][0]["modes"][0]["reps"][0]["output_ids"][0] = 8
    elif damage == "collective":
        step["collectives"] = 81
    elif damage == "policy":
        variable["measured_step_ms_by_L"] = [1] + [100] * 8
    elif damage == "curve":
        variable["measured_step_ms_by_L"].pop()
    elif damage == "duration":
        step["duration_ms"] = 0
    elif damage == "missing_mode":
        data["layouts"][1]["modes"].pop()
    else:
        step["confidences"][0] = float("nan")
    done, reports = invoke(tmp_path, *record_args(tmp_path, data))
    assert done.returncode == 1 and not reports
    assert done.stdout.splitlines()[-1].startswith("DSPARK-BENCH: FAIL ")
    assert reason in done.stdout.splitlines()[-1]


@pytest.mark.parametrize("args, reason", [
    ([], "MPK DSpark execution"), (["--dry-run", "--reps", "0"], "protocol requires"),
    (["--dry-run", "--layout", "1", "--layout", "1"], "duplicate layout"),
    (["--dry-run", "--layout", "2"], "benchmark process exited"),
])
def test_dspark_cli_always_finishes_with_one_failure_verdict(tmp_path: Path, args: list[str], reason: str) -> None:
    done, reports = invoke(tmp_path, *args)
    assert done.returncode == 1 and not reports
    assert done.stdout.splitlines()[-1].startswith("DSPARK-BENCH: FAIL ")
    assert reason in done.stdout.splitlines()[-1]


def test_dspark_cli_refuses_a_predicted_or_missing_alpha(tmp_path: Path) -> None:
    alpha = json.loads((ROOT / "docs/reports/artifacts/alpha-measured-8xh200.json").read_text())
    bad_alpha = tmp_path / "alpha.json"
    alpha["alpha_us"] = 1.92
    bad_alpha.write_text(json.dumps(alpha))
    done, reports = invoke(tmp_path, "--dry-run", "--alpha-report", str(bad_alpha))
    assert done.returncode == 1 and not reports and "measured source table" in done.stdout.splitlines()[-1]
    bad_alpha.unlink()
    done, reports = invoke(tmp_path, "--dry-run", "--alpha-report", str(bad_alpha))
    assert done.returncode == 1 and not reports and "DSPARK-BENCH: FAIL " in done.stdout.splitlines()[-1]


def test_dspark_zero_verified_prefix_has_no_invented_acceptance_rate(tmp_path: Path) -> None:
    data = observations()
    # A confidence policy can select no drafts; the target golden row still routes six experts per layer.
    variable = data["layouts"][0]["modes"][-1]
    template = copy.deepcopy(variable["reps"][0]["steps"][-1])
    template.update({"draft_ids": [], "target_ids": [9], "accepted_tokens": 0,
                     "confidences": [0] * 8, "measured_step_ms_by_L": [1] + [2] * 8,
                     "expert_ids": {str(layer): [list(range(6))] for layer in range(40)}})
    variable["reps"][0]["steps"] = [copy.deepcopy(template) for _ in range(10)]
    done, reports = invoke(tmp_path, *record_args(tmp_path, data))
    assert done.returncode == 0, done.stdout[-2000:]
    mode = reports[0]["spec_confidence"]
    assert mode["spec_acceptance_rate"] is mode["spec_ms_per_accepted_token"] is None
    assert mode["accepted_tokens_per_step"] == mode["spec_wasted_expert_token_pairs"] == 0
    assert mode["spec_tokens_per_step"] == 1 and mode["spec_expert_token_pairs"] == 10 * 6 * 40
