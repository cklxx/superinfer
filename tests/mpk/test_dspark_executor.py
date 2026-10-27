"""Drive the real DSpark CPU executor and bench solely through CLI/files."""

from __future__ import annotations

import copy
import json
import os
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
Executed = tuple[Path, Path, Path, dict, dict]
ENV = {
    **os.environ,
    "TMPDIR": "/data/tmp",
    "CUDA_VISIBLE_DEVICES": "",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
}


def execute(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(ROOT / "scripts/execute-dspark.sh"), *map(str, args)], cwd=ROOT, env=ENV, capture_output=True, text=True, timeout=180
    )


def bench(tmp_path: Path, path: Path) -> tuple[subprocess.CompletedProcess, list[dict]]:
    report = tmp_path / "report.jsonl"
    done = subprocess.run(
        [str(ROOT / "scripts/bench-dspark.sh"), "--observations", str(path), "--report", str(report)],
        cwd=ROOT,
        env={**ENV, "RUNS": str(tmp_path / "runs")},
        capture_output=True,
        text=True,
        timeout=60,
    )
    return done, [json.loads(line) for line in report.read_text().splitlines()] if report.exists() else []


@pytest.fixture(scope="module")
def executed(tmp_path_factory: pytest.TempPathFactory) -> Executed:
    root = tmp_path_factory.mktemp("dspark-executor")
    model, path, host = root / "model", root / "steps.json", root / "host.json"
    done = execute("--synthetic", model, "--observations", path, "--host-timings", host)
    assert done.returncode == 0, done.stdout + done.stderr
    return root, model, path, json.loads(path.read_text()), json.loads(host.read_text())


def test_dspark_executor_real_sweep_is_lossless_and_reports_executed_routes(executed: Executed, tmp_path: Path) -> None:
    _, _, path, data, host = executed
    done, reports = bench(tmp_path, path)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "recorded CPU verification steps" in done.stdout.splitlines()[-1]
    assert [r["world"] for r in reports] == [1, 8]
    assert data["runtime"] == data["measured_on"] == "cpu"
    assert data["weights"] == "bf16"  # Fixture tensors are BF16, even under a graph permitting W4A8.
    all_steps = []
    for layout, report, measured in zip(data["layouts"], reports, host["layouts"], strict=True):
        assert report["weights"] == "bf16"
        modes = report["spec_fixed"] + [report["spec_confidence"]]
        assert [(m["mode"], m["draft_tokens"]) for m in modes] == [
            ("spec_fixed", 1),
            ("spec_fixed", 2),
            ("spec_fixed", 4),
            ("spec_fixed", 8),
            ("spec_confidence", 8),
        ]
        for source, result, timing in zip(layout["modes"], modes, measured["modes"], strict=True):
            rep = source["reps"][0]
            assert rep["output_ids"] == rep["base_ids"]
            assert len(rep["output_ids"]) == data["protocol"]["out"]
            committed = [rep["output_ids"][0]]
            pairs = waste = accepted = verified = collectives = 0
            steps = rep["steps"]
            all_steps.extend(steps)
            for step, reduced in zip(steps, result["spec_steps"], strict=True):
                draft, target = step["draft_ids"], step["target_ids"]
                length, a = len(draft), step["accepted_tokens"]
                assert target[:a] == draft[:a]
                assert a == length or draft[a] != target[a]
                committed += target[: a + 1]
                assert committed == rep["output_ids"][: len(committed)]
                assert len(step["confidences"]) == source["draft_tokens"]
                assert all(0 <= c <= 1 for c in step["confidences"])
                # Three real target layers, golden row plus every verified draft, top-6 routing.
                assert set(step["expert_ids"]) == {"0", "1", "2"}
                for layer, rows in step["expert_ids"].items():
                    assert len(rows) == length + 1
                    assert all(len(row) == len(set(row)) == 6 and all(0 <= e < 16 for e in row) for row in rows)
                    assert reduced["unique_experts_by_layer"][layer] == len({e for row in rows for e in row})
                pairs += (length + 1) * 6 * 3
                waste += (length - a) * 6 * 3
                accepted += a
                verified += length
                # Count the actual CPU row reductions, including every generated draft row.
                # one draft block pass (6 reductions on the 3-layer fixture: it ends at its logits, no argmax)
                # and one verify pass (7: the argmax too)
                expected_collectives = 0 if layout["world"] == 1 else 6 + 7
                assert step["collectives"] == expected_collectives
                collectives += step["collectives"]
                assert step["duration_ms"] is None and "on-card" in step["duration_ms_note"]
            assert committed == rep["output_ids"]
            assert result["spec_expert_token_pairs"] == pairs
            assert result["spec_wasted_expert_token_pairs"] == waste
            assert sum(s["expert_token_pairs_by_rank"][r] for s in result["spec_steps"] for r in range(layout["world"])) == pairs
            assert result["accepted_tokens_per_step"] == accepted / len(steps)
            assert result["spec_acceptance_rate"] == (accepted / verified if verified else None)
            assert result["spec_collectives_per_step"] == collectives / len(steps)
            assert result["spec_collective_ms_per_step"] == pytest.approx(collectives * 0.03468 / len(steps))
            assert result["spec_decode_ms"] is result["spec_ms_per_accepted_token"] is None
            assert result["spec_on_card_step"] and "CUDA-event" in result["spec_on_card_step"]
            buckets = result["acceptance_rate_by_confidence_bucket"]
            assert [(b["lower"], b["upper"]) for b in buckets] == [(0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1)]
            assert sum(b["verified_tokens"] for b in buckets) == verified
            assert sum(b["accepted_tokens"] for b in buckets) == accepted
            assert len(timing["reps"][0]["duration_ms"]) == len(steps)
            assert all(t > 0 for t in timing["reps"][0]["duration_ms"])
    assert any(s["accepted_tokens"] < len(s["draft_ids"]) for s in all_steps)
    assert any(not s["draft_ids"] for s in all_steps)  # budget leaves room for correction only
    # Fixed cuts are bit-identical on one and eight ranks, including the observed expert IDs/confidences.
    for a, b in zip(data["layouts"][0]["modes"][:4], data["layouts"][1]["modes"][:4], strict=True):
        left, right = copy.deepcopy(a), copy.deepcopy(b)
        for mode in (left, right):
            for step in mode["reps"][0]["steps"]:
                step.pop("collectives")
        assert left == right


def test_dspark_executor_observation_bytes_repeat_with_the_same_prompt_caps_and_profile(executed: Executed) -> None:
    root, model, path, _, _ = executed
    again = root / "again.json"
    done = execute("--model", model, "--observations", again)
    assert done.returncode == 0, done.stdout + done.stderr
    assert path.read_bytes() == again.read_bytes()


def test_dspark_confidence_length_uses_raw_head_scores_and_measured_prefix_survival_curve(executed: Executed) -> None:
    _, _, _, data, _ = executed
    scheduled = []
    for layout in data["layouts"]:
        mode = layout["modes"][-1]
        committed = 1
        for step in mode["reps"][0]["steps"]:
            curve = step["measured_step_ms_by_L"]
            survival = expected = 1.0
            scores = [1 / curve[0]]
            for confidence, duration in zip(step["confidences"], curve[1:], strict=True):
                survival *= confidence
                expected += survival
                scores.append(expected / duration)
            best = max(range(9), key=scores.__getitem__)
            want = min(best, data["protocol"]["out"] - committed - 1)
            assert len(step["draft_ids"]) == want
            scheduled.append(want)
            committed += step["accepted_tokens"] + 1
    assert any(length < 8 for length in scheduled)


def test_dspark_executor_all_accepted_tied_logits_bonus_and_output_budget(executed: Executed, tmp_path: Path) -> None:
    _, model, _, _, _ = executed
    copy_model = tmp_path / "tied-model"
    shutil.copytree(model, copy_model)
    # Edit real checkpoint tensor bytes. Target logits and Markov corrections tie at zero;
    # greedy argmax must pick token 0 in both runtimes, regardless of hidden states.
    index = json.loads((copy_model / "model.safetensors.index.json").read_text())
    for name in ("head.weight", "mtp.2.markov_head.head.weight", "mtp.2.confidence_head.proj.weight"):
        shard = copy_model / index["weight_map"][name]
        with shard.open("r+b") as stream:
            n = struct.unpack("<Q", stream.read(8))[0]
            header = json.loads(stream.read(n))
            start, end = header[name]["data_offsets"]
            stream.seek(8 + n + start)
            stream.write(bytes(end - start))
    for profile in copy_model.glob("dspark-curve*.json"):
        profile.unlink()
    path = tmp_path / "tied-steps.json"
    done = execute("--model", copy_model, "--observations", path, "--policy", "fixed", "--k", "8", "--out", "12")
    assert done.returncode == 0, done.stdout + done.stderr
    data = json.loads(path.read_text())
    for layout in data["layouts"]:
        rep = layout["modes"][0]["reps"][0]
        assert rep["base_ids"] == rep["output_ids"] == [0] * 12
        assert [s["accepted_tokens"] for s in rep["steps"]] == [8, 1]
        assert [len(s["draft_ids"]) for s in rep["steps"]] == [8, 1]
        assert all(s["draft_ids"] == [0] * len(s["draft_ids"]) for s in rep["steps"])
        assert all(s["confidences"] == [0.5] * 8 for s in rep["steps"])


def test_dspark_rejection_rollback_reuses_pages_and_preserves_sliding_context(executed: Executed) -> None:
    root, model, _, _, _ = executed
    path = root / "long-steps.json"
    done = execute(
        "--model", model, "--observations", path, "--layout", "1", "--policy", "fixed", "--k", "8", "--prompt", "20", "--out", "70"
    )
    assert done.returncode == 0, done.stdout + done.stderr
    data = json.loads(path.read_text())
    rep = data["layouts"][0]["modes"][0]["reps"][0]
    assert len(rep["output_ids"]) == 70 and rep["output_ids"] == rep["base_ids"]
    assert sum(s["accepted_tokens"] + 1 for s in rep["steps"]) == 69
    assert any(s["accepted_tokens"] < len(s["draft_ids"]) for s in rep["steps"])
    assert len(rep["steps"]) > 8  # repeated rollback across the 16-row window and 64-row page boundary


@pytest.mark.parametrize(
    "change,reason",
    [
        ("accepted", "strict greedy"),
        ("routes", "expert ids"),
        ("duration", "CPU unavailability"),
    ],
)
def test_dspark_cpu_observation_corruption_fails_closed(executed: Executed, tmp_path: Path, change: str, reason: str) -> None:
    _, _, _, source, _ = executed
    data = copy.deepcopy(source)
    step = data["layouts"][0]["modes"][0]["reps"][0]["steps"][0]
    if change == "accepted":
        step["accepted_tokens"] = len(step["draft_ids"]) + 1
    elif change == "routes":
        step["expert_ids"]["0"][0] = [16] * 6
    else:
        step["duration_ms"] = 1.0  # host time cannot masquerade as a device duration
    path = tmp_path / "broken.json"
    path.write_text(json.dumps(data))
    done, reports = bench(tmp_path, path)
    assert done.returncode != 0 and not reports
    assert "DSPARK-BENCH: FAIL" in done.stdout and reason in done.stdout
