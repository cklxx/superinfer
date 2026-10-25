"""Pre-registered arm comparisons must preserve pairing, account for every arm, and refuse native runs."""

from __future__ import annotations

import copy
import io
import json

import pytest

from lab import ablation, estimate, run
from lab.backends import FakeBackend, KernelBackend, Refused
from lab.config import ARM_AXES, STEP_TIMINGS, ConfigError, load

from ._support import clean_git, config_dict, shipped, write_config

PROTOCOLS = ("m_precision", "m_fusion")


def _run(name, tmp_path):
    experiment = load(shipped(name))
    directory, summary = run.run_experiment(experiment, FakeBackend(), tmp_path / "runs", git=clean_git)
    records = [json.loads(line) for line in (directory / run.RECORDS).read_text().splitlines()]
    return experiment, records, summary


@pytest.mark.parametrize("name", PROTOCOLS)
def test_every_arm_is_costed_and_judged_against_its_baseline(name, tmp_path):
    experiment, records, summary = _run(name, tmp_path)
    expected = len(experiment.points()) * len(experiment.seeds)
    cost = estimate.estimate(experiment)
    assert cost["timed_calls"] == expected * STEP_TIMINGS[experiment.step] * (experiment.warmups + experiment.repetitions)
    assert len(records) == expected == cost["measurements"]
    assert summary["elapsed_minutes"] == pytest.approx(cost["wall_minutes"])
    assert summary["synthetic"] and summary["passing_arms"] == list(experiment.arms[1:])
    rows = summary["arm_evaluations"]
    assert {(r["arm"], r["rule"]) for r in rows} == {(a, r.name) for a in experiment.arms[1:] for r in experiment.rules}
    assert all(r["status"] == "PASS" and r["baseline_arm"] == experiment.arms[0] for r in rows)
    comparisons = [r for r in rows if r["threshold"] is None]
    assert all(r["pairs"] == expected // len(experiment.arms) and r["agree"] == 1 for r in comparisons)
    assert {e["arm"] for e in summary["evaluations"]} == set(experiment.arms)
    assert "native measurement backend unavailable" in run.summary_table(tmp_path, summary)
    assert run.exit_code(summary) == run.EXIT_OK


@pytest.mark.parametrize("name", PROTOCOLS)
def test_recipe_identity_pairs_same_inputs_and_weights_across_arms(name, tmp_path):
    experiment, records, _ = _run(name, tmp_path)
    group = {}
    for record in records:
        assert record["arm"] == record["candidate"] == record["point"]["arm"]
        assert "no tensors generated" in record["detail"]["scope"]
        key = (record["seed"], json.dumps({k: v for k, v in record["point"].items() if k != "arm"}, sort_keys=True))
        group.setdefault(key, []).append(record)
    for paired in group.values():
        assert {r["arm"] for r in paired} == set(experiment.arms)
        for field in ("inputs_recipe_sha256", "source_weights_recipe_sha256"):
            assert len({r[field] for r in paired}) == 1
    point = experiment.points()[0]
    ids = ablation.recipe_ids(experiment, 0, point)
    new_batch = ablation.recipe_ids(experiment, 0, point | {"batch": point["batch"] + 1})
    assert ids["source_weights_recipe_sha256"] == new_batch["source_weights_recipe_sha256"]
    assert ids["inputs_recipe_sha256"] != new_batch["inputs_recipe_sha256"]
    assert ids != ablation.recipe_ids(experiment, 1, point)
    sweep = config_dict(name)["sweep"]
    axis = ARM_AXES[experiment.step]
    reordered = load(write_config(tmp_path, name, sweep=sweep | {axis: list(reversed(experiment.arms))}))
    assert ablation.recipe_ids(reordered, 0, point) == ids


@pytest.mark.parametrize("name", PROTOCOLS)
@pytest.mark.parametrize("device", ("cuda", "cpu"))
def test_native_protocol_refuses_before_loading_or_detecting_cuda(name, device, monkeypatch):
    experiment = load(shipped(name))
    import builtins

    original = builtins.__import__

    def no_device_import(name, *args, **kwargs):
        assert not name.startswith(("torch", "deepinfer", "superinfer.bench")), "refusal must precede native probing"
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_device_import)
    backend = KernelBackend(device=device)
    for action in (backend.capabilities, backend.open):
        with pytest.raises(Refused, match="without a native measurement backend"):
            action(experiment)


@pytest.mark.parametrize("name", PROTOCOLS)
def test_unknown_duplicate_or_unquoted_boolean_arms_are_refused(name, tmp_path):
    data = config_dict(name)
    axis = ARM_AXES[data["step"]]
    for arms in (["unknown", "other"], [data["sweep"][axis][0]] * 2, [False, True]):
        with pytest.raises(ConfigError, match="distinct arms"):
            load(write_config(tmp_path, name, sweep=data["sweep"] | {axis: arms}))


@pytest.mark.parametrize("failure", ("baseline_accuracy", "candidate_accuracy", "missing_pair", "mismatched_recipe",
                                     "missing_metric", "duplicate_record", "small_effect", "inconsistent_effect"))
def test_arm_decisions_fail_numerical_pairing_effect_and_consistency_gates(failure, tmp_path):
    experiment, records, summary = _run("m_fusion", tmp_path)
    records = copy.deepcopy(records)
    baseline, candidate = experiment.arms
    candidates = [r for r in records if r["arm"] == candidate]
    bases = {r["inputs_recipe_sha256"]: r for r in records if r["arm"] == baseline}
    accuracy = next(r for r in experiment.rules if r.threshold is not None)
    if failure.endswith("accuracy"):
        target = records[0] if failure == "baseline_accuracy" else candidates[0]
        target["metrics"][accuracy.metric] = accuracy.threshold * 2
    elif failure == "missing_pair":
        records.remove(candidates[0])
    elif failure == "mismatched_recipe":
        candidates[0]["inputs_recipe_sha256"] = "different-inputs"
    elif failure == "missing_metric":
        candidates[0]["metrics"].pop(accuracy.metric)
    elif failure == "duplicate_record":
        records.append(candidates[0])
    else:
        for i, record in enumerate(candidates):
            ratio = 0.96 if failure == "small_effect" else (0.5 if i % 2 else 1.1)
            record["latency_p50_ms"] = bases[record["inputs_recipe_sha256"]]["latency_p50_ms"] * ratio
    result = ablation.evaluate(experiment, records)
    assert result["passing_arms"] == []
    assert any(r["status"] == "FAIL" for r in result["rows"])
    assert run.exit_code(summary | {"passing_arms": []}) == run.EXIT_FAIL


def test_cli_native_refusal_is_not_a_mislabeled_existing_gemm(tmp_path):
    out = io.StringIO()
    code = run.main([str(shipped("m_precision")), "--allow-dirty", "--out", str(tmp_path)], stdout=out)
    assert code == run.EXIT_REFUSED and "pre-registered protocol" in out.getvalue()
    assert list(tmp_path.iterdir()) == []
