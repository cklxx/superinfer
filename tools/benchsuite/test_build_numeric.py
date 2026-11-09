# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for the numeric dataset builder and the shipped math/science sets."""

from __future__ import annotations

import importlib.util
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILDER = ROOT / "tools/benchsuite/build/build_numeric.py"
RUNNER = ROOT / "tools/benchsuite/run_suite.py"
DATA = ROOT / "tools/benchsuite/data"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build = _load("build_numeric", BUILDER)
rs = _load("run_suite", RUNNER)


def _read(filename: str) -> list[dict]:
    return [
        json.loads(line)
        for line in (DATA / filename).read_text().splitlines()
        if line.strip()
    ]


def test_shipped_sets_are_well_formed_and_every_reference_is_scorable():
    for filename, category in (("math.jsonl", "math"), ("science.jsonl", "science")):
        tasks = _read(filename)
        assert len(tasks) == 100
        assert len({task["id"] for task in tasks}) == 100
        assert len({task["prompt"] for task in tasks}) == 100
        for task in tasks:
            assert task["category"] == category
            assert task["check"] == "numeric"
            assert task["license"] in {"Apache-2.0", "MIT"}
            assert task["source_revision"]
            assert "max_tokens" not in task
            assert "ANSWER:" in task["prompt"]
            assert rs.score_numeric(task["reference"], task["reference"])
            if category == "science":
                assert task["rel_tol"] == 0.05
                assert float(task["reference"]) != 0
            else:
                assert "rel_tol" not in task


def test_math_uses_both_competition_sources_and_science_covers_every_subject():
    math_sources = Counter(task["source"] for task in _read("math.jsonl"))
    assert math_sources == {
        "project-numina/aimo-validation-amc": 48,
        "project-numina/aimo-validation-aime": 52,
    }
    subjects = {task["id"].split("-")[1] for task in _read("science.jsonl")}
    assert subjects == {
        "atkins",
        "calculus",
        "chemmc",
        "class",
        "diff",
        "fund",
        "matter",
        "quan",
        "stat",
        "thermo",
    }


def test_references_are_normalized_without_losing_precision():
    assert build.canonical_reference("−1.642876") == "-1.642876"
    assert build.canonical_reference("89,034.79") == "89034.79"
    assert build.canonical_reference("0.0029") == "0.0029"
    assert build.canonical_reference("1") == "1"
    assert build.canonical_reference("142.0") == "142"
    assert build.canonical_reference("1/2") is None


def test_the_builder_refuses_a_reference_the_runner_cannot_score():
    assert not build.reference_scorable("1/2", rs.score_numeric)
    assert not build.reference_scorable("abc", rs.score_numeric)
    assert not build.reference_scorable(3.14, rs.score_numeric)
    assert build.reference_scorable("3.14", rs.score_numeric)

    task = {
        "id": "math-bad-000",
        "category": "math",
        "source": "test",
        "license": "MIT",
        "source_revision": "deadbeef",
        "prompt": "p",
        "reference": "1/2",
        "check": "numeric",
    }
    errors = build.validate_tasks([task], rs.score_numeric)
    assert any("not scorable" in error for error in errors)


def test_a_relative_tolerance_rejects_a_zero_reference():
    task = {
        "id": "science-bad-000",
        "category": "science",
        "source": "test",
        "license": "MIT",
        "source_revision": "deadbeef",
        "prompt": "p",
        "reference": "0",
        "check": "numeric",
        "rel_tol": 0.05,
    }
    errors = build.validate_tasks([task], rs.score_numeric)
    assert any("zero reference" in error for error in errors)

    unscorable = dict(task, id="science-bad-001", reference="1/2")
    errors = build.validate_tasks([unscorable], rs.score_numeric)
    assert any("not scorable" in error for error in errors)


def test_proportional_quotas_sum_to_the_requested_total():
    quotas = build.proportional_quotas({"a": 83, "b": 90}, 100)
    assert sum(quotas.values()) == 100
    assert quotas == {"a": 48, "b": 52}
    assert all(quota > 0 for quota in quotas.values())


def test_stable_ranking_does_not_depend_on_input_order():
    items = [{"problem": text} for text in ("c", "a", "b", "d")]
    assert build.stable_rank(items, "rev") == build.stable_rank(items[::-1], "rev")


def test_manifest_pins_the_shipped_files_and_check_only_mode_passes():
    manifest = json.loads((DATA / "manifest.json").read_text())
    for filename, record in manifest["outputs"].items():
        assert build.sha256_file(DATA / filename) == record["sha256"]
        assert len(_read(filename)) == record["tasks"]
    assert build.check_shipped(DATA, rs.score_numeric) == 0
