# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for the numeric dataset builder and the shipped math/science sets."""

from __future__ import annotations

import importlib.util
import json
from collections import Counter
from pathlib import Path

import pytest
import regex as re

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
            assert task["source_id"]
            assert build.question_count(task["prompt"]) <= 1
            assert not build.BLOCKED_PROMPT_RE.search(task["prompt"])
            if category == "science":
                assert task["rel_tol"] == 0.05
                assert float(task["reference"]) != 0
                assert "unit" in task
                if task["unit"]:
                    assert build.prompt_contains(task["prompt"], task["unit"])
                assert (
                    task["scale_exponent"]
                    == build.split_scaled_unit(task["source_unit"])[0]
                )
                assert task["reference"] == build.scale_reference(
                    task["source_reference"], task["scale_exponent"]
                )
                if task["scale_exponent"]:
                    assert not build.prompt_contains(
                        task["prompt"], f"units of {task['source_unit']}"
                    )
            else:
                assert "rel_tol" not in task
                assert "unit" not in task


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


def test_units_render_and_are_kept_in_the_asked_unit():
    assert build.render_unit(" $10^{13} \\mathrm{C}$") == "10^13 C"
    assert build.render_unit("$\\mathrm{kJ} \\mathrm{~mol}^{-1}$") == "kJ mol^-1"
    assert build.render_unit("$\\mu \\mathrm{m}$") == "μm"
    assert build.render_unit("$^\\circ$") == "°"
    assert build.render_unit("$10^{10} \\text { electrons; }$") == "10^10 electrons"
    assert build.render_unit(" ") == ""


def test_latex_cross_check_catches_the_known_bad_references():
    assert build.latex_matches_number(" 1.43", "1.43")
    assert build.latex_matches_number(" $\\frac{36}{125}$", "0.288")
    assert not build.latex_matches_number(" $\\frac{36}{125}$", "1.44")
    assert not build.latex_matches_number(" 1.69", "4.59")
    assert build.parse_latex_value("15 \\frac{5}{8}") == 15.625


def test_near_duplicates_are_rejected():
    assert build.jaccard("a b c d", "a b c d") > 0.8
    assert build.jaccard("alpha beta gamma", "delta epsilon zeta") < 0.2


def test_no_near_duplicate_prompts_survive_in_either_set():
    for filename in ("math.jsonl", "science.jsonl"):
        prompts = [task["prompt"] for task in _read(filename)]
        for left in range(len(prompts)):
            for right in range(left + 1, len(prompts)):
                assert build.jaccard(prompts[left], prompts[right]) <= 0.8


def test_manual_corrections_are_shipped():
    science = {task["source_id"]: task for task in _read("science.jsonl")}
    assert science["e2.12(a)(b)"]["reference"] == "30"
    ethanol = science["e3.18(a)"]
    assert ethanol["reference"] == ethanol["source_reference"] == "13.48"
    assert ethanol["unit"] == "kJ" and ethanol["scale_exponent"] == 0
    assert float(ethanol["reference"]) == pytest.approx(
        (35 / 0.789) * 2999 * 101325 * 1e-6 / 1000, abs=0.005
    )
    assert science["4.06"]["reference"] == "8.55"
    assert science["4.06"]["unit"] == "g"
    assert science["5.3-3"]["reference"] == "0.288"
    assert science["18.14"]["reference"] == "7410"
    assert science["18.14"]["unit"] == "disintegrations per minute"
    assert science["1-37"]["source_reference"] == "4.59"
    assert science["1-37"]["reference"] == "459000000000000000"
    assert "ΔE Δt ≈ h" in science["1-51"]["prompt"]
    math = {task["source_id"]: task for task in _read("math.jsonl")}
    assert "$$43$" not in math["2023_AMC_12B_Problems/Problem_2"]["prompt"]
    assert "thethe" not in math["2022_AMC_12B_Problems/Problem_22"]["prompt"]
    assert "2022_AMC_12B_Problems/Problem_13" not in math
    for restored in (
        "2023_AMC_12A_Problems/Problem_2",
        "2023_AMC_12A_Problems/Problem_5",
        "2023_AMC_12A_Problems/Problem_6",
        "2023_AMC_12B_Problems/Problem_10",
    ):
        assert restored in math


def test_tasks_that_cannot_be_answered_from_the_prompt_are_dropped():
    shipped = {task["source_id"] for task in _read("science.jsonl")}
    for subject, problem_id in build.SCIENCE_DROPS:
        assert problem_id not in shipped, f"{subject}:{problem_id} still shipped"


_HARDENED_NUMBER = re.compile(
    r"(-?\d+(?:\.\d+)?)\s*(?:[×x*]\s*10\s*\^?\s*(-?\d+)|[eE]\s*([+-]?\d+))?"
)


def _hardened_number(text: str):
    text = text.replace(",", "")
    marked = [
        line.split(":", 1)[1]
        for line in text.splitlines()
        if line.strip().upper().startswith("ANSWER:")
    ]
    target = marked[-1] if marked else text
    matches = list(_HARDENED_NUMBER.finditer(target))
    if not matches:
        return None
    match = matches[-1]
    value = float(match.group(1))
    exponent = match.group(2) or match.group(3)
    return value * 10 ** int(exponent) if exponent else value


def _hardened_score(answer: str, reference: str, rel_tol: float) -> bool:
    got = _hardened_number(answer)
    want = float(reference)
    if got is None:
        return False
    if want == 0:
        return abs(got) <= rel_tol
    return abs(got - want) <= rel_tol * abs(want)


def test_every_reference_accepts_plain_scientific_and_e_notation():
    for task in _read("science.jsonl"):
        mantissa = task["source_reference"]
        exponent = task["scale_exponent"]
        for form in (
            task["reference"],
            f"{mantissa} × 10^{exponent}",
            f"{mantissa}e{exponent}",
            f"ANSWER: {mantissa}e{exponent}",
        ):
            assert _hardened_score(form, task["reference"], task["rel_tol"]), (
                task["id"],
                form,
            )
    for task in _read("math.jsonl"):
        reference = task["reference"]
        for form in (
            reference,
            f"{reference} × 10^0",
            f"{reference}e0",
            f"ANSWER: {reference}e0",
        ):
            assert _hardened_score(form, reference, 0.05), (task["id"], form)


def test_question_count_allows_a_trailing_m_plus_n_question():
    assert build.question_count("What is $x$? What is m+n?") == 1
    assert build.question_count("What is $x$? What is $m + n$?") == 1
    assert build.question_count("Who is $x$? What is $y$?") == 2


def test_manifest_pins_the_shipped_files_and_check_only_mode_passes():
    manifest = json.loads((DATA / "manifest.json").read_text())
    for filename, record in manifest["outputs"].items():
        assert build.sha256_file(DATA / filename) == record["sha256"]
        assert len(_read(filename)) == record["tasks"]
    assert build.check_shipped(DATA, rs.score_numeric) == 0
