# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for the long-context repo-qa builder and shipped task sets."""

from __future__ import annotations

import ast
import gzip
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
BUILDER = ROOT / "tools/benchsuite/build/build_repo_qa.py"
DATA = ROOT / "tools/benchsuite/data"
MANIFEST = DATA / "repo-qa.manifest.json"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


build = _load("build_repo_qa", BUILDER)


def _read(name: str) -> list[dict]:
    path = DATA / name
    payload = gzip.decompress(path.read_bytes())
    return [json.loads(line) for line in payload.decode().splitlines() if line.strip()]


def _bucket_rows(bucket: str) -> list[dict]:
    return _read(build.BUCKET_FILES[bucket])


def _tokenizer():
    return (
        build.Tokenizer.from_file(str(build.DEFAULT_TOKENIZER))
        if build.DEFAULT_TOKENIZER.exists()
        else None
    )


def test_per_bucket_files_have_thirty_tasks_and_balanced_depths():
    for bucket in build.BUCKET_FILES:
        rows = _bucket_rows(bucket)
        assert len(rows) == 30
        assert Counter(row["depth"] for row in rows) == {
            "start": 10,
            "middle": 10,
            "end": 10,
        }
        assert all(row["bucket"] == bucket for row in rows)
        assert len({row["id"] for row in rows}) == 30
        assert all("max_tokens" not in row for row in rows)
    ids = [row["id"] for bucket in build.BUCKET_FILES for row in _bucket_rows(bucket)]
    assert len(set(ids)) == 90


def test_every_context_row_passes_the_ast_uniqueness_and_depth_validator():
    tokenizer = _tokenizer()
    failures = []
    for bucket in build.BUCKET_FILES:
        for row in _bucket_rows(bucket):
            failures.extend(build.validate_row(row, tokenizer))
    assert not failures, "\n".join(failures[:10])


def test_closed_book_set_has_the_same_questions_without_context():
    tokenizer = _tokenizer()
    rows = _read(build.CLOSED_FILE)
    assert len(rows) == 90
    assert all("### FILE:" not in row["prompt"] for row in rows)
    by_id = {
        row["id"]: row for bucket in build.BUCKET_FILES for row in _bucket_rows(bucket)
    }
    for row in rows:
        original = by_id[row["id"].replace("repo-qa-closed-", "repo-qa-")]
        assert row["reference"] == original["reference"]
        assert row["question"] == original["question"]
        assert row["wrong_answer"] == original["wrong_answer"]
        assert "knowledge of the vLLM codebase" in row["prompt"]
        assert row["question"] in row["prompt"]
    failures = []
    for row in rows:
        failures.extend(build.validate_closed_row(row, tokenizer))
    assert not failures, "\n".join(failures[:10])


def test_manifest_pins_compressed_and_uncompressed_bytes():
    manifest = json.loads(MANIFEST.read_text())
    assert manifest["source_revision"] == build.PINNED_REVISION
    assert set(manifest["buckets"]) == {"1k", "10k", "100k"}
    assert manifest["closed_book"]["tasks"] == 90
    total_compressed = 0
    for name, record in manifest["outputs"].items():
        compressed = (DATA / name).read_bytes()
        payload = gzip.decompress(compressed)
        assert hashlib.sha256(compressed).hexdigest() == record["compressed_sha256"]
        assert hashlib.sha256(payload).hexdigest() == record["uncompressed_sha256"]
        assert len(compressed) == record["compressed_bytes"]
        assert len(payload) == record["uncompressed_bytes"]
        total_compressed += len(compressed)
    assert total_compressed < 4_000_000


def test_gzip_output_is_deterministic():
    for name in build.BUCKET_FILES.values():
        compressed = (DATA / name).read_bytes()
        assert build.gzip_bytes(gzip.decompress(compressed)) == compressed


def test_answer_variants_keep_quotes_but_drop_the_answer_prefix():
    variants = build.value_variants("auto", "default")
    assert "auto" in variants
    assert '"auto"' in variants
    assert not any(variant.lower().startswith("answer:") for variant in variants)
    assert "1" in build.value_variants(1.0, "default")


def test_ast_extraction_for_each_question_kind():
    source = (
        "DEFAULT_SIZE = 8\n"
        "class Base:\n"
        "    pass\n"
        "class Child(Base):\n"
        "    pass\n"
        "def run(x, y=3):\n"
        "    pass\n"
    )
    assert build.extract_answer("constant", "DEFAULT_SIZE", "", source) == 8
    assert build.extract_answer("base", "Child", "", source) == "Base"
    assert build.extract_answer("default", "run", "y", source) == 3
    assert build.extract_answer("param_count", "run", "", source) == 2
    assert build.extract_answer("default", "run", "x", source) is build._MISSING


def test_parse_sections_separates_files_and_stops_at_the_question():
    prompt = (
        build.INTRO
        + "### FILE: a.py\nA = 1\n"
        + "### FILE: b.py (excerpt)\nB = 2\n"
        + "\nQuestion: what?\nANSWER: <value>\n"
    )
    assert build.parse_sections(prompt) == [("a.py", "A = 1"), ("b.py", "B = 2")]


def test_a_wrong_entity_answer_cannot_be_in_the_reference_list():
    row = dict(_bucket_rows("1k")[0])
    row["reference"] = [*row["reference"], row["wrong_answer"]]
    errors = build.validate_row(row, None)
    assert any("wrong entity" in error for error in errors)


def test_no_shipped_prompt_contains_a_deepseek_special_token():
    for name in [*build.BUCKET_FILES.values(), build.CLOSED_FILE]:
        for row in _read(name):
            match = build.SPECIAL_TOKEN_RE.search(row["prompt"])
            assert match is None, f"{row['id']} has {match.group(0)!r}"


def test_a_special_token_prompt_fails_validation():
    row = dict(_bucket_rows("1k")[0])
    row["prompt"] = row["prompt"].replace("\n", "\n<｜deepseek_image｜>", 1)
    errors = build.validate_row(row, None)
    assert any("special token" in error for error in errors)


def test_fillers_skip_files_with_special_tokens():
    files = [
        build.FileInfo(path, content, 10, ast.parse(content))
        for path, content in (
            ("vllm/poisoned.py", "X = '<｜▁pad▁｜>'\n"),
            ("vllm/clean.py", "Y = 1\n"),
        )
    ]
    catalog = SimpleNamespace(files=files)
    chosen = build.select_fillers(catalog, "s1", set(), "constant", "Z", 5)
    assert [file.path for file in chosen] == ["vllm/clean.py"]


def test_check_only_mode_passes():
    tokenizer = _tokenizer()
    if tokenizer is None:
        pytest.skip("DeepSeek-V4.1-Flash tokenizer not available")
    assert build.check_shipped(DATA, tokenizer) == 0


subset_build = _load(
    "build_task_subset", ROOT / "tools/benchsuite/build_task_subset.py"
)


def test_session_subset_is_deterministic_and_byte_equal_to_committed_output(tmp_path):
    """The real CPU CLI must reproduce the artifact, not just equivalent JSON."""
    committed = subset_build.OUTPUT.read_bytes()
    assert subset_build.render_subset() == subset_build.render_subset() == committed
    output = tmp_path / "subset.json"
    command = [sys.executable, "-I", subset_build.__file__, "--output", str(output)]
    for _ in range(2):
        subprocess.run(command, check=True, capture_output=True)
        assert output.read_bytes() == committed
    before = output.stat().st_mtime_ns
    subprocess.run([*command, "--check-only"], check=True, capture_output=True)
    assert output.stat().st_mtime_ns == before
    output.write_bytes(committed + b"\n")
    before = output.stat().st_mtime_ns
    result = subprocess.run([*command, "--check-only"], capture_output=True)
    assert result.returncode == 1
    assert output.read_bytes() == committed + b"\n"
    assert output.stat().st_mtime_ns == before
    output.unlink()
    result = subprocess.run([*command, "--check-only"], capture_output=True)
    assert result.returncode == 1
    assert not output.exists()


def test_session_subset_counts_hashes_and_strata_preserve_shipped_families():
    subset = subset_build.build_subset()
    datasets, _ = subset_build.load_datasets()
    expected_counts = {
        "code-edit": 48,
        "math": 69,
        "science": 69,
        "tool-use": 34,
        "repo-qa-1k": 20,
        "repo-qa-10k": 20,
        "repo-qa-100k": 20,
        "repo-qa-closed": 60,
    }
    expected_strata = {
        "code-edit": {f"prompt-length-tertile-{index}" for index in (1, 2, 3)},
        "math": {
            "project-numina/aimo-validation-amc",
            "project-numina/aimo-validation-aime",
        },
        "science": {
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
        },
        "tool-use": {"calendar", "inventory", "filetree", "tickets"},
    }
    suite = json.loads(subset_build.SUITE.read_text())
    assert subset["schema_version"] == 1
    assert set(subset["workloads"]) == set(expected_counts)
    assert set(subset["dataset_hashes"]) == set(expected_counts)
    for workload in suite["workloads"]:
        name = workload["name"]
        ids = subset["workloads"][name]
        rows = datasets[name]
        assert len(ids) == len(set(ids)) == expected_counts[name]
        assert len(ids) >= 20
        assert set(ids) <= {row["id"] for row in rows}
        assert (
            subset["dataset_hashes"][name]
            == hashlib.sha256((ROOT / workload["dataset"]).read_bytes()).hexdigest()
        )
        if name == "repo-qa-closed":
            continue
        assert len(ids) == max(20, math.floor(len(rows) * min(0.70, 250 / 359)))
        groups = subset_build.group_rows(name, rows)
        if name in expected_strata:
            assert set(groups) == expected_strata[name]
        else:
            assert {row["kind"] for row in rows} == {
                "base",
                "constant",
                "default",
                "param_count",
            }
            assert {row["depth"] for row in rows} == {"start", "middle", "end"}
        for label, group in groups.items():
            actual = len({row["id"] for row in group} & set(ids))
            assert actual > 0
            # Keeping every rare stratum can displace a whole proportional seat.
            assert abs(actual - len(ids) * len(group) / len(rows)) <= 1
            assert subset["selection"]["strata"][name][label] == {
                "available": len(group),
                "selected": actual,
            }
        # Input ordering must not change stable-ID selection.
        assert (
            subset_build.stratified_ids(name, list(reversed(rows)), subset_build.SEED)[
                0
            ]
            == ids
        )
    other = subset_build.build_subset(subset_build.SEED + 1)
    assert other["workloads"]["code-edit"] != subset["workloads"]["code-edit"]
    assert {
        name: len(ids) for name, ids in other["workloads"].items()
    } == expected_counts


def test_session_subset_closed_book_is_exactly_the_selected_question_twins():
    subset = subset_build.build_subset()
    datasets, _ = subset_build.load_datasets()
    selected = subset["workloads"]
    context = {
        row["question"]: row["reference"]
        for name in subset_build.CONTEXT_WORKLOADS
        for row in datasets[name]
        if row["id"] in selected[name]
    }
    closed = {
        row["question"]: row["reference"]
        for row in datasets["repo-qa-closed"]
        if row["id"] in selected["repo-qa-closed"]
    }
    assert len(context) == len(closed) == 60
    assert closed == context
    # Matching must follow actual question identity even with unrelated ID formats.
    context_row = {"id": "context-anything", "question": "Which?", "reference": ["x"]}
    closed_row = {**context_row, "id": "unrelated-closed-id"}
    assert subset_build.paired_closed_ids([context_row], [closed_row]) == [
        "unrelated-closed-id"
    ]
    for invalid in (
        [],
        [closed_row, {**closed_row, "id": "duplicate-question"}],
        [{**closed_row, "question": "Different?"}],
        [{**closed_row, "reference": ["wrong"]}],
    ):
        with pytest.raises(ValueError):
            subset_build.paired_closed_ids([context_row], invalid)
