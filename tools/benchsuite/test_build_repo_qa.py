# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for the long-context repo-qa builder and shipped task set."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BUILDER = ROOT / "tools/benchsuite/build/build_repo_qa.py"
DATA = ROOT / "tools/benchsuite/data"
ROWS = DATA / "repo-qa.jsonl"
MANIFEST = DATA / "repo-qa.manifest.json"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


build = _load("build_repo_qa", BUILDER)


def _rows() -> list[dict]:
    return [json.loads(line) for line in ROWS.read_text().splitlines() if line.strip()]


def _tokenizer():
    return (
        build.Tokenizer.from_file(str(build.DEFAULT_TOKENIZER))
        if build.DEFAULT_TOKENIZER.exists()
        else None
    )


def test_three_buckets_thirty_tasks_and_balanced_depths():
    rows = _rows()
    assert len(rows) == 90
    per_bucket = Counter(row["bucket"] for row in rows)
    assert per_bucket == {"1k": 30, "10k": 30, "100k": 30}
    for bucket in per_bucket:
        depths = Counter(row["depth"] for row in rows if row["bucket"] == bucket)
        assert depths == {"start": 10, "middle": 10, "end": 10}
    assert len({row["id"] for row in rows}) == 90
    assert all("max_tokens" not in row for row in rows)


def test_every_row_passes_the_ast_uniqueness_and_depth_validator():
    tokenizer = _tokenizer()
    failures = []
    for row in _rows():
        failures.extend(build.validate_row(row, tokenizer))
    assert not failures, "\n".join(failures[:10])


def test_manifest_pins_the_output_and_records_bucket_stats():
    manifest = json.loads(MANIFEST.read_text())
    payload = ROWS.read_bytes()
    assert hashlib.sha256(payload).hexdigest() == manifest["output"]["sha256"]
    assert manifest["output"]["tasks"] == 90
    assert manifest["source_revision"] == build.PINNED_REVISION
    assert set(manifest["buckets"]) == {"1k", "10k", "100k"}
    for bucket, record in manifest["buckets"].items():
        rows = [row for row in _rows() if row["bucket"] == bucket]
        assert record["tasks"] == len(rows) == 30
        target = dict(build.BUCKETS)[bucket]
        assert all(0.85 * target <= row["tokens"] <= 1.15 * target for row in rows)
        assert record["tokens"]["min"] == min(row["tokens"] for row in rows)
        assert record["tokens"]["max"] == max(row["tokens"] for row in rows)


def test_answer_variants_cover_quotes_and_the_requested_prefix():
    variants = build.value_variants("auto", "default")
    assert "auto" in variants
    assert '"auto"' in variants
    assert "ANSWER: auto" in variants
    assert 'ANSWER: "auto"' in variants
    assert "1" in build.value_variants(1.0, "default")
    assert "ANSWER: 3" in build.value_variants(3, "param_count")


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
    row = dict(_rows()[0])
    row["reference"] = [*row["reference"], row["wrong_answer"]]
    errors = build.validate_row(row, None)
    assert any("wrong entity" in error for error in errors)


def test_check_only_mode_passes():
    tokenizer = _tokenizer()
    if tokenizer is None:
        pytest.skip("DeepSeek-V4.1-Flash tokenizer not available")
    assert build.check_shipped(DATA, tokenizer) == 0
