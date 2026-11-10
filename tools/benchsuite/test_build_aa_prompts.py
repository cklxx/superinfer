# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for the fixed-length AA prompt sets."""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BUILDER = ROOT / "tools/benchsuite/build/build_aa_prompts.py"
DATA = ROOT / "tools/benchsuite/data"
MANIFEST = DATA / "aa-prompts.manifest.json"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


build = _load("build_aa_prompts", BUILDER)


def _payload(bucket: str) -> bytes:
    return gzip.decompress((DATA / build.BUCKET_FILES[bucket]).read_bytes())


def _rows(bucket: str) -> list[dict]:
    return [
        json.loads(line)
        for line in _payload(bucket).decode().splitlines()
        if line.strip()
    ]


def _tokenizer():
    return (
        build.Tokenizer.from_file(str(build.DEFAULT_TOKENIZER))
        if build.DEFAULT_TOKENIZER.exists()
        else None
    )


def test_counts_unique_prompts_and_the_vllm_schema():
    for bucket, _target, count, output_tokens in build.BUCKETS:
        rows = _rows(bucket)
        assert len(rows) == count
        assert len({row["prompt"] for row in rows}) == count
        for row in rows:
            assert set(row) == {"prompt", "output_tokens"}
            assert row["output_tokens"] == output_tokens
            assert row["prompt"].startswith("Instruction:")
            assert "### FILE: vllm/" in row["prompt"]
            assert "extremely detailed" in row["prompt"]


def test_no_prompt_contains_a_deepseek_special_token():
    for bucket in build.BUCKET_FILES:
        for index, row in enumerate(_rows(bucket)):
            match = build.SPECIAL_TOKEN_RE.search(row["prompt"])
            assert match is None, f"{bucket}:{index} has {match.group(0)!r}"


def test_validate_rows_flags_a_special_token_prompt():
    rows = [
        {
            "prompt": build.INSTRUCTION + "### FILE: vllm/x.py\n<｜fim▁hole｜>",
            "output_tokens": 1000,
        }
    ]
    errors = build.validate_rows(rows, None, 1, 1, 1000)
    assert any("special token" in error for error in errors)


def test_the_special_token_pattern_matches_deepseek_tokens_only():
    for token in ("<｜fim▁begin｜>", "<｜▁pad▁｜>", "<｜deepseek_image｜>"):
        assert build.SPECIAL_TOKEN_RE.search(token)
    assert build.SPECIAL_TOKEN_RE.search("<|ascii pipes|>") is None


def test_every_prompt_hits_the_exact_token_target():
    tokenizer = _tokenizer()
    if tokenizer is None:
        pytest.skip("DeepSeek-V4.1-Flash tokenizer not available")
    for bucket, target, _count, _output_tokens in build.BUCKETS:
        for row in _rows(bucket):
            tokens = len(build.encode_ids(tokenizer, row["prompt"]))
            assert tokens == target


def test_manifest_pins_files_and_labels_our_output_lengths():
    manifest = json.loads(MANIFEST.read_text())
    assert manifest["source_revision"] == build.PINNED_REVISION
    assert manifest["license"] == "Apache-2.0"
    assert "not an AA setting" in manifest["note"]
    assert set(manifest["buckets"]) == {bucket for bucket, *_ in build.BUCKETS}
    for bucket, target, count, output_tokens in build.BUCKETS:
        record = manifest["buckets"][bucket]
        path = DATA / record["file"]
        compressed = path.read_bytes()
        payload = gzip.decompress(compressed)
        assert record["prompts"] == count
        assert record["target_input_tokens"] == target
        assert record["output_tokens"] == output_tokens
        assert record["tokens"] == {
            "min": target,
            "p50": target,
            "max": target,
        }
        assert "current methodology" in record["output_tokens_note"]
        assert hashlib.sha256(compressed).hexdigest() == record["compressed_sha256"]
        assert hashlib.sha256(payload).hexdigest() == record["uncompressed_sha256"]
        assert len(compressed) == record["compressed_bytes"]
        assert len(payload) == record["uncompressed_bytes"]
        assert record["prompts_sha256"] == build.prompts_sha256(_rows(bucket))


def test_the_shipped_files_are_small_and_gzip_is_deterministic():
    total = sum((DATA / name).stat().st_size for name in build.BUCKET_FILES.values())
    assert total < 3_000_000
    for bucket in build.BUCKET_FILES:
        compressed = (DATA / build.BUCKET_FILES[bucket]).read_bytes()
        assert build.gzip_bytes(gzip.decompress(compressed)) == compressed


def test_check_only_mode_rebuilds_and_passes():
    tokenizer = _tokenizer()
    if tokenizer is None:
        pytest.skip("DeepSeek-V4.1-Flash tokenizer not available")
    assert build.check_shipped(DATA, tokenizer) == 0
