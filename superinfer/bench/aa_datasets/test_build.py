# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for the AA-shaped dataset builder and validator.

The contract: a build from pinned sources is deterministic, every prompt
re-tokenizes to its recorded count within the workload tolerance, contexts
are unique and non-overlapping, and the JSONL satisfies vLLM's
CustomDataset contract (a string ``prompt`` and an integer
``output_tokens`` on every line).
"""

from __future__ import annotations

import gzip
import json
import subprocess
import sys
from pathlib import Path

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from superinfer.bench.aa_datasets import build as builder
from superinfer.bench.aa_datasets import validate as validator

HEADER = "*** START OF THE PROJECT GUTENBERG EBOOK SYNTHETIC BOOK ***\n"
FOOTER = "\n*** END OF THE PROJECT GUTENBERG EBOOK SYNTHETIC BOOK ***\n"

SPEC = {
    "version": "test",
    "created": "2026-01-01",
    "license": "public domain (test fixture)",
    "seed": 7,
    "chat_template_tokens": 0,
    "separator": "\n\n---\n\n",
    "workloads": [
        {
            "id": "tiny",
            "input_len": 220,
            "output_tokens": 20,
            "min_answer_words": 15,
            "records": 4,
        },
        {
            "id": "small",
            "input_len": 400,
            "output_tokens": 30,
            "min_answer_words": 25,
            "records": 3,
        },
    ],
}

CORPUS_WORDS = 3000


def corpus(prefix: str) -> list[str]:
    """Return a deterministic synthetic body of CORPUS_WORDS words."""
    return [f"{prefix}{index % 200:03d}" for index in range(CORPUS_WORDS)]


def make_source(tmp_path: Path, source_id: str, words: list[str]) -> dict:
    """Write one synthetic Gutenberg-style source and return its pin."""
    text = HEADER + " ".join(words) + "\n" + FOOTER
    path = tmp_path / f"{source_id}.txt"
    path.write_text(text, encoding="utf-8")
    data = path.read_bytes()
    return {
        "id": source_id,
        "title": f"Book {source_id}",
        "author": "A. Author",
        "translator": "",
        "repo": f"test/{source_id}",
        "file": f"{source_id}.txt",
        "local_file": f"{source_id}.txt",
        "url": f"https://example.invalid/{source_id}.txt",
        "git_blob_sha1": "0" * 40,
        "sha256": builder.sha256_bytes(data),
        "bytes": len(data),
    }


def make_tokenizer(tmp_path: Path, words: list[str]) -> Path:
    """Write a whitespace WordLevel tokenizer covering the corpus."""
    vocab = {"[UNK]": 0}
    for word in words:
        vocab.setdefault(word, len(vocab))
    tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    return path


def write_dataset(
    tmp_path: Path, spec: dict = SPEC
) -> tuple[Path, Path, dict, dict[str, str]]:
    """Build a small dataset into a directory laid out like the real one."""
    words = corpus("w")
    other = corpus("v")
    sources = [
        make_source(tmp_path, "alpha", words),
        make_source(tmp_path, "beta", other),
    ]
    tokenizer_path = make_tokenizer(tmp_path, words + other)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    source_texts = {
        source["id"]: builder.strip_gutenberg(
            (tmp_path / source["local_file"]).read_text(encoding="utf-8")
        )
        for source in sources
    }
    manifest, files = builder.build(
        spec, sources, source_texts, tokenizer, tokenizer_path
    )
    out = tmp_path / "dataset"
    out.mkdir()
    for name, text in files.items():
        (out / f"{name}.gz").write_bytes(gzip.compress(text.encode("utf-8"), mtime=0))
    (out / "manifest.json").write_text(json.dumps(manifest))
    (out / "DATASET-CARD.md").write_text(builder.render_card(manifest))
    return out, tokenizer_path, manifest, files


def records(files: dict[str, str], name: str) -> list[dict]:
    """Parse one workload's JSONL text."""
    return [json.loads(line) for line in files[name].splitlines()]


def test_strip_gutenberg_removes_the_header_and_footer():
    body = builder.strip_gutenberg(HEADER + "Alpha beta gamma.\n" + FOOTER)
    assert body.strip() == "Alpha beta gamma."
    assert "PROJECT GUTENBERG" not in body.upper()
    with pytest.raises(SystemExit):
        builder.strip_gutenberg("a book with no markers")


def test_every_prompt_hits_its_workload_shape(tmp_path):
    _, tokenizer_path, manifest, files = write_dataset(tmp_path)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    for workload in manifest["workloads"]:
        rows = records(files, workload["file"])
        assert len(rows) == workload["records"]
        for row in rows:
            count = len(tokenizer.encode(row["prompt"]).ids)
            assert count == row["input_tokens"]
            assert abs(count - workload["input_len"]) <= (
                0.03 * workload["input_len"] + 1
            )
            assert row["output_tokens"] == workload["output_tokens"]
            assert row["min_answer_tokens"] == workload["output_tokens"]
            assert row["prompt"].startswith(validator.TEMPLATE_PREFIX)
            assert row["workload"] == workload["id"]


def test_rebuild_is_byte_identical(tmp_path):
    words = corpus("w")
    sources = [make_source(tmp_path, "alpha", words)]
    tokenizer_path = make_tokenizer(tmp_path, words)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    source_texts = {
        "alpha": builder.strip_gutenberg(
            (tmp_path / "alpha.txt").read_text(encoding="utf-8")
        )
    }
    first, first_files = builder.build(
        SPEC, sources, source_texts, tokenizer, tokenizer_path
    )
    second, second_files = builder.build(
        SPEC, sources, source_texts, tokenizer, tokenizer_path
    )
    assert first == second
    assert first_files == second_files


def test_contexts_are_unique_and_do_not_overlap(tmp_path):
    _, _, manifest, files = write_dataset(tmp_path)
    seen = set()
    spans: dict[str, list[tuple[int, int]]] = {
        source["id"]: [] for source in manifest["sources"]
    }
    for workload in manifest["workloads"]:
        for row in records(files, workload["file"]):
            assert row["context_sha256"] not in seen
            seen.add(row["context_sha256"])
            spans[row["source_id"]].append(
                (row["excerpt_start_char"], row["excerpt_end_char"])
            )
    for source_spans in spans.values():
        source_spans.sort()
        for (_, end), (start, _) in zip(source_spans, source_spans[1:]):
            assert start >= end


def test_validate_accepts_a_clean_build(tmp_path):
    out, tokenizer_path, _, _ = write_dataset(tmp_path)
    problems, parsed = validator.validate(out, tokenizer_path)
    assert problems == []
    assert sum(len(rows) for rows in parsed.values()) == 7


def test_validate_rejects_a_tampered_prompt(tmp_path):
    out, tokenizer_path, manifest, _ = write_dataset(tmp_path)
    path = out / "aa-tiny.jsonl.gz"
    rows = [
        json.loads(line)
        for line in gzip.decompress(path.read_bytes()).decode().splitlines()
    ]
    rows[0]["prompt"] += " tampered"
    path.write_bytes(
        gzip.compress("\n".join(json.dumps(row) for row in rows).encode(), mtime=0)
    )
    problems, _ = validator.validate(out, tokenizer_path)
    assert any("prompt_sha256" in problem for problem in problems)
    assert any("re-tokenizes" in problem for problem in problems)


def test_validate_rejects_the_wrong_tokenizer(tmp_path):
    out, _, _, _ = write_dataset(tmp_path)
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    other = make_tokenizer(other_dir, corpus("x"))
    problems, _ = validator.validate(out, other)
    assert problems == ["tokenizer sha256 does not match the manifest"]


def test_materialize_writes_the_custom_dataset_contract(tmp_path):
    out, tokenizer_path, manifest, _ = write_dataset(tmp_path)
    materialized = tmp_path / "plain"
    proc = subprocess.run(
        [
            sys.executable,
            str(Path(validator.__file__)),
            "--dir",
            str(out),
            "--tokenizer",
            str(tokenizer_path),
            "--materialize",
            str(materialized),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert "VALIDATE: ok" in proc.stdout
    for workload in manifest["workloads"]:
        path = materialized / workload["file"]
        assert path.name.endswith(".jsonl")
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert len(rows) == workload["records"]
        for row in rows:
            assert isinstance(row["prompt"], str)
            assert isinstance(row["output_tokens"], int)


def test_a_wrong_source_size_is_fatal(tmp_path):
    words = corpus("w")
    source = make_source(tmp_path, "alpha", words)
    source["bytes"] += 1
    with pytest.raises(SystemExit):
        builder.load_source(source, tmp_path, download=False)


def test_a_missing_source_is_fatal_without_download(tmp_path):
    words = corpus("w")
    source = make_source(tmp_path, "alpha", words)
    (tmp_path / source["local_file"]).unlink()
    with pytest.raises(SystemExit):
        builder.load_source(source, tmp_path, download=False)


def test_the_committed_spec_has_the_aa_workloads():
    spec = json.loads((Path(builder.__file__).parent / "spec.json").read_text())
    shapes = [
        (
            workload["id"],
            workload["input_len"],
            workload["output_tokens"],
            workload["records"],
        )
        for workload in spec["workloads"]
    ]
    assert shapes == [
        ("1k", 1000, 1000, 32),
        ("10k", 10000, 1500, 16),
        ("100k", 100000, 2000, 16),
    ]


def test_the_committed_sources_are_pinned():
    pinned = json.loads((Path(builder.__file__).parent / "sources.json").read_text())
    sources = pinned["sources"]
    assert len(sources) == 9
    assert len({source["id"] for source in sources}) == len(sources)
    for source in sources:
        assert len(source["sha256"]) == 64
        assert len(source["git_blob_sha1"]) == 40
        assert source["bytes"] > 1_000_000
        assert source["repo"] in source["url"]
        assert source["file"] in source["url"]
