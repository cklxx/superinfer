#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validate an AA-shaped dataset directory and optionally materialize it.

The checks are the dataset's contract: every prompt re-tokenizes to its
recorded count, every record carries its pinned source, contexts are unique
and non-overlapping, and no Project Gutenberg boilerplate survives. Exits
non-zero if any check fails.

``--materialize DIR`` writes plain ``.jsonl`` files, which is what
``vllm bench serve --dataset-name custom`` reads.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import statistics
import sys
from pathlib import Path

from tokenizers import Tokenizer

TEMPLATE_PREFIX = "The passage below is an excerpt from "
BANNED = ("project gutenberg", "gutenberg.org")
TOLERANCE = 0.03


def sha256_text(text: str) -> str:
    """Return the hex SHA-256 of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 of a file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_records(path: Path) -> list[dict]:
    """Read a gzipped JSONL workload into dictionaries.

    Raises:
        ValueError: If a line is not a JSON object.

    """
    text = gzip.decompress(path.read_bytes()).decode("utf-8")
    records = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        item = json.loads(line)
        if not isinstance(item, dict):
            raise ValueError(f"{path.name}:{number}: line is not an object")
        records.append(item)
    return records


def check_record(
    record: dict,
    workload: dict,
    sources: dict[str, dict],
    tokenizer: Tokenizer,
    sep: str,
) -> list[str]:
    """Return every contract problem found in one record."""
    problems = []
    rid = record.get("id", "<no id>")
    prompt = record.get("prompt")
    if not isinstance(prompt, str) or not prompt:
        return [f"{rid}: prompt is missing or not a string"]
    if not prompt.startswith(TEMPLATE_PREFIX):
        problems.append(f"{rid}: prompt does not start with the instruction")
    if sep not in prompt:
        problems.append(f"{rid}: prompt has no instruction/context separator")
    else:
        excerpt = prompt.split(sep, 1)[1]
        if record.get("context_sha256") != sha256_text(excerpt):
            problems.append(f"{rid}: context_sha256 does not match the excerpt")
        if len(excerpt) < 100:
            problems.append(f"{rid}: excerpt is shorter than 100 characters")
        for banned in BANNED:
            if banned in excerpt.lower():
                problems.append(f"{rid}: excerpt contains {banned!r}")
    if record.get("prompt_sha256") != sha256_text(prompt):
        problems.append(f"{rid}: prompt_sha256 does not match the prompt")
    count = len(tokenizer.encode(prompt, add_special_tokens=False).ids)
    if count != record.get("input_tokens"):
        problems.append(
            f"{rid}: prompt re-tokenizes to {count}, "
            f"record says {record.get('input_tokens')}"
        )
    target = workload["input_len"]
    if abs(count - target) > max(10, target * TOLERANCE):
        problems.append(f"{rid}: {count} tokens is outside {target} +/-3%")
    if record.get("workload") != workload["id"]:
        problems.append(f"{rid}: workload field does not match the file")
    if record.get("output_tokens") != workload["output_tokens"]:
        problems.append(f"{rid}: output_tokens differs from the workload spec")
    if record.get("min_answer_tokens") != workload["output_tokens"]:
        problems.append(f"{rid}: min_answer_tokens differs from output_tokens")
    source = sources.get(record.get("source_id"))
    if source is None:
        problems.append(f"{rid}: unknown source_id {record.get('source_id')!r}")
    else:
        if record.get("source_sha256") != source["sha256"]:
            problems.append(f"{rid}: source_sha256 differs from the manifest")
        start = record.get("excerpt_start_char")
        end = record.get("excerpt_end_char")
        if not isinstance(start, int) or not isinstance(end, int) or start >= end:
            problems.append(f"{rid}: excerpt character interval is invalid")
        elif end > source["cleaned_chars"]:
            problems.append(f"{rid}: excerpt ends past the cleaned source")
    return problems


def validate(dataset_dir: Path, tokenizer_path: Path) -> tuple[list[str], dict]:
    """Validate every workload, returning problems and parsed records.

    Args:
        dataset_dir: Directory holding ``manifest.json`` and the gzipped JSONL.
        tokenizer_path: Tokenizer that must match the manifest's hash.

    Returns:
        ``(problems, records_by_workload)``. An empty problem list means the
        directory satisfies the documented contract.

    """
    problems: list[str] = []
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.exists():
        return [f"{manifest_path} is missing"], {}
    manifest = json.loads(manifest_path.read_text())
    if sha256_file(tokenizer_path) != manifest["tokenizer"]["sha256"]:
        return ["tokenizer sha256 does not match the manifest"], {}
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    sep = manifest["separator"]
    sources = {source["id"]: source for source in manifest["sources"]}
    records_by_workload: dict[str, list[dict]] = {}
    ids: set[str] = set()
    prompts: set[str] = set()
    contexts: set[str] = set()
    intervals: dict[str, list[tuple[int, int, str]]] = {
        source_id: [] for source_id in sources
    }
    for workload in manifest["workloads"]:
        path = dataset_dir / f"{workload['file']}.gz"
        if not path.exists():
            problems.append(f"{path.name} is missing")
            continue
        try:
            records = read_records(path)
        except ValueError as error:
            problems.append(str(error))
            continue
        records_by_workload[workload["id"]] = records
        if len(records) != workload["records"]:
            problems.append(
                f"{workload['id']}: {len(records)} records, "
                f"manifest says {workload['records']}"
            )
        for record in records:
            problems.extend(check_record(record, workload, sources, tokenizer, sep))
            rid = record.get("id")
            if rid in ids:
                problems.append(f"{rid}: duplicate id")
            ids.add(rid)
            prompt = record.get("prompt", "")
            if prompt in prompts:
                problems.append(f"{rid}: duplicate prompt")
            prompts.add(prompt)
            context = record.get("context_sha256")
            if context in contexts:
                problems.append(f"{rid}: duplicate context")
            contexts.add(context)
            source_id = record.get("source_id")
            if source_id in intervals:
                intervals[source_id].append(
                    (
                        record.get("excerpt_start_char", 0),
                        record.get("excerpt_end_char", 0),
                        rid,
                    )
                )
        counts = [record["input_tokens"] for record in records]
        if counts:
            stats = (
                ("input_tokens_min", min(counts)),
                ("input_tokens_median", statistics.median(counts)),
                ("input_tokens_max", max(counts)),
            )
            for key, value in stats:
                if workload[key] != value:
                    problems.append(
                        f"{workload['id']}: manifest {key}={workload[key]} "
                        f"but the records give {value}"
                    )
            print(
                f"VALIDATE: workload={workload['id']} records={len(records)} "
                f"input={min(counts)}/{statistics.median(counts):.0f}/{max(counts)} "
                f"target={workload['input_len']} "
                f"output={workload['output_tokens']}"
            )
    for source_id, spans in intervals.items():
        spans.sort()
        for (_, end, first), (start, _, second) in zip(spans, spans[1:]):
            if start < end:
                problems.append(
                    f"{source_id}: {first} and {second} have overlapping excerpts"
                )
    return problems, records_by_workload


def main() -> None:
    """Validate a dataset directory and optionally write plain JSONL."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--materialize", type=Path)
    args = parser.parse_args()
    problems, records = validate(args.dir, args.tokenizer)
    if problems:
        for problem in problems:
            print(f"VALIDATE-FAIL: {problem}")
        print(f"VALIDATE-FAIL: {len(problems)} problem(s)")
        sys.exit(1)
    if args.materialize:
        args.materialize.mkdir(parents=True, exist_ok=True)
        manifest = json.loads((args.dir / "manifest.json").read_text())
        for workload in manifest["workloads"]:
            name = workload["file"]
            data = gzip.decompress((args.dir / f"{name}.gz").read_bytes())
            (args.materialize / name).write_bytes(data)
        print(f"MATERIALIZE: {args.materialize}")
    total = sum(len(records) for records in records.values())
    print(f"VALIDATE: ok workloads={len(records)} records={total} dir={args.dir}")


if __name__ == "__main__":
    main()
