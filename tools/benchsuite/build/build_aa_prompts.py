# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build fixed-length real-text prompts for the AA performance cells.

The existing speed cells use random tokens. This builder emits deterministic prompt
sets at 1K, 10K and 100K input tokens from this repository at a pinned commit, counted
with the DeepSeek-V4.1-Flash tokenizer. Each prompt is real Apache-2.0 source with an
instruction that asks for an exhaustive answer. Windows containing DeepSeek special
tokens (``<｜...｜>``) are rejected and rebuilt at the next salted start, because hosted
tokenizers re-encode them as control tokens or reject them.

Rows are JSONL in the ``vllm bench serve`` custom-dataset format::

    {"prompt": "...", "output_tokens": 1000}

``output_tokens`` is our fixed answer length for the set (1K: 1000, 10K: 1500,
100K: 2000). AA's current methodology does not state these minimums; do not label them
as AA settings. The files are deterministic gzip (mtime=0, level 9, no filename) to keep
the repo small; decompress to a ``.jsonl`` path before ``vllm bench serve``, which only
accepts ``.jsonl``, and pass ``--skip-chat-template`` to send the text unchanged.

    .venv/bin/python tools/benchsuite/build/build_aa_prompts.py
    .venv/bin/python tools/benchsuite/build/build_aa_prompts.py --check-only
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import regex as re
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "tools/benchsuite/data"
MANIFEST = "aa-prompts.manifest.json"
SOURCE_REPO = "cklxx/superinfer"
PINNED_REVISION = "c6a7d08e4fb055e27d65198513c5897ffbc2a193"
DEFAULT_TOKENIZER = (
    Path.home() / "superinfer-logs/drafter-survey/tok/DeepSeek-V4.1-Flash.json"
)
# bucket, target input tokens, prompt count, fixed answer length
BUCKETS = (
    ("1k", 1_000, 64, 1_000),
    ("10k", 10_000, 32, 1_500),
    ("100k", 100_000, 16, 2_000),
)
BUCKET_FILES = {bucket: f"aa-prompts-{bucket}.jsonl.gz" for bucket, *_ in BUCKETS}
OUTPUT_TOKENS_NOTE = (
    "our fixed answer length for this prompt set; AA's current methodology does "
    "not state 1000/1500/2000 answer-token minimums"
)
# DeepSeek special tokens (FIM, pad, image, ...) survive decode with
# skip_special_tokens=False. A hosted tokenizer re-encodes them as control tokens
# (or rejects them, for <｜deepseek_image｜>), so no prompt may contain one.
SPECIAL_TOKEN_RE = re.compile(r"<｜[^｜>]{1,40}｜>")
INSTRUCTION = (
    "Instruction: The following is a real excerpt from the vLLM codebase at a "
    "pinned commit. Write an extremely detailed engineering analysis of it: trace "
    "the control flow, explain the data structures and concurrency model, identify "
    "failure modes and performance bottlenecks, and propose concrete tests. Be "
    "exhaustive and do not stop early.\n\nCode excerpt:\n"
)


class PromptError(RuntimeError):
    """The pinned source or tokenizer cannot produce the requested prompt."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git(*args: str, stdin: bytes | None = None) -> bytes:
    proc = subprocess.run(
        ["git", *args], cwd=ROOT, input=stdin, capture_output=True, check=False
    )
    if proc.returncode:
        raise PromptError(f"git {' '.join(args)} failed: {proc.stderr.decode()[:400]}")
    return proc.stdout


def read_source_files(revision: str) -> list[tuple[str, str]]:
    """Return sorted Apache-2.0 Python files under vllm/ at the pinned revision."""
    listing = _git("ls-tree", "-r", "-l", revision, "--", "vllm/").decode()
    blobs = []
    for line in listing.splitlines():
        meta, path = line.split("\t", 1)
        _mode, kind, sha, _size = meta.split()
        if kind != "blob" or not path.endswith(".py") or "/third_party/" in path:
            continue
        blobs.append((path, sha))
    blobs.sort()

    request = "".join(f"{sha}\n" for _, sha in blobs).encode()
    payload = _git("cat-file", "--batch", stdin=request)
    contents: dict[str, str] = {}
    offset = 0
    for path, _sha in blobs:
        newline = payload.index(b"\n", offset)
        header = payload[offset:newline].decode().split()
        offset = newline + 1
        if len(header) != 3 or header[1] != "blob":
            raise PromptError(f"unexpected cat-file header for {path}: {header}")
        size = int(header[2])
        contents[path] = payload[offset : offset + size].decode(
            "utf-8", errors="ignore"
        )
        offset += size + 1
    return [
        (path, text)
        for path, text in contents.items()
        if text and "SPDX-License-Identifier: Apache-2.0" in text[:400]
    ]


def encode_ids(tokenizer: Tokenizer, text: str) -> list[int]:
    return tokenizer.encode(text, add_special_tokens=False).ids


def collect_context(
    files: list[tuple[str, str]],
    tokenizer: Tokenizer,
    start: int,
    budget: int,
) -> list[int]:
    """Take exactly ``budget`` real source tokens starting at file ``start``."""
    context_ids: list[int] = []
    cursor = start
    while len(context_ids) < budget:
        path, text = files[cursor % len(files)]
        block = f"### FILE: {path}\n{text}\n"
        block_ids = encode_ids(tokenizer, block)
        take = min(len(block_ids), budget - len(context_ids))
        context_ids.extend(block_ids[:take])
        cursor += 1
    return context_ids


def build_prompt(
    files: list[tuple[str, str]],
    tokenizer: Tokenizer,
    bucket: str,
    index: int,
    target_tokens: int,
) -> tuple[str, int]:
    """Build one prompt with exactly ``target_tokens`` input tokens."""
    instruction_ids = encode_ids(tokenizer, INSTRUCTION)
    if target_tokens <= len(instruction_ids):
        raise PromptError(
            f"{bucket}: target {target_tokens} is smaller than instruction"
        )
    start = int(
        hashlib.sha256(f"aa-prompts:{bucket}:{index}".encode()).hexdigest()[:16], 16
    ) % len(files)
    budget = target_tokens - len(instruction_ids)
    prompt = ""
    actual = -1
    for _ in range(12):
        context_ids = collect_context(files, tokenizer, start, budget)
        prompt = tokenizer.decode(
            instruction_ids + context_ids, skip_special_tokens=False
        )
        actual = len(encode_ids(tokenizer, prompt))
        if actual == target_tokens:
            return prompt, actual
        budget += target_tokens - actual
        if budget <= 0:
            raise PromptError(f"{bucket}:{index} budget fell below zero")
    raise PromptError(
        f"{bucket}:{index} token count {actual} != target {target_tokens}"
    )


def build_bucket(
    files: list[tuple[str, str]],
    tokenizer: Tokenizer,
    bucket: str,
    target_tokens: int,
    count: int,
    output_tokens: int,
) -> list[dict]:
    rows = []
    seen: set[str] = set()
    for index in range(count):
        salt = 0
        while True:
            prompt, _tokens = build_prompt(
                files,
                tokenizer,
                f"{bucket}:{salt}" if salt else bucket,
                index,
                target_tokens,
            )
            if prompt not in seen and not SPECIAL_TOKEN_RE.search(prompt):
                break
            salt += 1
        seen.add(prompt)
        rows.append({"prompt": prompt, "output_tokens": output_tokens})
    return rows


def rows_payload(rows: list[dict]) -> bytes:
    return "".join(
        json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
        for row in rows
    ).encode()


def gzip_bytes(payload: bytes) -> bytes:
    """Deterministic gzip: mtime=0, no filename, fixed compression level."""
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0, compresslevel=9) as handle:
        handle.write(payload)
    return buffer.getvalue()


def prompts_sha256(rows: list[dict]) -> str:
    return sha256_bytes("\n".join(row["prompt"] for row in rows).encode())


def stats(values: list[int]) -> dict:
    ordered = sorted(values)
    return {
        "min": min(ordered),
        "p50": ordered[(len(ordered) - 1) // 2],
        "max": max(ordered),
    }


def validate_rows(
    rows: list[dict],
    tokenizer: Tokenizer | None,
    target_tokens: int,
    count: int,
    output_tokens: int,
) -> list[str]:
    errors: list[str] = []
    if len(rows) != count:
        errors.append(f"{len(rows)} rows != {count}")
    prompts = [row.get("prompt") for row in rows]
    if len(set(prompts)) != len(rows):
        errors.append("duplicate prompts")
    for index, row in enumerate(rows):
        if set(row) != {"prompt", "output_tokens"}:
            errors.append(f"row {index}: unexpected fields {sorted(row)}")
            continue
        if not isinstance(row["prompt"], str) or not row["prompt"]:
            errors.append(f"row {index}: empty prompt")
            continue
        if row["output_tokens"] != output_tokens:
            errors.append(
                f"row {index}: output_tokens {row['output_tokens']} != {output_tokens}"
            )
        if INSTRUCTION not in row["prompt"]:
            errors.append(f"row {index}: instruction missing")
        if "### FILE: vllm/" not in row["prompt"]:
            errors.append(f"row {index}: no real source file header")
        special = SPECIAL_TOKEN_RE.search(row["prompt"])
        if special is not None:
            errors.append(f"row {index}: special token {special.group(0)}")
        if tokenizer is not None:
            tokens = len(encode_ids(tokenizer, row["prompt"]))
            if tokens != target_tokens:
                errors.append(f"row {index}: {tokens} tokens != target {target_tokens}")
    return errors


def check_shipped(out_dir: Path, tokenizer: Tokenizer | None) -> int:
    manifest_path = out_dir / MANIFEST
    if not manifest_path.exists():
        print(f"BENCHSUITE: missing {manifest_path}")
        return 1
    manifest = json.loads(manifest_path.read_text())
    failures: list[str] = []
    files = read_source_files(manifest["source_revision"])
    for bucket, target_tokens, count, output_tokens in BUCKETS:
        record = manifest["buckets"].get(bucket)
        if record is None:
            failures.append(f"{bucket}: missing manifest entry")
            continue
        path = out_dir / record["file"]
        if not path.exists():
            failures.append(f"{bucket}: missing {path.name}")
            continue
        compressed = path.read_bytes()
        if sha256_bytes(compressed) != record["compressed_sha256"]:
            failures.append(f"{bucket}: compressed sha256 mismatch")
        if len(compressed) != record["compressed_bytes"]:
            failures.append(f"{bucket}: compressed bytes mismatch")
        payload = gzip.decompress(compressed)
        if sha256_bytes(payload) != record["uncompressed_sha256"]:
            failures.append(f"{bucket}: uncompressed sha256 mismatch")
        if len(payload) != record["uncompressed_bytes"]:
            failures.append(f"{bucket}: uncompressed bytes mismatch")
        if gzip_bytes(payload) != compressed:
            failures.append(f"{bucket}: gzip is not deterministic")
        rows = [
            json.loads(line) for line in payload.decode().splitlines() if line.strip()
        ]
        failures.extend(
            validate_rows(rows, tokenizer, target_tokens, count, output_tokens)
        )
        if prompts_sha256(rows) != record["prompts_sha256"]:
            failures.append(f"{bucket}: prompt sha256 mismatch")
        if tokenizer is not None:
            rebuilt = build_bucket(
                files, tokenizer, bucket, target_tokens, count, output_tokens
            )
            if prompts_sha256(rebuilt) != prompts_sha256(rows):
                failures.append(f"{bucket}: rebuild differs from shipped prompts")
    if failures:
        print("BENCHSUITE: FAILED")
        for failure in failures[:20]:
            print(f"  {failure}")
        return 1
    print("BENCHSUITE: aa-prompts OK")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default=PINNED_REVISION)
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR)
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path(os.environ.get("BENCHSUITE_TOKENIZER", DEFAULT_TOKENIZER)),
    )
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)

    tokenizer = None
    if args.tokenizer.exists():
        tokenizer = Tokenizer.from_file(str(args.tokenizer))
    elif args.check_only:
        print(f"BENCHSUITE: tokenizer missing at {args.tokenizer}; deep checks skipped")
    else:
        print(f"BENCHSUITE: tokenizer not found at {args.tokenizer}")
        return 1

    if args.check_only:
        return check_shipped(args.out_dir, tokenizer)
    if tokenizer is None:
        return 1

    files = read_source_files(args.revision)
    if len(files) < 100:
        raise PromptError(f"only {len(files)} source files at {args.revision}")
    tokenizer_sha = sha256_bytes(args.tokenizer.read_bytes())
    manifest = {
        "schema_version": 1,
        "generator": "tools/benchsuite/build/build_aa_prompts.py",
        "source": SOURCE_REPO,
        "source_revision": args.revision,
        "license": "Apache-2.0",
        "tokenizer": str(args.tokenizer),
        "tokenizer_sha256": tokenizer_sha,
        "instruction": INSTRUCTION,
        "note": (
            "Fixed-length real-text speed prompts. output_tokens is our fixed "
            "answer length, not an AA setting."
        ),
        "output_tokens_note": OUTPUT_TOKENS_NOTE,
        "special_tokens": {
            "rejected_regex": SPECIAL_TOKEN_RE.pattern,
            "note": (
                "Windows matching this regex are rejected and rebuilt at the "
                "next salted start; hosted tokenizers encode them as control "
                "tokens or reject them."
            ),
        },
        "buckets": {},
        "gzip": {"mtime": 0, "compresslevel": 9, "filename": None},
        "vllm_bench": {
            "dataset_name": "custom",
            "skip_chat_template": True,
            "custom_output_len": "overrides output_tokens per bucket",
            "note": (
                "CustomDataset accepts .jsonl only; decompress each .jsonl.gz to a "
                ".jsonl path before vllm bench serve"
            ),
        },
    }
    for bucket, target_tokens, count, output_tokens in BUCKETS:
        rows = build_bucket(
            files, tokenizer, bucket, target_tokens, count, output_tokens
        )
        errors = validate_rows(rows, tokenizer, target_tokens, count, output_tokens)
        if errors:
            raise PromptError("\n".join(errors[:20]))
        payload = rows_payload(rows)
        compressed = gzip_bytes(payload)
        name = BUCKET_FILES[bucket]
        (args.out_dir / name).write_bytes(compressed)
        manifest["buckets"][bucket] = {
            "file": name,
            "prompts": count,
            "target_input_tokens": target_tokens,
            "tokens": stats(
                [len(encode_ids(tokenizer, row["prompt"])) for row in rows]
            ),
            "output_tokens": output_tokens,
            "output_tokens_note": OUTPUT_TOKENS_NOTE,
            "compressed_sha256": sha256_bytes(compressed),
            "uncompressed_sha256": sha256_bytes(payload),
            "compressed_bytes": len(compressed),
            "uncompressed_bytes": len(payload),
            "prompts_sha256": prompts_sha256(rows),
        }
        print(
            f"BENCHSUITE: aa-prompts bucket={bucket} prompts={count} "
            f"tokens={target_tokens} output_tokens={output_tokens} "
            f"compressed_bytes={len(compressed)} "
            f"uncompressed_bytes={len(payload)} "
            f"compressed_sha256={sha256_bytes(compressed)[:16]} "
            f"uncompressed_sha256={sha256_bytes(payload)[:16]}"
        )
    manifest_path = args.out_dir / MANIFEST
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"BENCHSUITE: aa-prompts files={len(BUCKETS)} manifest={manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
