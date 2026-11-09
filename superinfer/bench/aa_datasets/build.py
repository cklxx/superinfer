#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build AA-shaped long-form benchmark datasets from public-domain books.

Artificial Analysis defines its performance workloads by input and answer
length, not by a fixed prompt set. This builder produces unique prompts at
those shapes from pinned Project Gutenberg texts. A rebuild from the pinned
sources and tokenizer is byte-identical.

The prompts are AA-shaped, not AA's prompts: the numbers measured from them
are not AA headlines.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import re
import statistics
import urllib.request
from array import array
from pathlib import Path

from tokenizers import Tokenizer

BOM = chr(0xFEFF)

START_RE = re.compile(
    r"^\*\*\* ?START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*\s*$",
    re.IGNORECASE | re.MULTILINE,
)
END_RE = re.compile(
    r"^\*\*\* ?END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*\s*$",
    re.IGNORECASE | re.MULTILINE,
)

ANGLES = (
    (
        "argument",
        "Identify the central argument or theme the passage develops and trace "
        "how it develops. Explain what the passage is doing, not only what it says.",
    ),
    (
        "rhetoric",
        "Analyze the author's rhetorical and stylistic choices: sentence "
        "structure, imagery, repetition, tone, and point of view. Explain the "
        "effect of specific choices with quotations.",
    ),
    (
        "context",
        "Place the passage in its historical, social, or intellectual context. "
        "Explain what assumptions it reflects and how those assumptions shape "
        "its meaning.",
    ),
    (
        "structure",
        "Explain how the passage is organized: what it sets up, where it turns, "
        "and how its parts produce the overall effect.",
    ),
    (
        "voices",
        "Analyze the characters, voices, or figures in the passage: their "
        "motivations, relationships, and how the text presents them.",
    ),
    (
        "comparison",
        "Connect the passage to the larger work and to comparable texts or "
        "traditions. Explain what the passage reveals about the work's aims.",
    ),
)

INSTRUCTION = (
    "The passage below is an excerpt from {title} by {author}. Write a detailed "
    "critical essay of at least {words} words about it. {angle} Support every "
    "claim with specific evidence from the passage, including short quotations. "
    "Write continuous prose, not an outline or a summary. If the excerpt begins "
    "or ends mid-passage, work with what is present."
)


def sha256_bytes(data: bytes) -> str:
    """Return the hex SHA-256 of a byte string."""
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    """Return the hex SHA-256 of UTF-8 text."""
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 of a file's bytes."""
    return sha256_bytes(path.read_bytes())


def strip_gutenberg(text: str) -> str:
    """Return the book body with the Project Gutenberg header and license removed.

    Args:
        text: The full source file as UTF-8 text.

    Returns:
        The text between the start and end markers, newline-normalized.

    Raises:
        SystemExit: If either marker is missing or out of order.

    """
    text = text.replace("\r\n", "\n").replace("\r", "\n").lstrip(BOM)
    start = START_RE.search(text)
    end = END_RE.search(text)
    if start is None or end is None or end.start() <= start.end():
        raise SystemExit("source lacks usable Project Gutenberg start/end markers")
    return text[start.end() : end.start()].strip() + "\n"


def load_source(source: dict, source_dir: Path, download: bool) -> str:
    """Load one pinned source, verify its hash, and return the cleaned body.

    Args:
        source: One entry from ``sources.json``.
        source_dir: Directory holding files named by ``source['local_file']``.
        download: Fetch the file from ``source['url']`` when it is absent.

    Returns:
        The cleaned book text.

    Raises:
        SystemExit: If the file is absent, has the wrong size or hash, or has
            no Project Gutenberg markers.

    """
    path = source_dir / source["local_file"]
    if not path.exists():
        if not download:
            raise SystemExit(
                f"missing {path}; pass --download or place the source there"
            )
        request = urllib.request.Request(
            source["url"], headers={"User-Agent": "superinfer-aa-datasets"}
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            data = response.read()
        if len(data) != source["bytes"] or sha256_bytes(data) != source["sha256"]:
            raise SystemExit(f"{source['url']}: download does not match the pin")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    data = path.read_bytes()
    if len(data) != source["bytes"]:
        raise SystemExit(f"{path}: size {len(data)} != pinned {source['bytes']}")
    if sha256_bytes(data) != source["sha256"]:
        raise SystemExit(f"{path}: sha256 does not match the pinned source")
    return strip_gutenberg(data.decode("utf-8"))


def token_starts(tokenizer: Tokenizer, text: str) -> array:
    """Return the character offset of every token in ``text``."""
    encoding = tokenizer.encode(text, add_special_tokens=False)
    return array("i", (offset[0] for offset in encoding.offsets))


def _margin(budget: int) -> int:
    """Return the extra tokens kept beyond the excerpt budget while fitting."""
    return 128 if budget < 4000 else 256


def _snap_end(text: str, start: int, end: int) -> int:
    """Move ``end`` to a word boundary at or beyond the requested position."""
    end = max(start + 1, min(end, len(text)))
    while end < len(text) and not text[end - 1].isspace():
        end += 1
    return end


def fit_excerpt(
    tokenizer: Tokenizer, text: str, starts: array, start_token: int, budget: int
) -> tuple[str, int, int, int]:
    """Cut an excerpt of about ``budget`` tokens starting near ``start_token``.

    Args:
        tokenizer: Tokenizer used to count the excerpt.
        text: The cleaned source text.
        starts: Character offset of each token, from :func:`token_starts`.
        start_token: Approximate first token of the excerpt.
        budget: Target token count of the excerpt.

    Returns:
        ``(excerpt, tokens, start_char, end_char)`` where the excerpt is an
        exact substring of ``text`` and ``tokens`` is its measured length.

    """
    n_tokens = len(starts)
    margin = _margin(budget)
    start_token = max(0, min(start_token, n_tokens - budget - margin))
    start_char = starts[start_token]
    while start_char > 0 and not text[start_char - 1].isspace():
        start_char += 1
    end_token = min(n_tokens - 1, start_token + budget + margin)
    end_char = _snap_end(text, start_char, starts[end_token])
    for _ in range(6):
        excerpt = text[start_char:end_char]
        count = len(tokenizer.encode(excerpt, add_special_tokens=False).ids)
        tolerance = max(2, budget // 200)
        if abs(count - budget) <= tolerance:
            break
        width = end_char - start_char
        target = start_char + max(1, int(width * budget / max(count, 1)))
        if target < end_char:
            while target > start_char and not text[target - 1].isspace():
                target -= 1
        else:
            target = _snap_end(text, start_char, target)
        end_char = target
    raw = text[start_char:end_char]
    start_char += len(raw) - len(raw.lstrip())
    excerpt = raw.strip()
    end_char = start_char + len(excerpt)
    count = len(tokenizer.encode(excerpt, add_special_tokens=False).ids)
    return excerpt, count, start_char, end_char


def make_instruction(source: dict, words: int, angle: str) -> str:
    """Render the fixed essay instruction for one record."""
    author = source["author"]
    if source.get("translator"):
        author = f"{author}, translated by {source['translator']}"
    return INSTRUCTION.format(
        title=source["title"], author=author, words=words, angle=angle
    )


def _overlaps(
    used: list[tuple[int, int]], start: int, end: int, gap: int = 200
) -> bool:
    """Return whether ``[start, end]`` comes within ``gap`` chars of a used span."""
    for used_start, used_end in used:
        if start < used_end + gap and used_start < end + gap:
            return True
    return False


def pick_window(
    rng: random.Random,
    tokenizer: Tokenizer,
    text: str,
    starts: array,
    budget: int,
    used: list[tuple[int, int]],
) -> tuple[str, int, int, int] | None:
    """Pick a random non-overlapping excerpt from one source, or None."""
    n_tokens = len(starts)
    margin = _margin(budget)
    if n_tokens < budget + margin:
        return None
    max_start = n_tokens - budget - margin
    for _ in range(200):
        start_token = rng.randrange(0, max_start + 1)
        excerpt, count, start_char, end_char = fit_excerpt(
            tokenizer, text, starts, start_token, budget
        )
        if count and not _overlaps(used, start_char, end_char):
            return excerpt, count, start_char, end_char
    return None


def build(
    spec: dict,
    sources: list[dict],
    source_texts: dict[str, str],
    tokenizer: Tokenizer,
    tokenizer_path: Path,
) -> tuple[dict, dict[str, str]]:
    """Build every workload.

    Args:
        spec: The workload specification.
        sources: Pinned source entries, in allocation order.
        source_texts: Cleaned text keyed by source id.
        tokenizer: Tokenizer used for all token counts.
        tokenizer_path: Path recorded in the manifest.

    Returns:
        ``(manifest, files)`` where ``files`` maps output names to JSONL text.

    """
    rng = random.Random(spec["seed"])
    separator = spec["separator"]
    starts = {
        source["id"]: token_starts(tokenizer, source_texts[source["id"]])
        for source in sources
    }
    used: dict[str, list[tuple[int, int]]] = {source["id"]: [] for source in sources}
    workloads = sorted(spec["workloads"], key=lambda w: -w["input_len"])
    files: dict[str, str] = {}
    manifest_workloads = []
    offset = 0
    for workload in workloads:
        records = []
        input_counts = []
        for index in range(workload["records"]):
            angle_name, angle_text = ANGLES[index % len(ANGLES)]
            words = workload["min_answer_words"]
            first = (offset + index) % len(sources)
            picked = None
            for attempt in range(len(sources)):
                source = sources[(first + attempt) % len(sources)]
                instruction = make_instruction(source, words, angle_text)
                prefix = instruction + separator
                prefix_tokens = len(
                    tokenizer.encode(prefix, add_special_tokens=False).ids
                )
                budget = workload["input_len"] - prefix_tokens
                budget -= spec["chat_template_tokens"]
                if budget < 64:
                    raise SystemExit(
                        f"{workload['id']}: instruction leaves no room for context"
                    )
                result = pick_window(
                    rng,
                    tokenizer,
                    source_texts[source["id"]],
                    starts[source["id"]],
                    budget,
                    used[source["id"]],
                )
                if result is not None:
                    picked = (source, prefix, result)
                    break
            if picked is None:
                raise SystemExit(f"{workload['id']} record {index}: no source has room")
            source, prefix, (excerpt, excerpt_tokens, start_char, end_char) = picked
            used[source["id"]].append((start_char, end_char))
            prompt = prefix + excerpt
            input_tokens = len(tokenizer.encode(prompt, add_special_tokens=False).ids)
            record = {
                "id": f"aa-{workload['id']}-{index:03d}",
                "workload": workload["id"],
                "prompt": prompt,
                "output_tokens": int(workload["output_tokens"]),
                "input_tokens": input_tokens,
                "target_input_tokens": int(workload["input_len"]),
                "min_answer_tokens": int(workload["output_tokens"]),
                "min_answer_words": int(words),
                "angle": angle_name,
                "source_id": source["id"],
                "source_title": source["title"],
                "source_author": source["author"],
                "source_translator": source.get("translator", ""),
                "source_sha256": source["sha256"],
                "excerpt_start_char": start_char,
                "excerpt_end_char": end_char,
                "excerpt_tokens": excerpt_tokens,
                "context_sha256": sha256_text(excerpt),
                "prompt_sha256": sha256_text(prompt),
            }
            records.append(record)
            input_counts.append(input_tokens)
        name = f"aa-{workload['id']}.jsonl"
        files[name] = "".join(
            json.dumps(record, ensure_ascii=False) + "\n" for record in records
        )
        manifest_workloads.append(
            {
                "id": workload["id"],
                "file": name,
                "records": len(records),
                "input_len": int(workload["input_len"]),
                "output_tokens": int(workload["output_tokens"]),
                "min_answer_words": int(workload["min_answer_words"]),
                "input_tokens_min": min(input_counts),
                "input_tokens_median": statistics.median(input_counts),
                "input_tokens_max": max(input_counts),
            }
        )
        offset += workload["records"]
    manifest_workloads.sort(key=lambda workload: workload["input_len"])
    manifest = {
        "name": "superinfer-aa-shape",
        "version": spec["version"],
        "created": spec["created"],
        "seed": spec["seed"],
        "builder_sha256": sha256_file(Path(__file__)),
        "tokenizer": {
            "file": tokenizer_path.name,
            "sha256": sha256_file(tokenizer_path),
        },
        "chat_template_tokens": int(spec["chat_template_tokens"]),
        "separator": separator,
        "instruction": INSTRUCTION,
        "angles": [name for name, _ in ANGLES],
        "license": spec["license"],
        "answer_length": (
            "output_tokens is the AA minimum answer length. With --ignore-eos "
            "the request generates exactly that many tokens; without it the "
            "prompt asks for min_answer_words words of continuous prose. "
            "Reasoning tokens, if any, count toward output_tokens, so the "
            "answer-token minimum is unverified, as in the AA sweep."
        ),
        "workloads": manifest_workloads,
        "sources": [
            {
                **{
                    key: source[key]
                    for key in (
                        "id",
                        "title",
                        "author",
                        "repo",
                        "file",
                        "url",
                        "git_blob_sha1",
                        "sha256",
                        "bytes",
                    )
                },
                "translator": source.get("translator", ""),
                "cleaned_chars": len(source_texts[source["id"]]),
                "tokens": len(starts[source["id"]]),
            }
            for source in sources
        ],
    }
    return manifest, files


def render_card(manifest: dict) -> str:
    """Render the dataset card from the manifest."""
    lines = [
        f"# {manifest['name']} {manifest['version']}",
        "",
        "Long-form prompts at the shape of Artificial Analysis's performance",
        "workloads, built from public-domain books. AA-shaped, not AA's prompts:",
        "numbers measured on this dataset are not AA headlines.",
        "",
        "## Workloads",
        "",
        "| Workload | Records | Target input | Measured input min / median / max |"
        " Output tokens | Minimum answer words |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for workload in manifest["workloads"]:
        lines.append(
            f"| {workload['id']} | {workload['records']} | "
            f"{workload['input_len']} | {workload['input_tokens_min']} / "
            f"{workload['input_tokens_median']:.0f} / "
            f"{workload['input_tokens_max']} | "
            f"{workload['output_tokens']} | {workload['min_answer_words']} |"
        )
    lines += [
        "",
        "Input counts are DeepSeek-V4.1-Flash tokenizer counts of the prompt text,",
        "without the server chat template. The builder reserves "
        f"{manifest['chat_template_tokens']} tokens for that template.",
        "",
        "## Sources",
        "",
        "| id | title | author | translator | source tokens | sha256 |",
        "| --- | --- | --- | --- | ---: | --- |",
    ]
    for source in manifest["sources"]:
        lines.append(
            f"| {source['id']} | {source['title']} | {source['author']} | "
            f"{source.get('translator') or '-'} | {source['tokens']} | "
            f"`{source['sha256'][:12]}` |"
        )
    lines += [
        "",
        "Each source is pinned by byte count and SHA-256; the GITenberg git blob",
        "SHA-1 is in `manifest.json`. The Project Gutenberg header and license are",
        "removed from every excerpt. Every excerpt is a distinct, non-overlapping",
        "window; the dataset has "
        f"{sum(w['records'] for w in manifest['workloads'])} records, each with "
        "its own context.",
        "",
        "Reasoning tokens, if any, count toward `output_tokens`; the answer-token",
        "minimum is unverified, as in the AA sweep.",
        "",
        "## How the prompts were built",
        "",
        "Each record is a fixed instruction (one of six analytical angles) plus a",
        "contiguous excerpt from one source. The excerpt is fitted to the workload's",
        "input length by token count, snapped to word boundaries, and recorded with",
        "its source, character interval, and SHA-256. The build is seeded: the same",
        "pinned sources and tokenizer reproduce the same bytes.",
        "",
        "The prompt asks for an essay of at least `min_answer_words` words, which",
        "leaves roughly a 15% margin above the AA answer-token minimum at 1.3",
        "tokens per word. `output_tokens` is the AA minimum. A harness running with",
        "`--ignore-eos` generates exactly that many tokens; without it, the model",
        "stops on its own and the answer-token minimum is not enforced by the",
        "dataset.",
        "",
        "## Licensing",
        "",
        "All sources are public-domain works. The source files are Project Gutenberg",
        "texts served by GITenberg. Because the excerpts are modified versions, the",
        "Project Gutenberg header and license are removed, as that license requires",
        "for modified versions. Titles and authors are recorded for attribution.",
        "",
        "## Running",
        "",
        "```bash",
        "python superinfer/bench/aa_datasets/validate.py --dir <this directory> \\",
        "    --tokenizer <tokenizer.json> --materialize /tmp/aa-datasets",
        "vllm bench serve --dataset-name custom \\",
        "    --dataset-path /tmp/aa-datasets/aa-1k.jsonl ...",
        "```",
        "",
        "`--dataset-path` must end in `.jsonl`; vLLM does not read the `.jsonl.gz`",
        "files directly. The vision workload is NOT-AA on the pinned language-only",
        "serve and is not in this dataset.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    """Build the dataset from the pinned sources and write the outputs."""
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, default=here / "spec.json")
    parser.add_argument("--sources", type=Path, default=here / "sources.json")
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--plain", action="store_true")
    args = parser.parse_args()

    spec = json.loads(args.spec.read_text())
    pinned = json.loads(args.sources.read_text())
    sources = pinned["sources"]
    spec = {**spec, "created": pinned["created"], "license": pinned["license"]}
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    source_texts = {}
    for source in sources:
        source_texts[source["id"]] = load_source(source, args.source_dir, args.download)
    manifest, files = build(spec, sources, source_texts, tokenizer, args.tokenizer)
    for source in manifest["sources"]:
        print(f"SOURCE: {source['id']} tokens={source['tokens']}")
    args.out.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        data = text.encode("utf-8")
        (args.out / f"{name}.gz").write_bytes(gzip.compress(data, mtime=0))
        if args.plain:
            (args.out / name).write_bytes(data)
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    )
    (args.out / "DATASET-CARD.md").write_text(render_card(manifest))
    for workload in manifest["workloads"]:
        print(
            f"BUILD: workload={workload['id']} records={workload['records']} "
            f"input={workload['input_tokens_min']}/"
            f"{workload['input_tokens_median']:.0f}/"
            f"{workload['input_tokens_max']} "
            f"target={workload['input_len']} output={workload['output_tokens']}"
        )
    print(f"BUILD-DONE: out={args.out}")


if __name__ == "__main__":
    main()
