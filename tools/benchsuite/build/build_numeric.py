# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build numeric-answer math and science task sets for tools/benchsuite.

The builder downloads pinned revisions from Hugging Face, normalizes every
reference into a string the suite's ``score_numeric`` can actually score,
samples deterministically, and writes JSONL plus a sha256 manifest.

    HF_ENDPOINT=https://huggingface.co .venv/bin/python \
        tools/benchsuite/build/build_numeric.py

Only the standard library, regex, and pyarrow are needed on the CPU. The data is
licensed for redistribution (Apache-2.0 / MIT); see DATASETS.md.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import urllib.request
from decimal import Decimal, InvalidOperation
from pathlib import Path

import regex as re

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "tools/benchsuite/data"
SCORER_PATH = ROOT / "tools/benchsuite/run_suite.py"

HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
NUMERIC_RE = re.compile(r"-?\d+(?:\.\d+)?")
SCIENCE_REL_TOL = 0.05

AMC = {
    "name": "aimo-validation-amc",
    "repo": "project-numina/aimo-validation-amc",
    "revision": "69d78a4a2c840e82d69af6bc742bda09005f6316",
    "license": "Apache-2.0",
    "published": "2022-2023",
    "files": {
        "data/train-00000-of-00001.parquet": (
            "4de056fd006062cee46e3900727dd5d00094b8592ed0bfd6b5dfae2267f72dd7"
        ),
    },
}
AIME = {
    "name": "aimo-validation-aime",
    "repo": "project-numina/aimo-validation-aime",
    "revision": "13f9e12f613e720c2a2b2f345dd04b998a29494d",
    "license": "Apache-2.0",
    "published": "2022-2024",
    "files": {
        "data/train-00000-of-00001.parquet": (
            "025484a99fea498e7d0c3b0ee42afcbec0176405c19c5dbf557b9f6ca6445675"
        ),
    },
}
SCIBENCH = {
    "name": "scibench",
    "repo": "xw27/scibench",
    "revision": "93931252bc1b71d495e67390235940643d926958",
    "license": "MIT",
    "published": "2023",
    "files": {
        "atkins.json": (
            "458308ae6d925dddbab5fbf5fe25ba6b891a8394d879b0a45b8ee78e44e29ae2"
        ),
        "calculus.json": (
            "d49cd6accc96a72626ffe55268fccf45b1494b16cc0d51b3a58d7783cc196771"
        ),
        "chemmc.json": (
            "0f09239b4a9e7befc78f8ff9b512d0eab381c360e7021ae7a87228ffdcedf964"
        ),
        "class.json": (
            "1fc4a41a03237c71073f6bec0b2f4ef1b687b3458a1183a7b98542f7ce9d33a3"
        ),
        "diff.json": "f6d4962acb52d54f37965ad588d42f77b4e5509b8d4bbd6989a0448c83c7e242",
        "fund.json": "7a7a8b8e408552aea5663b14b02ad6e6c19534156b58dea6319869c0c361e022",
        "matter.json": (
            "1820a5d853231e4a9075142df0cef62d27272af6c1b032fde56664baf9b71c3c"
        ),
        "quan.json": "82ff2e6863f63b72a5ff860d3b75b505919430e79511fb149cd9df83f2d95c2c",
        "stat.json": "233a0a01e2ec1e81cc416ac964217f9c329e18f922d5d278cfc1c2d28e3c54eb",
        "thermo.json": (
            "4f2f4eeb5c673c0c5ae52141f1deff5a4c4247309aa76331189ce2e462315cb5"
        ),
    },
}
SOURCES = [AMC, AIME, SCIBENCH]

REQUIRED_FIELDS = (
    "id",
    "category",
    "source",
    "license",
    "source_revision",
    "prompt",
    "reference",
    "check",
)


# ---------------------------------------------------------------- references
def normalize_number_text(raw) -> str:
    """Strip currency, thousands separators, and Unicode minus signs."""
    text = str(raw).strip()
    for dash in ("−", "–", "—"):
        text = text.replace(dash, "-")
    return text.replace(",", "").replace("$", "").replace(" ", "")


def canonical_reference(raw) -> str | None:
    """Return a score_numeric-compatible decimal string, or None if unusable."""
    text = normalize_number_text(raw)
    if not text:
        return None
    try:
        value = Decimal(text)
    except (InvalidOperation, ValueError):
        return None
    if not value.is_finite():
        return None
    if value == value.to_integral_value():
        return str(int(value))
    return format(value.normalize(), "f")


def reference_scorable(reference, score_numeric) -> bool:
    """True only if the shipped runner can score this reference against itself."""
    if not isinstance(reference, str) or not NUMERIC_RE.fullmatch(reference):
        return False
    try:
        float(reference)
    except (TypeError, ValueError):
        return False
    return bool(score_numeric(reference, reference))


def is_zero_reference(reference) -> bool:
    if not isinstance(reference, str) or not NUMERIC_RE.fullmatch(reference):
        return False
    try:
        return Decimal(reference) == 0
    except (InvalidOperation, ValueError):
        return False


def load_score_numeric():
    spec = importlib.util.spec_from_file_location("benchsuite_run_suite", SCORER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.score_numeric


# ---------------------------------------------------------------- sources
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "benchsuite-build/1"})
    with (
        urllib.request.urlopen(request, timeout=180) as response,
        partial.open("wb") as handle,
    ):
        for chunk in iter(lambda: response.read(1 << 20), b""):
            handle.write(chunk)
    partial.replace(destination)


def fetch(source: dict, filename: str, cache_dir: Path) -> Path:
    """Download one pinned file, verifying sha256 on every cache hit and miss."""
    expected = source["files"][filename]
    destination = cache_dir / source["repo"] / source["revision"] / filename
    if not destination.exists():
        url = (
            f"{HF_ENDPOINT}/datasets/{source['repo']}"
            f"/resolve/{source['revision']}/{filename}"
        )
        _download(url, destination)
    actual = sha256_file(destination)
    if actual != expected:
        raise RuntimeError(
            f"sha256 mismatch for {source['repo']}:{filename}: "
            f"expected {expected}, got {actual}"
        )
    return destination


def read_parquet_rows(path: Path) -> list[dict]:
    import pyarrow.parquet as parquet

    return parquet.read_table(path).to_pylist()


# ---------------------------------------------------------------- selection
def stable_rank(items: list[dict], *prefix: str) -> list[dict]:
    """Order candidates by sha256(revision + problem), independent of row order."""

    def key(item: dict) -> str:
        payload = "\x1f".join([*prefix, item["problem"]])
        return hashlib.sha256(payload.encode()).hexdigest()

    return sorted(items, key=key)


def dedupe(items: list[dict]) -> list[dict]:
    seen: set[str] = set()
    unique = []
    for item in stable_rank(items, "dedupe"):
        fingerprint = hashlib.sha256(item["problem"].strip().encode()).hexdigest()
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        unique.append(item)
    return unique


def proportional_quotas(counts: dict[str, int], total: int) -> dict[str, int]:
    """Largest-remainder allocation, deterministic on ties by key."""
    population = sum(counts.values())
    if total > population:
        raise ValueError(f"cannot select {total} tasks from {population} candidates")
    quotas = {key: total * count // population for key, count in counts.items()}
    remainder = total - sum(quotas.values())
    order = sorted(
        counts,
        key=lambda key: (-(total * counts[key] % population), key),
    )
    for key in order[:remainder]:
        quotas[key] += 1
    for key, quota in quotas.items():
        if quota > counts[key]:
            raise ValueError(
                f"quota {quota} exceeds {counts[key]} candidates for {key}"
            )
    return quotas


# ---------------------------------------------------------------- tasks
def _problem_text(raw) -> str:
    return " ".join(str(raw).split())


def _make_task(
    *,
    task_id: str,
    category: str,
    source: dict,
    prompt: str,
    reference: str,
    rel_tol: float | None = None,
) -> dict:
    task = {
        "id": task_id,
        "category": category,
        "source": source["repo"],
        "license": source["license"],
        "source_revision": source["revision"],
        "prompt": prompt,
        "reference": reference,
        "check": "numeric",
    }
    if rel_tol is not None:
        task["rel_tol"] = rel_tol
    return task


def math_prompt(problem: str) -> str:
    return (
        f"{problem}\n\n"
        "Solve the problem. The answer is an integer. Show your work, then end "
        "with a final line in exactly this form:\n"
        "ANSWER: <integer>"
    )


def science_prompt(problem: str) -> str:
    return (
        f"{problem}\n\n"
        "Solve the problem. Show your work, then end with a final line in "
        "exactly this form:\n"
        "ANSWER: <number>\n"
        "Give the final numerical value in the unit asked by the problem, as "
        "a plain decimal number with no units and no scientific notation."
    )


def _candidates_from_parquet(path: Path, source: dict, answer_key: str) -> list[dict]:
    candidates = []
    for row in read_parquet_rows(path):
        problem = _problem_text(row.get("problem", ""))
        if not problem:
            continue
        reference = canonical_reference(row.get(answer_key))
        if reference is None:
            continue
        candidates.append(
            {"problem": problem, "reference": reference, "source": source}
        )
    return candidates


def _candidates_from_scibench(paths: dict[str, Path], source: dict) -> list[dict]:
    candidates = []
    for subject, path in sorted(paths.items()):
        for row in json.loads(path.read_text()):
            problem = _problem_text(row.get("problem_text", ""))
            if not problem:
                continue
            reference = canonical_reference(row.get("answer_number"))
            if reference is None or Decimal(reference) == 0:
                continue
            candidates.append(
                {
                    "problem": problem,
                    "reference": reference,
                    "source": source,
                    "subject": subject,
                }
            )
    return candidates


def build_math(cache_dir: Path, count: int) -> list[dict]:
    groups = {}
    for name, source in (("amc", AMC), ("aime", AIME)):
        path = fetch(source, next(iter(source["files"])), cache_dir)
        items = _candidates_from_parquet(path, source, "answer")
        groups[name] = dedupe(items)

    quotas = proportional_quotas(
        {name: len(items) for name, items in groups.items()}, count
    )
    tasks = []
    for name in sorted(groups):
        source = {"amc": AMC, "aime": AIME}[name]
        ranked = stable_rank(groups[name], source["revision"], name)
        for index, item in enumerate(ranked[: quotas[name]]):
            tasks.append(
                _make_task(
                    task_id=f"math-{name}-{index:03d}",
                    category="math",
                    source=item["source"],
                    prompt=math_prompt(item["problem"]),
                    reference=item["reference"],
                )
            )
    return tasks


def build_science(cache_dir: Path, count: int) -> list[dict]:
    paths = {
        Path(filename).stem: fetch(SCIBENCH, filename, cache_dir)
        for filename in SCIBENCH["files"]
    }
    groups: dict[str, list[dict]] = {}
    for item in dedupe(_candidates_from_scibench(paths, SCIBENCH)):
        groups.setdefault(item["subject"], []).append(item)

    quotas = proportional_quotas(
        {subject: len(items) for subject, items in groups.items()}, count
    )
    tasks = []
    for subject in sorted(groups):
        ranked = stable_rank(groups[subject], SCIBENCH["revision"], subject)
        for index, item in enumerate(ranked[: quotas[subject]]):
            tasks.append(
                _make_task(
                    task_id=f"science-{subject}-{index:03d}",
                    category="science",
                    source=SCIBENCH,
                    prompt=science_prompt(item["problem"]),
                    reference=item["reference"],
                    rel_tol=SCIENCE_REL_TOL,
                )
            )
    return tasks


# ---------------------------------------------------------------- validation
def validate_tasks(tasks: list[dict], score_numeric) -> list[str]:
    errors: list[str] = []
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    for position, task in enumerate(tasks):
        label = task.get("id", f"#{position}")
        for field in REQUIRED_FIELDS:
            if field not in task:
                errors.append(f"{label}: missing {field}")
        if task.get("id") in seen_ids:
            errors.append(f"{label}: duplicate id")
        seen_ids.add(task.get("id"))
        prompt = task.get("prompt")
        if isinstance(prompt, str):
            fingerprint = hashlib.sha256(prompt.encode()).hexdigest()
            if fingerprint in seen_prompts:
                errors.append(f"{label}: duplicate prompt")
            seen_prompts.add(fingerprint)
        if task.get("check") != "numeric":
            errors.append(
                f"{label}: check is {task.get('check')!r}, expected 'numeric'"
            )
        if not reference_scorable(task.get("reference"), score_numeric):
            errors.append(
                f"{label}: reference {task.get('reference')!r} is not scorable"
            )
        if "max_tokens" in task and (
            not isinstance(task["max_tokens"], int) or task["max_tokens"] <= 0
        ):
            errors.append(f"{label}: max_tokens must be a positive integer")
        if "rel_tol" in task:
            rel_tol = task["rel_tol"]
            if not isinstance(rel_tol, (int, float)) or rel_tol <= 0:
                errors.append(f"{label}: rel_tol must be a positive number")
            elif is_zero_reference(task["reference"]):
                errors.append(
                    f"{label}: relative tolerance is undefined for a zero reference"
                )
    return errors


# ---------------------------------------------------------------- output
def write_jsonl(tasks: list[dict], path: Path) -> str:
    payload = "".join(
        json.dumps(task, ensure_ascii=False, sort_keys=True) + "\n" for task in tasks
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    partial.write_text(payload)
    partial.replace(path)
    return hashlib.sha256(payload.encode()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def source_manifest() -> list[dict]:
    records = []
    for source in SOURCES:
        files = []
        for filename, expected in source["files"].items():
            files.append({"path": filename, "sha256": expected})
        records.append(
            {
                "name": source["name"],
                "repo": source["repo"],
                "revision": source["revision"],
                "license": source["license"],
                "published": source["published"],
                "files": files,
            }
        )
    return records


def write_manifest(outputs: dict[str, dict], path: Path) -> None:
    manifest = {
        "schema_version": 1,
        "generator": "tools/benchsuite/build/build_numeric.py",
        "reference_policy": {
            "check": "numeric",
            "science_rel_tol": SCIENCE_REL_TOL,
        },
        "sources": source_manifest(),
        "outputs": outputs,
    }
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def check_shipped(out_dir: Path, score_numeric) -> int:
    manifest_path = out_dir / "manifest.json"
    if not manifest_path.exists():
        print(f"BENCHSUITE: missing {manifest_path}")
        return 1
    manifest = json.loads(manifest_path.read_text())
    failures = []
    for filename, record in sorted(manifest["outputs"].items()):
        path = out_dir / filename
        if not path.exists():
            failures.append(f"{filename}: missing")
            continue
        digest = sha256_file(path)
        if digest != record["sha256"]:
            failures.append(
                f"{filename}: sha256 {digest} != manifest {record['sha256']}"
            )
        tasks = read_jsonl(path)
        if len(tasks) != record["tasks"]:
            failures.append(
                f"{filename}: {len(tasks)} tasks != manifest {record['tasks']}"
            )
        failures.extend(validate_tasks(tasks, score_numeric))
    if failures:
        print("BENCHSUITE: FAILED")
        for failure in failures[:50]:
            print(f"  {failure}")
        return 1
    print(f"BENCHSUITE: OK {', '.join(sorted(manifest['outputs']))}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="download cache (default: <out-dir>/_cache)",
    )
    parser.add_argument("--math-tasks", type=int, default=100)
    parser.add_argument("--science-tasks", type=int, default=100)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="validate the shipped JSONL and manifest without network",
    )
    args = parser.parse_args()

    score_numeric = load_score_numeric()
    cache_dir = args.cache_dir or (args.out_dir / "_cache")

    if args.check_only:
        return check_shipped(args.out_dir, score_numeric)

    math_tasks = build_math(cache_dir, args.math_tasks)
    science_tasks = build_science(cache_dir, args.science_tasks)

    failures = validate_tasks(math_tasks, score_numeric) + validate_tasks(
        science_tasks, score_numeric
    )
    if failures:
        print("BENCHSUITE: refusing to write unscorable tasks")
        for failure in failures[:50]:
            print(f"  {failure}")
        return 1

    math_sha = write_jsonl(math_tasks, args.out_dir / "math.jsonl")
    science_sha = write_jsonl(science_tasks, args.out_dir / "science.jsonl")
    write_manifest(
        {
            "math.jsonl": {"tasks": len(math_tasks), "sha256": math_sha},
            "science.jsonl": {"tasks": len(science_tasks), "sha256": science_sha},
        },
        args.out_dir / "manifest.json",
    )

    print(f"BENCHSUITE: math={len(math_tasks)} sha256={math_sha[:16]}")
    print(f"BENCHSUITE: science={len(science_tasks)} sha256={science_sha[:16]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
