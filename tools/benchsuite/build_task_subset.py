# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Build the CPU-only, seeded AA-session subset from shipped suite data."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUITE = ROOT / "tools/benchsuite/suite.json"
OUTPUT = ROOT / "tools/benchsuite/data/task-subset-aa-session.json"
SMALL_OUTPUT = ROOT / "tools/benchsuite/data/task-subset-aa-sxm-small.json"
# The first SXM run's quality check (82 tasks): every scored workload with
# context, stratified the same way; closed-book is left out (the no-context
# control, whose reasoning loops are most of the suite's output tokens).
# repo-qa 10k/100k have 12 strata (kind x depth), so 12 keeps one of each.
SMALL_COUNTS = {
    "code-edit": 12,
    "math": 14,
    "science": 14,
    "tool-use": 10,
    "repo-qa-1k": 8,
    "repo-qa-10k": 12,
    "repo-qa-100k": 12,
    "repo-qa-closed": 0,
}
SEED = 20261109
RATIO = min(0.70, 250 / 359)
MIN_TASKS = 20
CONTEXT_WORKLOADS = ("repo-qa-1k", "repo-qa-10k", "repo-qa-100k")
WORKLOADS = (
    "code-edit",
    "math",
    "science",
    "tool-use",
    *CONTEXT_WORKLOADS,
    "repo-qa-closed",
)
STRATA_RATIONALE = {
    "code-edit": "One MBPP+ source: prompt UTF-8 byte-length rank tertiles; "
    "a length proxy, not measured difficulty.",
    "math": "Upstream source family preserves the AMC/AIME mix.",
    "science": "Textbook subject from the shipped science-{subject}-{index} ID; "
    "all rows otherwise share the same SciBench source.",
    "tool-use": "Environment kind preserves calendar/inventory/filetree/tickets.",
    "repo-qa": "Question kind crossed with needle depth preserves question "
    "families and start/middle/end retrieval positions, including rare strata.",
    "repo-qa-closed": "Exact question-text twins of all selected context rows; "
    "never sampled independently or paired by ID spelling.",
}


def load_datasets() -> tuple[dict[str, list[dict]], dict[str, str]]:
    """Read shipped rows and hash the actual file bytes, including gzip headers."""
    suite = json.loads(SUITE.read_text())
    definitions = {workload["name"]: workload for workload in suite["workloads"]}
    if len(definitions) != len(suite["workloads"]) or set(definitions) != set(
        WORKLOADS
    ):
        raise ValueError("Expected exactly the eight shipped suite workloads")
    datasets = {}
    hashes = {}
    for name in WORKLOADS:
        path = ROOT / definitions[name]["dataset"]
        raw = path.read_bytes()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        payload = gzip.decompress(raw) if path.suffix == ".gz" else raw
        rows = [json.loads(line) for line in payload.splitlines() if line.strip()]
        ids = [row["id"] for row in rows]
        if any(not isinstance(task_id, str) or not task_id for task_id in ids):
            raise ValueError(f"{name}: expected nonempty stable string IDs")
        if len(ids) != len(set(ids)) or len(ids) < MIN_TASKS:
            raise ValueError(f"{name}: duplicate IDs or fewer than {MIN_TASKS} rows")
        datasets[name] = rows
    return datasets, hashes


def group_rows(name: str, rows: list[dict]) -> dict[str, list[dict]]:
    """Group by shipped families, using a length proxy only for homogeneous code."""
    groups = defaultdict(list)
    if name == "code-edit":
        ordered = sorted(rows, key=lambda row: (len(row["prompt"].encode()), row["id"]))
        for index, row in enumerate(ordered):
            groups[f"prompt-length-tertile-{index * 3 // len(rows) + 1}"].append(row)
        return dict(groups)
    for row in rows:
        if name == "math":
            label = row["source"]
        elif name == "science":
            label = row["id"].removeprefix("science-").rsplit("-", 1)[0]
        elif name == "tool-use":
            label = row["environment"]["kind"]
        elif name in CONTEXT_WORKLOADS:
            label = f"{row['kind']}/{row['depth']}"
        else:
            raise ValueError(f"No independent strata for {name}")
        groups[label].append(row)
    return dict(groups)


def stratified_ids(
    name: str, rows: list[dict], seed: int, count: int | None = None
) -> tuple[list[str], dict]:
    """Allocate proportional seats with a one-per-stratum floor, then sample IDs."""
    groups = group_rows(name, rows)
    if count is None:
        count = max(MIN_TASKS, int(len(rows) * RATIO))
    if len(groups) > count:
        raise ValueError(f"{name}: too many strata for {count} tasks")
    quotas = {label: 1 for label in groups}
    for _ in range(count - len(groups)):
        eligible = [label for label in groups if quotas[label] < len(groups[label])]
        label = min(
            eligible,
            key=lambda key: (quotas[key] - count * len(groups[key]) / len(rows), key),
        )
        quotas[label] += 1
    selected = []
    for label in sorted(groups):
        ids = sorted(row["id"] for row in groups[label])
        rng = random.Random(f"{seed}:{name}:{label}")
        selected.extend(rng.sample(ids, quotas[label]))
    strata = {
        label: {"available": len(groups[label]), "selected": quotas[label]}
        for label in sorted(groups)
    }
    return sorted(selected), strata


def paired_closed_ids(context_rows: list[dict], closed_rows: list[dict]) -> list[str]:
    """Match unique question text and check references without assuming ID formats."""
    by_question = {}
    for row in closed_rows:
        question = row["question"]
        if question in by_question:
            raise ValueError("Ambiguous closed-book question text")
        by_question[question] = row
    selected = []
    questions = set()
    for row in context_rows:
        question = row["question"]
        if question in questions:
            raise ValueError("Duplicate selected context question text")
        questions.add(question)
        twin = by_question.get(question)
        if twin is None or twin["reference"] != row["reference"]:
            raise ValueError("Missing closed-book twin or mismatched reference")
        selected.append(twin["id"])
    return sorted(selected)


def build_subset(seed: int = SEED) -> dict:
    """Build every workload key, with closed-book selection derived from context."""
    datasets, hashes = load_datasets()
    selected = {}
    strata = {}
    context_rows = []
    for name in WORKLOADS:
        if name == "repo-qa-closed":
            continue
        selected[name], strata[name] = stratified_ids(name, datasets[name], seed)
        if name in CONTEXT_WORKLOADS:
            ids = set(selected[name])
            context_rows.extend(row for row in datasets[name] if row["id"] in ids)
    selected["repo-qa-closed"] = paired_closed_ids(
        context_rows, datasets["repo-qa-closed"]
    )
    return {
        "schema_version": 1,
        "workloads": selected,
        "dataset_hashes": hashes,
        "selection": {
            "seed": seed,
            "ratio": RATIO,
            "minimum_per_workload": MIN_TASKS,
            "count_rule": "max(20, floor(n * min(0.70, 250/359))); closed-book "
            "is instead the exact union of selected context twins",
            "rationale": "Keep all eight workloads within the coordinator's "
            "250-minute proportional planning budget from its full-pass "
            "359-minute estimate at 159.6 tokens/s. Not a measured guarantee; "
            "selected task costs and multi-turn behavior can differ.",
            "planning": {
                "full_pass_minutes": 359,
                "target_minutes": 250,
                "tokens_per_second": 159.6,
                "measured_guarantee": False,
            },
            "strata_rationale": STRATA_RATIONALE,
            "allocation": "One seat per nonempty stratum, then repeatedly fill "
            "the largest proportional deficit; lexical ties. Sample sorted IDs "
            "with random.Random(seed:workload:stratum), then sort selected IDs.",
            "strata": strata,
        },
    }


def build_small_subset(seed: int = SEED) -> dict:
    """The first SXM run's quality check: SMALL_COUNTS per workload, stratified."""
    datasets, hashes = load_datasets()
    selected = {}
    strata = {}
    for name in WORKLOADS:
        count = SMALL_COUNTS[name]
        if count == 0:
            selected[name], strata[name] = [], {}
            continue
        selected[name], strata[name] = stratified_ids(name, datasets[name], seed, count)
    return {
        "schema_version": 1,
        "workloads": selected,
        "dataset_hashes": hashes,
        "selection": {
            "seed": seed,
            "count_rule": "fixed per-workload counts (SMALL_COUNTS), "
            f"{sum(SMALL_COUNTS.values())} tasks; closed-book left out",
            "rationale": "The first SXM run's small quality check at the aa "
            "profile; speed is measured by the sweep and the replay, not here.",
            "allocation": "As the session subset: one seat per nonempty "
            "stratum, then the largest proportional deficit.",
            "strata": strata,
        },
    }


def render_subset(seed: int = SEED, small: bool = False) -> bytes:
    """Serialize the reproducible artifact without timestamps or local paths."""
    subset = build_small_subset(seed) if small else build_subset(seed)
    return (json.dumps(subset, indent=2, ensure_ascii=False) + "\n").encode()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--small", action="store_true", help="the ~80-task SXM quality check"
    )
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)
    if args.output is None:
        args.output = SMALL_OUTPUT if args.small else OUTPUT
    expected = render_subset(args.seed, small=args.small)
    if args.check_only:
        if not args.output.is_file() or args.output.read_bytes() != expected:
            print(f"Subset missing or stale: {args.output}")
            return 1
        print(f"Subset matches shipped datasets: {args.output}")
    else:
        args.output.write_bytes(expected)
        print(f"Wrote subset: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
