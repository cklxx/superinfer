"""Generate and check the pre-registration table against executable lab configs.

    .venv/bin/python lab/check_experiments.py --write
    .venv/bin/python lab/check_experiments.py --dry-run

Costs always come from the lab/estimate.py CLI. The check reads the documented rows back,
opens every config, invokes the estimator separately for each row, and rejects missing rows,
duplicate configs, stale text, costs or totals. --dry-run also executes every documented config.
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path[0] = str(Path(__file__).resolve().parents[1])

import argparse
import json
import re
import subprocess
from collections.abc import Sequence
from decimal import Decimal, InvalidOperation
from typing import Any, TextIO

from lab.config import REPO, ConfigError, load

CONFIGS = {
    "m1_gemm": "M1", "m2_attention": "M2", "m3_indexer": "M3", "m7_low_m": "M7", "s3_serve": "S3",
    "m_precision": "M-PRECISION", "m-spec": "M-SPEC", "m_fusion": "M-FUSION",
}
START = "<!-- cx-expts:generated:start -->"
END = "<!-- cx-expts:generated:end -->"
HEADER = "| Experiment | Hypothesis | Model family | Config | Decision rule | Artifact | GPU-minutes |"
SEPARATOR = "|---|---|---|---|---|---|---:|"
DOCUMENT = REPO / "docs/experiments.md"
REPORT = REPO / "docs/reports/cx-expts.md"


def _cell(value: str) -> str:
    return " ".join(value.split()).replace("|", "\\|")


def priced_row(path: Path) -> tuple[list[str], Decimal]:
    experiment = load(path)  # independently open and validate the config, not just its name
    if experiment.name != path.stem or experiment.experiment_id != CONFIGS.get(path.stem):
        raise ValueError(f"{path.name}: config name/experiment ID does not match its required registration")
    result = subprocess.run(
        [sys.executable, str(REPO / "lab/estimate.py"), "--json", str(path)],
        cwd=REPO, capture_output=True, text=True, timeout=60,
    )
    if result.returncode:
        raise ValueError(f"{path.name}: estimator exit {result.returncode}: {result.stdout.strip()} {result.stderr.strip()}")
    cost: dict[str, Any] = json.loads(result.stdout)
    minutes = Decimal(str(cost["gpu_minutes"]))
    if not minutes.is_finite() or minutes <= 0 or cost["fits"] is not True:
        raise ValueError(f"{path.name}: invalid or over-budget estimate")
    row = [experiment.experiment_id, _cell(experiment.hypothesis), f"`{experiment.family}`",
           f"`{path.relative_to(REPO).as_posix()}`", _cell(experiment.decision),
           f"`lab/runs/{experiment.name}-*/{{config.yaml,records.jsonl,summary.json}}`", f"{minutes:.1f}"]
    return row, minutes


def generated_table() -> str:
    rows, total = [], Decimal(0)
    for name in CONFIGS:
        row, cost = priced_row(REPO / "lab/configs" / f"{name}.yaml")
        rows.append("| " + " | ".join(row) + " |")
        total += cost
    return "\n".join([HEADER, SEPARATOR, *rows, "", total_line(total)])


def total_line(total: Decimal) -> str:
    return f"Estimated total: **{total:.1f} GPU-minutes** ({total / 60:.2f} GPU-hours)."


def block(text: str) -> str:
    if text.count(START) != 1 or text.count(END) != 1 or text.index(END) < text.index(START):
        raise ValueError("expected exactly one ordered pair of cx-expts generated markers")
    return text.split(START, 1)[1].split(END, 1)[0].strip()


def write_table(path: Path, table: str) -> None:
    text = path.read_text()
    block(text)  # validate before replacing
    before, rest = text.split(START, 1)
    _, after = rest.split(END, 1)
    path.write_text(f"{before}{START}\n{table}\n{END}{after}")


def check(document: Path, report: Path, *, dry_run: bool = False, allow_dirty: bool = False) -> list[str]:
    text = document.read_text()
    table = block(text)
    outside = text.split(START, 1)[0] + text.split(END, 1)[1]
    if any(line.lstrip().startswith("|") for line in outside.splitlines()):
        raise ValueError("experiment table rows outside the generated block cannot be checked")
    lines = table.splitlines()
    if lines[:2] != [HEADER, SEPARATOR]:
        raise ValueError("experiment table header is missing or changed")
    documented = [re.split(r"(?<!\\)\|", line)[1:-1] for line in lines[2:] if line.startswith("|")]
    if len(documented) != len(CONFIGS):
        raise ValueError(f"expected {len(CONFIGS)} experiment rows, found {len(documented)}")
    expected_paths = {f"lab/configs/{name}.yaml" for name in CONFIGS}
    seen, expected_lines, output, total = set(), [], [], Decimal(0)
    for fields in documented:
        fields = [f.strip() for f in fields]
        if len(fields) != 7:
            raise ValueError(f"expected seven table cells, found {len(fields)}")
        config = fields[3].strip("`")
        if config not in expected_paths or config in seen:
            raise ValueError(f"unexpected or duplicate config: {config}")
        seen.add(config)
        path = REPO / config
        expected, cost = priced_row(path)
        if Decimal(fields[-1]) != cost:
            raise ValueError(f"{config}: documented {fields[-1]} GPU-minutes != estimator {cost:.1f}")
        if fields != expected:
            raise ValueError(f"{config}: documented metadata differs from the config; regenerate with --write")
        expected_lines.append("| " + " | ".join(expected) + " |")
        total += cost
        if dry_run:
            args = [sys.executable, str(REPO / "lab/run.py"), "--dry-run", str(path)]
            if allow_dirty:
                args.append("--allow-dirty")
            result = subprocess.run(args, cwd=REPO, capture_output=True, text=True, timeout=120)
            if result.returncode:
                raise ValueError(f"{config}: dry-run exit {result.returncode}: {result.stdout.strip()} {result.stderr.strip()}")
        output.append(f"CHECK {fields[0]} {config}: {cost:.1f} GPU-minutes" + ("; dry-run exit 0" if dry_run else ""))
    expected_table = "\n".join([HEADER, SEPARATOR, *expected_lines, "", total_line(total)])
    if table != expected_table:
        raise ValueError("documented total or table formatting differs from the estimator")
    if block(report.read_text()) != table:
        raise ValueError("report table/total differs from docs/experiments.md")
    output.extend([f"TOTAL {total:.1f} GPU-minutes", f"SELF-CHECK {len(seen)}/{len(CONFIGS)} rows agree"])
    return output


def main(argv: Sequence[str] | None = None, stdout: TextIO = sys.stdout) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="regenerate both tables and totals from the configs")
    parser.add_argument("--dry-run", action="store_true", help="also execute lab/run.py --dry-run for every row")
    parser.add_argument("--allow-dirty", action="store_true", help="explicitly label dry runs of an uncommitted tree")
    parser.add_argument("--document", type=Path, default=DOCUMENT)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args(argv)
    try:
        if args.write:
            table = generated_table()
            write_table(args.document, table)
            write_table(args.report, table)
        output = check(args.document, args.report, dry_run=args.dry_run, allow_dirty=args.allow_dirty)
    except (ConfigError, ValueError, OSError, InvalidOperation, subprocess.SubprocessError) as exc:
        print(f"SELF-CHECK FAILED: {exc}", file=stdout)
        return 1
    print("\n".join(output), file=stdout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
