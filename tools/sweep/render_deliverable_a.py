# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Render deliverable A (AA speed) from a sweep's per-cell records.

Deliverable A is the speed half of the AA baseline: output tokens per second
per request at each input length and concurrency, with zero errors. The full
`aa_scorecard.py` needs the sweep, the replay and the suite together and
reports NOT-COMPARABLE without them; this prints the speed cells on their own,
with the provenance and caveats that make the number readable a month later.

Reads `<sweep-dir>/cells/*.json` (written by `run_plan.py`) and writes markdown
to stdout or `--out`.

Usage::

    python tools/sweep/render_deliverable_a.py --sweep-dir /data/run/sweep
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

WORKLOAD_ORDER = {"1k": 0, "10k": 1, "100k": 2}


def load_cells(sweep_dir: Path) -> list[dict[str, Any]]:
    cells_dir = sweep_dir / "cells"
    if not cells_dir.is_dir():
        raise SystemExit(f"no cells directory under {sweep_dir}")
    cells = [json.loads(path.read_text()) for path in sorted(cells_dir.glob("*.json"))]
    if not cells:
        raise SystemExit(f"no cell records in {cells_dir}")
    return sorted(
        cells,
        key=lambda c: (
            WORKLOAD_ORDER.get(str(c.get("workload")), 99),
            c.get("concurrency") or 0,
        ),
    )


def fmt(value: Any, digits: int = 1) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, (int, float)):
        return f"{value:,.{digits}f}"
    return str(value)


def render(cells: list[dict[str, Any]], manifest: dict[str, Any] | None) -> str:
    first = cells[0]
    # The records say which config ran, not which hardware; claiming "4xH200"
    # here was wrong the first time this rendered a desktop dry run.
    lines = [
        "# Deliverable A: AA speed",
        "",
        f"- run: `{first.get('run_id')}`",
        f"- model: `{first.get('model')}` @ `{first.get('model_revision')}`",
        f"- config: `{first.get('config')}`",
        f"- sampling: `{first.get('sampling_profile')}`",
        f"- plan hash: `{first.get('plan_hash')}`; "
        f"serving hash: `{first.get('serving_hash')}`",
    ]
    if manifest:
        price = manifest.get("node_usd_per_hour") or manifest.get("price_per_hour")
        if price:
            lines.append(f"- rented node: ${float(price):.2f}/h")
    lines += [
        "",
        "| input | c | requests | output tok/s per request (p50) | mean | "
        "aggregate tok/s | wall clock s | errors |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    total_errors = 0
    for cell in cells:
        errors = (cell.get("endpoint_failures") or 0) + (
            cell.get("client_failures") or 0
        )
        total_errors += errors
        lines.append(
            "| {wl} | {c} | {n} | **{p50}** | {mean} | {agg} | {wall} | {err} |".format(
                wl=cell.get("workload"),
                c=cell.get("concurrency"),
                n=cell.get("num_prompts"),
                p50=fmt(cell.get("speed_p50"), 2),
                mean=fmt(cell.get("speed_mean"), 2),
                agg=fmt(cell.get("aggregate_throughput")),
                wall=fmt(cell.get("wall_clock_s")),
                err=errors,
            )
        )
    headline = [c for c in cells if c.get("headline")]
    samples = sorted({int(c.get("num_prompts") or 0) for c in cells})
    lines += [
        "",
        "## What this is, and is not",
        "",
        f"- {len(cells)} cells ({len(headline)} headline), "
        f"{total_errors} errors across all requests.",
        f"- Sample size per cell: {samples} prompts. AA publishes a 5-day mean "
        "of 6-hourly runs; this is one run, so treat it as a baseline for our "
        "own comparisons, not as an AA-published figure.",
        "- `output tok/s per request` is each request's own decode rate "
        "(send to last token), median over the cell -- the AA-shaped metric. "
        "`aggregate tok/s` is the cell's total output over its wall clock and "
        "is **not** AA-shaped.",
    ]
    missing = sorted({"1k", "10k", "100k"} - {str(c.get("workload")) for c in cells})
    if missing:
        lines.append(
            f"- Input lengths not measured in this run: {', '.join(missing)}. "
            "A cell that was not run is absent, never zero."
        )
    lines += [
        "- Cold start is excluded: the plan sends `num_warmups` request(s) per "
        "cell before measuring, because the first request pays JIT and "
        "cudagraph cost that AA's steady-state endpoints do not include.",
        "- Deliverable B (82-task quality) and C (agentic replay) are separate; "
        "A alone does not establish that the stack answers correctly.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    cells = load_cells(args.sweep_dir)
    manifest_path = args.manifest or args.sweep_dir / "sweep-manifest.json"
    manifest = (
        json.loads(manifest_path.read_text()) if manifest_path.is_file() else None
    )
    text = render(cells, manifest)
    if args.out:
        args.out.write_text(text)
        print(f"DELIVERABLE-A: wrote {args.out} cells={len(cells)}")
    else:
        print(text)


if __name__ == "__main__":
    main()
