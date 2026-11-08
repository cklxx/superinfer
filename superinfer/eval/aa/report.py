# SPDX-License-Identifier: Apache-2.0
"""Render Artificial-Analysis-style tables from the two runner JSONs.

`run_perf.py` writes `aa-perf/v1` and `load_throughput.py` writes
`aa-throughput/v1`. This module turns either or both into the markdown a report
needs, keeping the three axes separate: serving performance per input length,
throughput per concurrency, and the cost columns each already carries.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _fmt(value, places: int = 1) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{places}f}"


def render_perf(report: dict) -> str:
    """Serving-performance table: one row per input length."""
    lines = [
        "| Input | TTFT p50 | TTFT p95 | ITL p50 | ITL p95 | Output tok/s p50 "
        "| Time/task p50 | Cache hit |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cell in report["cells"]:
        lines.append(
            "| {inp} | {t50} ms | {t95} ms | {i50} ms | {i95} ms | {tps} | {tpt} ms "
            "| {cache} |".format(
                inp=cell["input_len_target"],
                t50=_fmt(cell.get("ttft_ms_p50")),
                t95=_fmt(cell.get("ttft_ms_p95")),
                i50=_fmt(cell.get("itl_ms_p50"), 2),
                i95=_fmt(cell.get("itl_ms_p95"), 2),
                tps=_fmt(cell.get("output_tps_p50")),
                tpt=_fmt(cell.get("time_per_task_ms_p50")),
                cache=_fmt(cell.get("cache_hit_rate_mean"), 3),
            )
        )
    return "\n".join(lines)


def render_throughput(report: dict) -> str:
    """Throughput table: one row per concurrency level."""
    lines = [
        "| Concurrency | Aggregate tok/s | Request/s | Goodput tok/s | Goodput req/s "
        "| TTFT p50 | ITL p50 | $/M | $/M goodput | Cache hit |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for level in report["levels"]:
        lines.append(
            "| {c} | {tps} | {req} | {gtps} | {greq} | {t50} ms | {i50} ms | {cost} "
            "| {gcost} | {cache} |".format(
                c=level["concurrency"],
                tps=_fmt(level.get("agg_tps")),
                req=_fmt(level.get("req_per_s"), 2),
                gtps=_fmt(level.get("goodput_tps")),
                greq=_fmt(level.get("goodput_req_per_s"), 2),
                t50=_fmt(level.get("ttft_ms_p50")),
                i50=_fmt(level.get("itl_ms_p50"), 2),
                cost=_fmt(level.get("cost_per_million"), 2),
                gcost=_fmt(level.get("cost_per_goodput_million"), 2),
                cache=_fmt(level.get("cache_hit_rate"), 3),
            )
        )
    return "\n".join(lines)


def render(
    perf: dict | None = None,
    throughput: dict | None = None,
    title: str = "AA-style measurement",
) -> str:
    """Full markdown: title, labels, and the tables that were supplied."""
    sections = [f"# {title}", ""]
    if perf is not None:
        config = perf.get("config", {})
        sections += [
            f"Serving performance — model `{config.get('model')}`, "
            f"label `{config.get('label')}`, {config.get('repeats')} repeats.",
            "",
            render_perf(perf),
            "",
        ]
    if throughput is not None:
        config = throughput.get("config", {})
        sections += [
            f"Throughput — model `{config.get('model')}`, "
            f"label `{config.get('label')}`, SLO TTFT <= "
            f"{config.get('slo_ttft_ms')} ms and ITL <= "
            f"{config.get('slo_itl_ms')} ms.",
            "",
            render_throughput(throughput),
            "",
        ]
    sections.append(
        "Deviation: AA reports trailing-window medians (72 h; 14 days at 100K); "
        "these are medians over repeats inside one session."
    )
    return "\n".join(sections)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--perf", type=Path, help="run_perf.py JSON (aa-perf/v1)")
    parser.add_argument("--throughput", type=Path, help="load_throughput.py JSON")
    parser.add_argument("--title", default="AA-style measurement")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not args.perf and not args.throughput:
        parser.error("give at least one of --perf / --throughput")
    perf = json.loads(args.perf.read_text()) if args.perf else None
    throughput = json.loads(args.throughput.read_text()) if args.throughput else None
    markdown = render(perf, throughput, args.title)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(markdown + "\n")
        print(f"AA-REPORT: {args.out}")
    else:
        print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
