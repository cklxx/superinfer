"""GPU-minutes of a config, computed from its grid and cost assumptions: `lab/estimate.py <config>...`.

    wall minutes = setup_minutes
                 + groups * seconds_per_point / 60
                 + groups * timings * (warmups + repetitions) * seconds_per_iteration / 60
    GPU-minutes  = gpus * wall minutes

`groups` is grid points x seeds. `timings` is the number of timed loops the step runs per point
(`lab.config.STEP_TIMINGS`; a serve point is one request per warmup or repetition). The runner's default
wall-clock cap is the budget divided by the GPU count, so a config whose estimate exceeds its budget would
be cut off: this prints `over` and exits 1.
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):  # run as a script: import from the repo root, not from lab/
    sys.path[0] = str(Path(__file__).resolve().parents[1])

import argparse
import json
import math
from collections.abc import Sequence
from typing import Any, TextIO

from lab.config import STEP_TIMINGS, ConfigError, Experiment, load


def estimate(experiment: Experiment) -> dict[str, Any]:
    c = experiment.cost
    points = len(experiment.points())
    groups = points * len(experiment.seeds)
    timings = STEP_TIMINGS.get(experiment.step, 1) if experiment.step else 1
    calls = groups * timings * (experiment.warmups + experiment.repetitions)
    wall = c.setup_minutes + groups * c.seconds_per_point / 60 + calls * c.seconds_per_iteration / 60
    gpu_minutes = math.ceil(experiment.gpus * wall * 10) / 10  # rounded up to 0.1
    return {"experiment": experiment.name, "points": points, "seeds": len(experiment.seeds),
            "measurements": sum(1 for _ in experiment.measurements()), "timed_calls": calls, "gpus": experiment.gpus,
            "wall_minutes": wall, "gpu_minutes": gpu_minutes, "budget_gpu_minutes": c.budget_gpu_minutes,
            "budget_source": c.budget_source, "fits": gpu_minutes <= c.budget_gpu_minutes}


def table(rows: Sequence[dict[str, Any]]) -> str:
    lines = [f"{'experiment':<16} {'gpus':>4} {'points':>6} {'seeds':>5} {'calls':>8} {'wall_min':>9} {'gpu_min':>8} {'budget':>7}  fit",
             *(f"{r['experiment']:<16} {r['gpus']:>4} {r['points']:>6} {r['seeds']:>5} {r['timed_calls']:>8} "
               f"{r['wall_minutes']:>9.2f} {r['gpu_minutes']:>8.1f} {r['budget_gpu_minutes']:>7g}  {'ok' if r['fits'] else 'over'}"
               for r in rows)]
    total = sum(r["gpu_minutes"] for r in rows)
    lines.append(f"TOTAL {total:.1f} GPU-min ({total / 60:.2f} GPU-hours) over {len(rows)} configs; "
                 f"budget {sum(r['budget_gpu_minutes'] for r in rows):g} GPU-min")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None, stdout: TextIO = sys.stdout) -> int:
    p = argparse.ArgumentParser(prog="lab/estimate.py", description="GPU-minutes of one or more lab configs")
    p.add_argument("configs", type=Path, nargs="+")
    p.add_argument("--json", action="store_true", help="one JSON object per config instead of the table")
    args = p.parse_args(argv)
    try:
        rows = [estimate(load(path)) for path in args.configs]
    except ConfigError as exc:
        print(f"REFUSED: {exc}", file=stdout)
        return 3
    print("\n".join(json.dumps(r) for r in rows) if args.json else table(rows), file=stdout)
    return 0 if all(r["fits"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
