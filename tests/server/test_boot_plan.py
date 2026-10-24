"""docs/boot-plan.md stays executable and within budget: arithmetic, caps and every referenced tool."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).parents[2]
PLAN = (ROOT / "docs/boot-plan.md").read_text()


def budget_rows():
    rows = {}
    for line in PLAN.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 5 and re.fullmatch(r"(S|M)\d", cells[0]) and all(c.isdigit() for c in cells[2:]):
            rows[cells[0]] = tuple(int(c) for c in cells[2:])
    return rows


def test_budget_arithmetic_and_three_gpu_hour_cap():
    rows = budget_rows()
    assert set(rows) == {"S0", "M1", "M2", "M3", "M7", "S3"}
    for step, (gpus, cap, gpu_min) in rows.items():
        assert gpus * cap == gpu_min, step
    total = sum(r[2] for r in rows.values())
    assert f"| **Total** | | | | **{total}** |" in PLAN
    assert total <= 180


def test_kernel_caps_match_the_harness_and_the_timeouts():
    from superinfer.bench.kernels import THRESHOLDS

    rows = budget_rows()
    for step, threshold in THRESHOLDS.items():
        cap = rows[step.upper()][1]
        assert cap == threshold.gpu_minutes, step
        assert f"timeout {cap}m python -m superinfer.bench kernels {step} " in PLAN


def test_every_referenced_tool_exists():
    for script in set(re.findall(r"scripts/[\w.-]+\.(?:sh|py)", PLAN)):
        assert (ROOT / script).is_file(), script
    for module in set(re.findall(r"python -m (superinfer[\w.]*)", PLAN)):
        path = ROOT / module.replace(".", "/")
        assert path.with_suffix(".py").is_file() or (path / "__main__.py").is_file(), module
