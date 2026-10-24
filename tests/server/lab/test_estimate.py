from __future__ import annotations

import io
import json

import pytest

from lab import estimate as E
from lab.config import load

from ._support import SHIPPED, write_config


def test_estimate_is_computed_from_the_grid(tmp_path):
    m1 = load(next(p for p in SHIPPED if p.stem == "m1_gemm"))
    row = E.estimate(m1)
    calls = 7 * 5 * 2 * (m1.warmups + m1.repetitions)  # shapes x M x (reference + candidate) x iterations
    wall = m1.cost.setup_minutes + 35 * m1.cost.seconds_per_point / 60 + calls * m1.cost.seconds_per_iteration / 60
    assert (row["points"], row["timed_calls"]) == (35, calls)
    assert row["wall_minutes"] == pytest.approx(wall) and row["gpu_minutes"] == pytest.approx(wall, abs=0.1)
    doubled = E.estimate(load(write_config(tmp_path, "m1_gemm", seeds=[0, 1], gpus=2)))
    assert doubled["timed_calls"] == 2 * calls and doubled["gpu_minutes"] > 2 * row["gpu_minutes"]


def test_serve_estimate_counts_requests():
    s3 = load(next(p for p in SHIPPED if p.stem == "s3_serve"))
    row = E.estimate(s3)
    assert row["timed_calls"] == s3.warmups + s3.repetitions and row["measurements"] == s3.repetitions
    assert row["gpu_minutes"] == pytest.approx(8 * (s3.cost.setup_minutes + 6 * s3.cost.seconds_per_iteration / 60), abs=0.1)


@pytest.mark.parametrize("path", SHIPPED, ids=lambda p: p.stem)
def test_every_shipped_config_fits_its_budget(path):
    assert E.estimate(load(path))["fits"]


def test_cli_table_json_and_over_budget(tmp_path):
    out = io.StringIO()
    assert E.main([str(p) for p in SHIPPED], stdout=out) == 0
    lines = out.getvalue().splitlines()
    assert lines[0].split()[:3] == ["experiment", "gpus", "points"] and lines[-1].startswith("TOTAL ")
    out = io.StringIO()
    assert E.main([str(SHIPPED[0]), "--json"], stdout=out) == 0
    assert json.loads(out.getvalue())["experiment"] == SHIPPED[0].stem
    over = write_config(tmp_path, "m1_gemm", repetitions=100000)
    out = io.StringIO()
    assert E.main([str(over)], stdout=out) == 1 and " over" in out.getvalue()
