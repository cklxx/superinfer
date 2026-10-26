"""The device weight budget of a V4.1 MPK run (superinfer/mpk/adapters/mirage/budget.py, run-v41-mpk.sh step mpk).

- the G3 fixture at the run's lengths plans 61,804,632,576 B on the device: 61,764,920,832 B stored in 18,637 slots
  (8ece217) + 39,711,744 B of FP8 row scales, within the 66 GB budget;
- the release on one card plans 298.350 GB and is refused, naming the excess;
- a checkpoint directory (the tiny synthetic) plans what its parameter map counts, through the engine's own mapping;
- run-v41-mpk.sh checks the budget before it charges GPU-minutes or starts the server.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from superinfer.mpk.adapters.mirage import budget
from superinfer.mpk.builders import fixture, weights

ROOT = Path(__file__).resolve().parents[2]
RELEASE = ROOT / "tests/server/models/checkpoints/deepseek_v4_1/config.json"


def test_the_g3_fixture_plans_61_805_gb_within_the_budget(tmp_path, capsys):
    cfg = tmp_path / "fixture-config.json"
    cfg.write_text(json.dumps(fixture.fixture_config()))
    assert budget.main([str(cfg), "--max-model-len", "4096"]) == 0
    line = capsys.readouterr().out.strip()
    assert line.startswith("PLANNED WEIGHTS: 61804632576 B = 61.805 GB on the device (61764920832 B stored in 18637 "
                           "slots + 39711744 B FP8 row scales), 196 plan ops"), line
    assert budget.main([str(cfg), "--budget-gb", "61.8"]) == 1  # 61.805 > 61.8: the check is on the device bytes


def test_the_release_on_one_card_is_refused(capsys):
    assert budget.main([str(RELEASE)]) == 1
    out = capsys.readouterr().out
    assert "PLANNED WEIGHTS: 298349626368 B = 298.350 GB" in out
    assert "REFUSED: planned weights 298.350 GB exceed the 66 GB budget by 232.350 GB; nothing was loaded" in out


def test_a_checkpoint_dir_plans_through_the_engines_mapping(tmp_path, capsys):
    root = weights.write_synthetic(tmp_path / "DeepSeek-V4.1-Flash", layers=2, tiny=True, quant="packed")
    got = budget.planned(root, 64)
    from superinfer.engine._mpk_v41 import map_checkpoint, require_builder
    from superinfer.engine.mpk import MPKEngineConfig

    _, pmap = map_checkpoint(MPKEngineConfig(model_path=str(root), served_model_name="t", model_family="deepseek_v4_1",
                                             max_model_len=64), require_builder())
    assert got["stored_bytes"] == pmap.resident_bytes() and got["row_scale_bytes"] > 0
    assert budget.main([str(tmp_path / "absent")]) == 2
    assert "PLANNED WEIGHTS: unavailable:" in capsys.readouterr().out


def test_the_run_script_checks_the_budget_before_charging_or_serving():
    body = (ROOT / "scripts/run-v41-mpk.sh").read_text()
    mpk = body[body.index("mpk_row() {"):body.index("ref_row() {")]
    check = mpk.index("superinfer.mpk.adapters.mirage.budget")
    assert check < mpk.index("charge 1") < mpk.index("start_server")
    assert re.search(r'--budget-gb "\$\{MPK_WEIGHT_BUDGET_GB:-66\}"', mpk)
