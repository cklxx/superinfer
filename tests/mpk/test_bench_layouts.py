"""The base bench and DSpark's shared CPU rehearsals in their one- and eight-card layouts.

- the release cut: every rank runs 81 collectives per token (40 after o_proj, 40 after moe_combine, 1 for the
  argmax), at the measured alpha 34.68 us that is 2.809 ms per token; every rank's weights fit one H200;
- with every check passing, each layout's dry run is a PASS with the collective fields filled from the bound plan;
- DSpark's base rehearsals retain the release's Engram refusal alongside measured CPU reports;
- the verdict refuses a report whose collective count is not the layout's;
- without eight SM90 cards the 8-card bench fails in one line before loading anything.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from superinfer.mpk.adapters.mirage import single_card as sc
from superinfer.mpk.adapters.mirage import wire

ROOT = Path(__file__).resolve().parents[2]


def test_the_release_cut_runs_81_collectives_per_rank_and_fits_one_h200_each() -> None:
    from superinfer.mpk.builders.deepseek_v4_1 import H200_HBM_BYTES

    cut = sc.target_plan(8)
    assert cut["collectives"] == [81] * 8 and cut["kinds"] == {"o_proj": 40, "moe_combine": 40, "argmax": 1}
    assert cut["weights"] == "w4a8" and cut["unmapped"] == []
    assert max(cut["rank_bytes"]) <= sc.HBM_FRACTION * H200_HBM_BYTES
    assert round(81 * sc.ALPHA_US / 1e3, 3) == 2.809


@pytest.mark.parametrize("layout, collectives", [(1, 0), (8, 81)])
def test_each_layout_dry_run_passes_with_the_collective_fields(tmp_path, capsys, monkeypatch, layout,
                                                               collectives) -> None:
    monkeypatch.setattr(wire, "require_engram_support", lambda plan: None)  # every other check is real
    out = tmp_path / "r.jsonl"
    name = "single" if layout == 1 else "eight"
    assert sc.main(["bench", "--dry-run", "--layout", name, "--report", str(out)]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[-1].startswith("BENCH-W4A8: DRY-RUN PASS mpk/cpu "), lines[-1]
    report = json.loads(out.read_text())
    assert (report["world"], report["collectives_per_token"], report["alpha_us"]) == (layout, collectives, 34.68)
    assert report["collective_ms_per_token"] == round(collectives * 34.68 / 1e3, 4)
    assert report["cut"] == (None if layout == 1 else "(8, 8, 8)")
    for field in ("ttft_ms", "itl_p50_ms", "itl_p95_ms", "decode_tok_s", "e2e_tok_s"):
        assert report[field] is not None, field  # CPU host timings in a dry run
    assert report["measured_on"] == "cpu" and report["peak_hbm_bytes"] is None
    assert report["collective_share_of_itl"] is None  # a device field
    assert set(report["device_fields"]) >= {"peak_hbm_bytes", "ttft_ms", "itl_p50_ms", "collective_share_of_itl"}
    assert report["collective_count"] == collectives
    assert report["collective_ms"] == pytest.approx(collectives * 34.68 / 1000)
    assert f"[layout {(layout, layout, layout)}]" in lines[-1]


@pytest.mark.parametrize("layout, layers", [(1, "layer 1"), (8, "layers 1,14")])
def test_dspark_base_rehearsals_retain_the_engram_refusal(tmp_path, capsys, layout, layers) -> None:
    if layout == 1:
        from superinfer.mpk.builders import fixture, weights

        # The default fixture has no Engram; audit an explicit declaration.
        (tmp_path / "config.json").write_text(json.dumps(fixture.fixture_config(weights.release_index().config)))
    report, reason, refused = sc.dry_run(sc.DRY_PROTOCOL, world=layout, fixture_root=tmp_path)
    lines = capsys.readouterr().out.strip().splitlines()
    assert reason is None and report is not None
    assert report["runtime"] == "cpu" and report["itl_p50_ms"] > 0
    assert any(line.startswith("DRY engram: MPK wiring: Engram refused") for line in lines)
    assert refused == f"Engram: {layers} lookups not measured"
    assert not any(": FAIL " in line for line in lines)
    if layout == 8:  # Engram is a code gap, not a memory gap: the tables fit beside each rank's weights
        assert any(line.startswith("DRY engram tables: 384006168 + 384016682 rows x 256 x 2 B = 366.22 GiB, "
                                   "45.78 GiB per rank over 8") and "headroom 29.52 GiB per rank" in line
                   for line in lines)


def test_the_verdict_refuses_a_collective_count_that_is_not_the_layouts() -> None:
    report = {"runtime": "cpu", "collectives_per_token": 7}
    assert sc.judge(report, sc.DRY_PROTOCOL, runtime="cpu", collectives=81) == (
        "7 collectives per token, expected 81")


def test_without_eight_sm90_cards_the_8_card_bench_fails_in_one_line(capsys) -> None:
    cut = sc.target_plan(8, log=lambda _: None)
    problem = sc.device_problem(max(cut["rank_bytes"]), cards=8)
    if problem is None:
        pytest.skip("eight SM90 cards are visible")
    assert sc.main(["bench", "--layout", "eight", "--model", "not-loaded"]) == 1
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert last.startswith("BENCH-W4A8: FAIL ") and problem in last and "nothing written or launched" in last


def test_the_script_ends_the_8_card_dry_run_in_a_verdict(tmp_path) -> None:
    env = {**os.environ, "RUNS": str(tmp_path / "runs")}
    done = subprocess.run(["bash", str(ROOT / "scripts/bench-w4a8.sh"), "--dry-run", "--layout", "eight"],
                          capture_output=True, text=True, env=env, cwd=ROOT, timeout=1800)
    lines = done.stdout.strip().splitlines()
    assert any(line.startswith("REPORT {") for line in lines)
    assert lines[-1].startswith("BENCH-W4A8: "), lines[-1]
    assert (done.returncode == 0) == lines[-1].startswith(("BENCH-W4A8: DRY-RUN PASS", "BENCH-W4A8: REFUSED "))
