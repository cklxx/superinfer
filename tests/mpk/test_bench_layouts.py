"""The base V4.1 MPK bench in its two layouts (superinfer/mpk/adapters/mirage/single_card.py `bench --layout`,
scripts/bench-w4a8.sh): one card on the G3 fixture with no collectives, and eight cards as the (8, 8, 8) cut of the
release with 81 collectives per token. Both are dry-runnable on the CPU, print a REPORT line, and end in a FAIL
line on any break, or a REFUSED line (exit 0) when the wiring refuses part of the model.

- the release cut: every rank runs 81 collectives per token (40 after o_proj, 40 after moe_combine, 1 for the
  argmax), at the measured alpha 34.68 us that is 2.809 ms per token; every rank's weights fit one H200;
- with every check passing, each layout's dry run is a PASS with the collective fields filled from the bound plan;
- the default single-card fixture has no Engram module; explicit Engram configs and the release cut still print
  their REPORT and then end REFUSED, naming the release's Engram layers they leave unmeasured;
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


@pytest.mark.parametrize("planner", [sc.release_cut, sc.target_plan])
def test_the_release_cut_runs_81_collectives_per_rank_and_fits_one_h200_each(planner) -> None:
    from superinfer.mpk.builders.deepseek_v4_1 import H200_HBM_BYTES

    cut = planner(8)
    assert cut["collectives"] == [81] * 8 and cut["kinds"] == {"o_proj": 40, "moe_combine": 40, "argmax": 1}
    assert cut["weights"] == "w4a8" and cut["unmapped"] == []
    assert max(cut["rank_bytes"]) <= sc.HBM_FRACTION * H200_HBM_BYTES
    assert round(81 * sc.ALPHA_US / 1e3, 3) == 2.809


@pytest.mark.parametrize("layout, collectives", [(1, 0), (8, 7)])
def test_each_layout_dry_run_passes_with_the_collective_fields(tmp_path, capsys, monkeypatch, layout,
                                                               collectives) -> None:
    monkeypatch.setattr(wire, "require_engram_support", lambda plan: None)  # every other check is real
    out = tmp_path / "r.jsonl"
    assert sc.main(["bench", "--dry-run", "--layout", str(layout), "--fixture", str(tmp_path / "missing"),
                    "--report", str(out)]) == 0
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
    if layout == 8:
        assert any("collectives per token per rank [81]" in line for line in lines)
        assert any("81 x 34.68 us = 2.809 ms per token" in line for line in lines)


@pytest.mark.parametrize("layout, layers", [(1, "layer 1"), (8, "layers 1,14")])
def test_on_main_each_layout_ends_refused_on_engram_after_its_report(tmp_path, capsys, layout, layers) -> None:
    args = ["bench", "--dry-run", "--layout", str(layout)]
    if layout == 1:
        from superinfer.mpk.builders import fixture, weights

        # Use a real, explicitly declared Engram config; the default fixture has none.
        (tmp_path / "config.json").write_text(json.dumps(fixture.fixture_config(weights.release_index().config)))
        args += ["--fixture", str(tmp_path)]
    assert sc.main(args) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    report = max(i for i, line in enumerate(lines) if line.startswith("REPORT {"))
    assert any(line.startswith("DRY engram: MPK wiring: Engram refused") for line in lines[:report])
    assert lines[-1] == f"BENCH-W4A8: REFUSED Engram: {layers} lookups not measured", lines[-1]
    assert report == len(lines) - 2 and not any(": FAIL " in line for line in lines)
    if layout == 8:  # Engram is a code gap, not a memory gap: the tables fit beside each rank's weights
        assert any(line.startswith("DRY engram tables: 384006168 + 384016682 rows x 256 x 2 B = 366.22 GiB, "
                                   "45.78 GiB per rank over 8") and "headroom 29.52 GiB per rank" in line
                   for line in lines)


@pytest.mark.parametrize("world, dropped", [(1, (1,)), (8, (1, 14))])
def test_explicit_drop_engram_switch_reaches_the_shared_target_plan(tmp_path, monkeypatch, world, dropped) -> None:
    seen = []
    require_support = wire.require_engram_support

    def checked_support(plan):
        require_support(plan)
        seen.append(plan.dropped_engram_layers)

    monkeypatch.setattr(sc, "DROP_ENGRAM", True)
    monkeypatch.setattr(wire, "require_engram_support", checked_support)
    if world == 1:
        from superinfer.mpk.builders import fixture, weights

        (tmp_path / "config.json").write_text(json.dumps(fixture.fixture_config(weights.release_index().config)))
    cut = sc.target_plan(world, fixture_root=tmp_path)
    target = cut["target"]
    assert seen == [dropped] * world
    assert target["target_device_refusal"] is None
    assert target["collective_count"] == (0 if world == 1 else 81)


def test_the_verdict_refuses_a_collective_count_that_is_not_the_layouts() -> None:
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    report = {"commit": commit, "runtime": "cpu", "collectives_per_token": 7}
    assert sc.judge(report, sc.DRY_PROTOCOL, runtime="cpu", collectives=81) == (
        "7 collectives per token, expected 81")


def test_without_eight_sm90_cards_the_8_card_bench_fails_in_one_line(capsys) -> None:
    cut = sc.release_cut(8)
    if sc.device_problem(8, max(cut["rank_bytes"])) is None:
        pytest.skip("eight SM90 cards are visible")
    assert sc.main(["bench", "--layout", "8"]) == 1
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert last.startswith("BENCH-W4A8: FAIL ") and "nothing loaded or launched" in last


def test_the_script_ends_the_8_card_dry_run_in_a_verdict(tmp_path) -> None:
    env = {**os.environ, "RUNS": str(tmp_path / "runs")}
    done = subprocess.run(["bash", str(ROOT / "scripts/bench-w4a8.sh"), "--dry-run", "--layout", "8"],
                          capture_output=True, text=True, env=env, cwd=ROOT, timeout=1800)
    lines = done.stdout.strip().splitlines()
    assert any(line.startswith("REPORT {") for line in lines)
    assert lines[-1].startswith("BENCH-W4A8: "), lines[-1]
    assert (done.returncode == 0) == lines[-1].startswith(("BENCH-W4A8: DRY-RUN PASS", "BENCH-W4A8: REFUSED "))


@pytest.mark.parametrize("layout, collectives", [(1, 0), (8, 81)])
def test_named_layout_dry_run_passes_with_the_collective_fields(tmp_path, capsys, monkeypatch, layout,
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



@pytest.mark.parametrize("release_entry", [False, True])
@pytest.mark.parametrize("layout, layers", [(1, "layer 1"), (8, "layers 1,14")])
def test_dspark_base_rehearsals_retain_the_engram_refusal(tmp_path, capsys, layout, layers, release_entry) -> None:
    if layout == 1:
        from superinfer.mpk.builders import fixture, weights

        # The default fixture has no Engram; audit an explicit declaration.
        (tmp_path / "config.json").write_text(json.dumps(fixture.fixture_config(weights.release_index().config)))
    if release_entry and layout == 8:
        report, reason, refused = sc.dry_run_cut(sc.DRY_PROTOCOL, layout)
    else:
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


def test_the_verdict_refuses_a_collective_count_that_is_not_the_layouts_named() -> None:
    report = {"commit": sc._commit(), "runtime": "cpu", "collectives_per_token": 7}
    assert sc.judge(report, sc.DRY_PROTOCOL, runtime="cpu", collectives=81) == (
        "7 collectives per token, expected 81")


def test_without_eight_sm90_cards_the_8_card_bench_fails_in_one_line_named(capsys) -> None:
    cut = sc.target_plan(8, log=lambda _: None)
    problem = sc.device_problem(8, max(cut["rank_bytes"]))
    if problem is None:
        pytest.skip("eight SM90 cards are visible")
    assert sc.main(["bench", "--layout", "eight", "--model", "not-loaded"]) == 1
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert last.startswith("BENCH-W4A8: FAIL ") and problem in last and "nothing written or launched" in last


def test_the_script_ends_the_8_card_dry_run_in_a_verdict_named(tmp_path) -> None:
    env = {**os.environ, "RUNS": str(tmp_path / "runs")}
    done = subprocess.run(["bash", str(ROOT / "scripts/bench-w4a8.sh"), "--dry-run", "--layout", "eight"],
                          capture_output=True, text=True, env=env, cwd=ROOT, timeout=1800)
    lines = done.stdout.strip().splitlines()
    assert any(line.startswith("REPORT {") for line in lines)
    assert lines[-1].startswith("BENCH-W4A8: "), lines[-1]
    assert (done.returncode == 0) == lines[-1].startswith(("BENCH-W4A8: DRY-RUN PASS", "BENCH-W4A8: REFUSED "))
