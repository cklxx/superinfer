"""scripts/prefetch_ab.py on two stand-in node-profile.sh run directories: one line per prefetched kind, off vs on,
the prefetch task's own exec, the step, and a FAIL naming what the on profile lacks."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def profile(run: Path, kinds: dict[str, float], off_ms: float) -> Path:
    run.mkdir()
    (run / "profile.txt").write_text("".join(
        f"MPK-PROFILE rank 0: kind {k} x40: exec per task median {us:.2f} us (p90 {us * 1.5:.2f}), 0.1 ms per "
        f"iteration; critical path 0.1 ms (exec 0.1, holding its queue 0.0, latency 0.0); medians over 30 iterations\n"
        for k, us in kinds.items()) + "MPK-PROFILE: PASS 4 rank profile(s) decoded\n")
    (run / "verdict.txt").write_text(f"MPK-PROFILE: PASS {off_ms} ms off, 11.2 ms on per position (+4.0%); ...\n")
    return run


KINDS = {"v41_linear_packed_norm -> q_b_proj_q": 8.0, "v41_linear_packed -> wv_group_wv": 6.0,
         "v41_linear_packed -> o_proj_x_partial": 5.0, "linear_swapAB -> router_gate_router_logits": 2.0}


def ab(off: Path, on: Path) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "scripts/prefetch_ab.py", "--off", str(off), "--on", str(on)], cwd=ROOT,
                          capture_output=True, text=True, timeout=60)


def test_each_prefetched_kind_off_against_on(tmp_path):
    off = profile(tmp_path / "off", KINDS, 10.77)
    on = profile(tmp_path / "on", {**{k: us / 2 for k, us in KINDS.items()}, "v41_prefetch -> -": 1.5}, 10.20)
    done = ab(off, on)
    lines = done.stdout.splitlines()
    assert done.returncode == 0, done.stdout
    assert "NEXT-PREFETCH-AB: q_b_proj v41_linear_packed_norm -> q_b_proj_q off 8.00 us (p90 12.00) on 4.00 us " \
           "(p90 6.00)" in lines
    assert "NEXT-PREFETCH-AB: router_gate linear_swapAB -> router_gate_router_logits off 2.00 us (p90 3.00) on 1.00 " \
           "us (p90 1.50)" in lines
    assert "NEXT-PREFETCH-AB: prefetch v41_prefetch -> - on 1.50 us (p90 2.25)" in lines
    assert "NEXT-PREFETCH-AB: step off 10.77 ms per position (profiler off), on 10.2 ms per position (profiler off)" \
        in lines
    assert lines[-1].startswith("NEXT-PREFETCH-AB: PASS 4 kinds and 1 prefetch kind(s); ")


def test_an_on_profile_without_the_prefetch_task_fails_by_name(tmp_path):
    done = ab(profile(tmp_path / "off", KINDS, 10.77), profile(tmp_path / "on", KINDS, 10.77))
    assert done.returncode == 1
    assert done.stdout.splitlines()[-1].startswith("NEXT-PREFETCH-AB: FAIL no v41_prefetch task in the on profile "
                                                   "(was MPK_NEXT_PREFETCH=1 set?)")


def test_a_missing_off_run_is_named(tmp_path):
    done = ab(tmp_path / "none", profile(tmp_path / "on", KINDS, 10.77))
    assert done.returncode == 1
    assert done.stdout.splitlines()[-1] == f"NEXT-PREFETCH-AB: FAIL no profile.txt for off ({tmp_path}/none): its " \
        "node-profile.sh run failed or did not run"
