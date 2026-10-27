"""The diagnostic device configurations (superinfer/mpk/adapters/mirage/diagnostic.py, the 4xH200 hang of 2026-10-27)
on the eight-card harness's dry run: each switch plans, wires and names itself on a DIAG line and in the verdict;
a bad value is refused by name. No GPU."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def dry_run(tmp_path, **env):
    return subprocess.run(["bash", str(ROOT / "scripts/bench-eight-w4a8.sh"), "--dry-run", "--world", "4"], cwd=ROOT,
                          env={**os.environ, "PY": sys.executable, "RUNS": str(tmp_path / "runs"), **env}, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300)


@pytest.mark.parametrize("env, named, ops, collectives", [
    ({"W4A8_DIAG_LAYERS": "2"}, "layers 2 of 40", 81, 5),
    ({"W4A8_DIAG_HC": "0"}, "hc off", 984, 81),
    ({"W4A8_DIAG_LAYERS": "4", "W4A8_DIAG_HC": "0", "W4A8_DIAG_LOCAL_ALLREDUCE": "1"},
     "layers 4 of 40, hc off, allreduce local copy (no NVSHMEM)", 109, 9),
])
def test_each_switch_plans_world_4_and_names_itself(tmp_path, env, named, ops, collectives):
    done = dry_run(tmp_path, **env)
    lines = done.stdout.splitlines()
    assert done.returncode == 0, done.stdout
    assert f"DIAG non-faithful diagnostic: {named}" in lines
    assert f"DRY wiring: {ops} ops resolve on each of 4 ranks, unwired kinds none" in lines
    assert f"OK plan: world=4 weights=w4a8 collectives/token={[collectives] * 4}" in lines
    assert lines[-1].startswith("BENCH-eight-W4A8: PASS dry-run planning only")
    assert lines[-1].endswith(f"; DIAG non-faithful diagnostic: {named}")


@pytest.mark.parametrize("env, named", [({"W4A8_DIAG_LAYERS": "0"}, "W4A8_DIAG_LAYERS='0'"),
                                        ({"W4A8_DIAG_LAYERS": "41"}, "W4A8_DIAG_LAYERS=41: the model has 40 layers"),
                                        ({"W4A8_DIAG_HC": "off"}, "W4A8_DIAG_HC='off'")])
def test_a_bad_value_is_refused_by_name(tmp_path, env, named):
    done = dry_run(tmp_path, **env)
    assert done.returncode == 1 and done.stdout.splitlines()[-1].startswith("BENCH-eight-W4A8: FAIL ValueError: ")
    assert named in done.stdout.splitlines()[-1]
