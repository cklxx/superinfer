"""scripts/node-dspark-k.sh: one node-dspark.sh launch per k, each line named by its k, and a last line that PASSes
only when every k did."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def sweep(tmp_path: Path, **env: str) -> list[str]:
    done = subprocess.run(["bash", str(ROOT / "scripts/node-dspark-k.sh")], cwd=ROOT, capture_output=True, text=True,
                          timeout=120, env={**os.environ, "MODEL_DIR": str(tmp_path), **env})
    return done.stdout.strip().splitlines()


def test_every_k_passing_is_summed_up(tmp_path):
    lines = sweep(tmp_path, DSPARK_K_STEP='echo "DSPARK-STEP: PASS tau=2.$DSPARK_K itl=$DSPARK_K.5ms k=$DSPARK_K base=$DSPARK_BASE"')
    assert lines == ["DSPARK-K 4: DSPARK-STEP: PASS tau=2.4 itl=4.5ms k=4 base=0",
                     "DSPARK-K 3: DSPARK-STEP: PASS tau=2.3 itl=3.5ms k=3 base=0",
                     "DSPARK-K: PASS k=4 tau=2.4 itl=4.5ms, k=3 tau=2.3 itl=3.5ms"]


def test_without_a_rank_cache_each_k_fails_by_name(tmp_path):
    lines = sweep(tmp_path)
    assert lines[-1] == "DSPARK-K: FAIL k=4 k=3 with no passing DSPARK-STEP"
    assert f"DSPARK-K 3: DSPARK-STEP: FAIL no rank cache under {tmp_path}/rank-cache (node-run.sh four|eight --setup-only)" \
        in lines
