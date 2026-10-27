"""scripts/node-collect.sh, on a stand-in workspace: one tarball with the run directories and the logs next to the
source (without the profiler's whole buffers: node-profile.sh packs rank 0's written part), an environment with its
secrets taken out, and a last line carrying the md5 to compare after the pull."""

from __future__ import annotations

import hashlib
import os
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_the_collection_holds_the_run_and_its_md5_names_the_tarball(tmp_path):
    run = tmp_path / "superinfer/lab/runs/node-run-four-x"
    run.mkdir(parents=True)
    (run / "node-run.txt").write_text("NODE-RUN four: FAIL bench: ...\n")
    (run / "bench-eight-w4a8-x/mpk").mkdir(parents=True)
    (run / "bench-eight-w4a8-x/mpk/profile_rank0.bin").write_bytes(bytes(64))
    (run / "raw-rank0.tar.zst").write_bytes(b"raw")
    (tmp_path / "node-run.out").write_text("STEP bench\n")
    accept = tmp_path / "ref-check/runs/accept-x"
    accept.mkdir(parents=True)
    (accept / "accept.json").write_text("{}")
    (accept / "routes.json").write_text("{}")
    done = subprocess.run(["bash", str(ROOT / "scripts/node-collect.sh"), "final"], cwd=ROOT, capture_output=True,
                          text=True, timeout=300, env={**os.environ, "WS": str(tmp_path), "HF_TOKEN": "hf_secret"})
    tarball = tmp_path / "collect-final.tar.gz"
    md5 = hashlib.md5(tarball.read_bytes()).hexdigest()
    assert done.stdout.strip().splitlines()[-1].startswith(f"COLLECT final: {md5}  {tarball} "), done.stdout
    with tarfile.open(tarball) as tar:
        names = tar.getnames()
        env = tar.extractfile("final/system/env-redacted.txt").read().decode()
    assert {"final/runs/node-run-four-x/node-run.txt", "final/runs/node-run-four-x/raw-rank0.tar.zst",
            "final/workspace/node-run.out", "final/ref-runs/accept-x/accept.json",
            "final/ref-runs/accept-x/routes.json"} <= set(names)
    assert not [n for n in names if n.endswith("profile_rank0.bin")], names
    assert "hf_secret" not in env and "HF_TOKEN" not in env
