"""scripts/node-collect.sh, on a stand-in workspace: one tarball with the run directories and the logs next to the
source, an environment with its secrets taken out, and a last line carrying the md5 to compare after the pull."""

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
    (tmp_path / "node-run.out").write_text("STEP bench\n")
    done = subprocess.run(["bash", str(ROOT / "scripts/node-collect.sh"), "final"], cwd=ROOT, capture_output=True,
                          text=True, timeout=300, env={**os.environ, "WS": str(tmp_path), "HF_TOKEN": "hf_secret"})
    tarball = tmp_path / "collect-final.tar.gz"
    md5 = hashlib.md5(tarball.read_bytes()).hexdigest()
    assert done.stdout.strip().splitlines()[-1].startswith(f"COLLECT final: {md5}  {tarball} "), done.stdout
    with tarfile.open(tarball) as tar:
        names = tar.getnames()
        env = tar.extractfile("final/system/env-redacted.txt").read().decode()
    assert {"final/runs/node-run-four-x/node-run.txt", "final/workspace/node-run.out"} <= set(names)
    assert "hf_secret" not in env and "HF_TOKEN" not in env
