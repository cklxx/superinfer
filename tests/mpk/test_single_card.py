"""scripts/package-source.sh then scripts/bench-w4a8.sh --dry-run from the packaged tree: a source tree without
git still reports its recorded revision in the REPORT and the BENCH-W4A8 verdict."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_packaged_source_without_git_reports_its_recorded_revision(tmp_path) -> None:
    # Commit the actual working source in an isolated repository, package it with the production script,
    # then run the real two-layout CPU bench from the resulting tree. No git lookup is replaced.
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    files = set(subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).splitlines())
    files.add("scripts/package-source.sh")
    for name in files:
        if (ROOT / name).is_dir():  # gitlinks have no file payload in a source archive
            continue
        dest = checkout / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, dest)
    git = ["git", "-c", "user.name=source-test", "-c", "user.email=source-test@localhost",
           "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null"]
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "source revision CPU reproduction"]):
        subprocess.run([*git, *args], cwd=checkout, check=True, capture_output=True, timeout=60)
    expected = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
    tree_hash = subprocess.check_output(["git", "rev-parse", "HEAD^{tree}"], cwd=checkout, text=True).strip()
    archive = tmp_path / "source.tar.gz"
    subprocess.run(["bash", "scripts/package-source.sh", str(archive)], cwd=checkout, check=True,
                   capture_output=True, timeout=60)
    tree = tmp_path / "tree-without-git"
    with tarfile.open(archive) as package:
        package.extractall(tree, filter="data")
    assert not (tree / ".git").exists()
    assert subprocess.run(["git", "rev-parse", "HEAD"], cwd=tree, capture_output=True).returncode != 0
    assert (tree / "SOURCE_REVISION").read_text().splitlines() == [expected, f"tree {tree_hash}"]
    env = {**os.environ, "PY": sys.executable, "PYTHONPATH": str(tree), "RUNS": str(tmp_path / "runs"),
           "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           # The packaged record takes precedence even over a different, real operator-supplied revision.
           "SUPERINFER_SOURCE_COMMIT": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()}
    done = subprocess.run(["bash", "scripts/bench-w4a8.sh", "--dry-run", "--prompt", "1", "--out", "2",
                           "--warmup", "0", "--reps", "1"], cwd=tree, env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout + done.stderr
    reports = [json.loads(line[7:]) for line in done.stdout.splitlines() if line.startswith("REPORT ")]
    assert len(reports) == 2 and [r["cards"] for r in reports] == [1, 8]
    assert all(r["commit"] == expected and len(r["commit"]) == 40 and r["status"] == "dry-run" for r in reports)
    assert done.stdout.strip().splitlines()[-1].startswith("BENCH-W4A8: DRY-RUN PASS ")
    assert f"bench-w4a8: commit {expected}," in done.stderr
