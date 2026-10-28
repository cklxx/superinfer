"""node-reference-check.sh --engram / --agent and node_reference.py engramcheck: the release's n-gram hash (its
engram.py, not in the repo: ENGRAM_REF [/data/tmp/si-b2/v41-inference-1bae0e10/inference]) against MPK's on the
release tokenizer (ENGRAM_TOKENIZER), cut at 2 and 40 layers; skipped without them. The script refuses Engram where
a side drops it before it does anything."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
REF = Path(os.environ.get("ENGRAM_REF", "/data/tmp/si-b2/v41-inference-1bae0e10/inference"))
TOKENIZER = Path(os.environ.get("ENGRAM_TOKENIZER", "/data/tmp/si-b2/release-tok-1bae0e10/tokenizer.json"))


@pytest.mark.parametrize("args", [["--engram", "--layers", "1"], ["--engram", "--full", "--dspark"],
                                  ["--engram", "--accept"], ["--agent", "agent-fnmatch", "--prompt", "64"],
                                  ["--agent", "../x"]])
def test_engram_and_agent_are_refused_where_they_cannot_hold(args: list[str]) -> None:
    done = subprocess.run(["bash", "scripts/node-reference-check.sh", *args], cwd=ROOT, capture_output=True, text=True,
                          timeout=60)
    assert done.returncode == 2 and "usage:" in done.stderr


@pytest.mark.skipif(not (REF / "engram.py").is_file() or not TOKENIZER.is_file(), reason="no release engram.py/tokenizer")
def test_both_sides_hash_an_agent_prompt_alike_at_either_cut(tmp_path: Path) -> None:
    ids = [0, 128803, *range(1000, 1600), *range(1000, 1600), 128804, 128821]  # a repeat, as code repeats
    (tmp_path / "prompt.json").write_text(json.dumps(ids))
    for layers, kept, n in ((2, "[1]", 1), (40, "[1, 14]", 2)):
        done = subprocess.run([sys.executable, "scripts/node_reference.py", "engramcheck", "--ref", str(REF),
                               "--tokenizer", str(TOKENIZER), "--prompt", str(tmp_path / "prompt.json"),
                               "--layers", str(layers)], cwd=ROOT, capture_output=True, text=True, timeout=600)
        assert done.returncode == 0, done.stdout + done.stderr
        assert done.stdout.splitlines()[-1].startswith(f"ENGRAM-HASH-CHECK: PASS {len(ids) * 24 * n} "
                                                       f"row ids equal: {len(ids)} positions x layers {kept} x 24 ids")
