"""scripts/node_reference.py routes: a draft layer's slots are its rows' own picks (the draft's top-k, 3), not
rows x the backbone's top-k (6). k = 5 with five draft rows of 3 experts -> 15 slots."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_draft_slots_count_the_draft_rows_own_experts(tmp_path: Path) -> None:
    k, n = 5, 8  # one verify step of k + 1 rows needs positions 0..k; n greedy ids
    main = [{"layers.0.mlp.gate": [[i, i + 1, i + 2, i + 3, i + 4, i + 5]]} for i in range(n)]
    draft_rows = [[0, 1, 2]] * k  # one forward_spec call: k rows, 3 experts each
    (tmp_path / "result.json").write_text(
        json.dumps({"prompts": [{"name": "p", "greedy": list(range(n)), "drafts": [[-1] * k for _ in range(n)]}]})
    )
    (tmp_path / "routes.json").write_text(
        json.dumps(
            {
                "experts": 384,
                "topk": 6,
                "gates": ["layers.0.mlp.gate", "mtp.0.mlp.gate"],
                "main": {"p": main},
                "draft": {"p": [{"mtp.0.mlp.gate": draft_rows}]},
            }
        )
    )
    done = subprocess.run(
        [
            sys.executable,
            "scripts/node_reference.py",
            "routes",
            "--result",
            str(tmp_path / "result.json"),
            "--routes",
            str(tmp_path / "routes.json"),
            "--k",
            str(k),
            "--world",
            "4",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "draft layers 15 slots -> 3.0 distinct" in done.stdout, done.stdout
