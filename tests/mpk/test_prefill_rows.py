"""MPK_PREFILL_ROWS: the DSpark step graph's target and front at 8 rows, so a prefill pass feeds 8 prompt tokens while
the draft stays at k rows (builders/dspark_graph.py), and dspark_launch.metrics, whose prefill passes are
ceil(prompt / rows) and whose decode histogram leaves them out."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from superinfer.mpk.adapters.mirage.dspark_launch import metrics
from superinfer.mpk.builders import dspark_graph

CONFIG = Path(__file__).resolve().parents[1] / "server/models/checkpoints/deepseek_v4_1/config.json"


def test_the_target_and_the_front_widen_and_the_draft_does_not(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = json.loads(CONFIG.read_text())
    monkeypatch.setenv("MPK_PREFILL_ROWS", "8")
    graph = dspark_graph.build_dspark_graph(cfg, k=5, seq_len=64, max_new=16, drop_engram_layers=True,
                                            prefill_rows=dspark_graph.prefill_rows())
    assert {name: plan.rows for name, plan in graph.parts} == {"target": 8, "front": 8, "draft": 5, "back": 8}
    monkeypatch.delenv("MPK_PREFILL_ROWS")
    assert dspark_graph.prefill_rows() is None
    graph = dspark_graph.build_dspark_graph(cfg, k=5, seq_len=64, max_new=16, drop_engram_layers=True)
    assert {name: plan.rows for name, plan in graph.parts} == {"target": 6, "front": 6, "draft": 5, "back": 6}


@pytest.mark.parametrize("value", ["1", "x", "9", "4096"])
def test_a_width_outside_the_rings_is_refused(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv("MPK_PREFILL_ROWS", value)
    with pytest.raises(ValueError, match=f"MPK_PREFILL_ROWS='{value}': 2..[0-9]+ rows a prefill pass"):
        dspark_graph.prefill_rows()


def test_the_decode_histogram_is_the_same_at_either_chunk_width() -> None:
    # a 20-id prompt, then decode passes committing 6, 2, 1 ids: k = 5, bins 0..6
    decode = [0, 1, 1, 0, 0, 0, 1]
    at6 = [0, 1, 2, 0, 0, 0, 4]  # prefill 6 6 6 2
    at8 = [0, 1, 1, 0, 1, 0, 3]  # prefill 8 8 4 (8 counts in bin 6)
    ids = list(range(29))
    six, eight = metrics(ids, 20, at6, [], 5), metrics(ids, 20, at8, [], 5, rows=8)
    assert (six["prefill_passes"], eight["prefill_passes"]) == (4, 3)
    assert six["decode_hist"] == eight["decode_hist"] == decode
    assert six["decode_passes"] == eight["decode_passes"] == 3 and six["tau"] == eight["tau"] == 3.0
