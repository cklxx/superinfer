"""The DSpark front's draft-window projection is Wkv.A alone (DeepInfer's prefill_only main_kv_proj): on the release
config its op and store take the KV head's columns only, and on a packed checkpoint the Wkv.A weight the device binds
is the merged Wq.A|Wkv.A's last rows byte for byte, so the ring the store fills is unchanged."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import torch

from superinfer.engine._safetensors import load_checkpoint
from superinfer.mpk.builders import dspark_draft, weights
from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph

ROOT = Path(__file__).resolve().parents[2]
RELEASE = ROOT / "tests/server/models/checkpoints/deepseek_v4_1/config.json"


def test_the_front_projects_and_stores_the_kv_columns_only() -> None:
    config = json.loads(RELEASE.read_text())
    t = config.get("text_config", config)
    ops = dspark_draft.window_store_ops(config, committed=6, seq_len=2048, max_new=8)
    projections = [op for op in ops if op.name == "q_a_kv_proj"]
    stores = [op for op in ops if op.name == "swa_kv_store"]
    assert len(projections) == len(stores) == t["num_nextn_predict_layers"]
    for op, store in zip(projections, stores, strict=True):
        assert op.weights == {"Wkv.A": (t["head_dim"], t["hidden_size"])}
        assert op.outputs == {"q_a_kv": (6, t["head_dim"])}
        assert store.inputs["q_a_kv"] == (6, t["head_dim"])


def test_wkv_alone_binds_the_merged_weights_last_rows(tmp_path: Path) -> None:
    root = weights.write_synthetic(tmp_path / "m", layers=2, experts=8, tiny=True, quant="packed")
    index = weights.open_checkpoint(root)
    plan = build_v41_graph(index.config, seq_len=64, max_new=8, rows=6)
    merged = replace(next(op for op in plan.ops if op.name == "q_a_kv_proj"), index=0)
    ((rows, h),) = merged.weights.values()
    ql = int(index.config.get("text_config", index.config)["q_lora_rank"])
    alone = replace(merged, weights={"Wkv.A": (rows - ql, h)}, outputs={"q_a_kv": (6, rows - ql)})
    bound = {}
    for op in (merged, alone):
        part = replace(plan, ops=[op])
        loader = weights.FusedLoader(weights.map_parameters(index, part), "cpu")
        load_checkpoint(root, loader.load)
        (key,) = op.weights
        bound[key] = loader.fused(part)[(0, key)]
    a, b = bound["Wq.A|Wkv.A"], bound["Wkv.A"]
    assert getattr(b, "fmt", None) == getattr(a, "fmt", None) == "fp8_block32"
    assert torch.equal(a.codes[ql:], b.codes)
    assert torch.equal(a.row_scales()[ql:], b.row_scales())
