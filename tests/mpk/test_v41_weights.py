"""Checkpoint -> GraphPlan parameters, on a tiny synthetic V4.1 checkpoint with the released tensor names."""

from __future__ import annotations

import copy
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from superinfer.mpk.builders import deepseek_v4_1 as b41
from superinfer.mpk.builders import weights as w
from tests.mpk._checkpoint import CONFIG, write_shard

EXPERTS = 2
TINY = {"vocab_size": 16, "hidden_size": 8, "num_hidden_layers": 1, "num_attention_heads": 2, "head_dim": 4,
        "qk_rope_head_dim": 2, "q_lora_rank": 4, "o_lora_rank": 2, "o_groups": 2, "n_routed_experts": EXPERTS,
        "num_experts_per_tok": 1, "moe_intermediate_size": 2}
SHARD_A, SHARD_B = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
NORM = struct.pack("<8f", *range(8))


def _bytes(dtype: str, shape: tuple[int, ...]) -> bytes:
    width = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "F8_E8M0": 1, "I8": 1}[dtype]
    return bytes(int(np.prod(shape)) * width)


def _quantized(name: str, dtype: str, shape: tuple[int, ...]) -> dict:
    return {f"{name}.weight": (dtype, shape), f"{name}.scale": ("F8_E8M0", (shape[0], 1))}


def _shards() -> dict[str, dict]:
    a = {"embed.weight": ("BF16", (16, 8)), "layers.0.attn_norm.weight": ("F32", (8,)),
         "layers.0.attn.q_norm.weight": ("BF16", (4,)), "layers.0.attn.kv_norm.weight": ("BF16", (4,)),
         "layers.0.attn.attn_sink": ("F32", (2,))}
    for name, shape in (("wq_a", (4, 8)), ("wkv", (4, 8)), ("wq_b", (8, 4)), ("wo_a", (4, 4)), ("wo_b", (8, 4))):
        a |= _quantized(f"layers.0.attn.{name}", "F8_E4M3", shape)
    b = {"layers.0.ffn_norm.weight": ("BF16", (8,)), "layers.0.ffn.gate.weight": ("BF16", (EXPERTS, 8)),
         "layers.0.ffn.gate.bias": ("F32", (EXPERTS,)), "norm.weight": ("BF16", (8,)), "head.weight": ("BF16", (16, 8))}
    for which, shape in (("w1", (2, 8)), ("w3", (2, 8)), ("w2", (8, 2))):
        b |= _quantized(f"layers.0.ffn.shared_experts.{which}", "F8_E4M3", shape)
        for e in range(EXPERTS):
            b |= _quantized(f"layers.0.ffn.experts.{e}.{which}", "I8", (shape[0], shape[1] // 2))
    out = {}
    for shard, spec in ((SHARD_A, a), (SHARD_B, b)):
        out[shard] = {n: (dt, shape, NORM if n == "layers.0.attn_norm.weight" else _bytes(dt, shape))
                      for n, (dt, shape) in spec.items()}
    return out


def _config() -> dict:
    cfg = copy.deepcopy(json.loads(CONFIG.read_text()))
    cfg["text_config"].update(TINY)
    return cfg


def _write(root: Path, *, skip: tuple[str, ...] = ()) -> Path:
    root.mkdir(parents=True)
    (root / "config.json").write_text(json.dumps(_config()))
    weight_map = {}
    for shard, tensors in _shards().items():
        weight_map |= dict.fromkeys(tensors, shard)
        if shard not in skip:
            write_shard(root / shard, tensors)
    (root / w.INDEX).write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    return root


def test_index_sees_two_shards_and_loads_one(tmp_path):
    index = w.open_checkpoint(_write(tmp_path / "ckpt"))
    shards = _shards()
    assert index.shards == (SHARD_A, SHARD_B)
    assert index.dtype == "bfloat16"
    assert index.total_bytes == sum(len(p) for t in shards.values() for _, _, p in t.values())
    assert index.tensor_names("layers.0.attn.wq_") == ["layers.0.attn.wq_a.scale", "layers.0.attn.wq_a.weight",
                                                       "layers.0.attn.wq_b.scale", "layers.0.attn.wq_b.weight"]
    loaded = w.load_shard(index, SHARD_A)
    assert set(loaded) == set(shards[SHARD_A])
    assert loaded["layers.0.attn_norm.weight"].tolist() == list(range(8))
    assert loaded["layers.0.attn.wq_a.weight"].shape == (4, 8)


def test_parameter_map_covers_mla_and_moe_ops(tmp_path):
    index = w.open_checkpoint(_write(tmp_path / "ckpt"))
    plan = b41.build_v41_graph(_config(), seq_len=8, max_new=8, attention_impl=b41.dense_attention)
    pmap = w.map_parameters(index, plan)

    for op in ("q_a_kv_proj", "q_a_norm", "q_b_proj", "wv_group", "o_proj", "router_gate", "router_topk",
               "shared_w13", "shared_w2", "experts_w13", "experts_w2", "attn_norm", "ffn_norm", "embedding",
               "final_norm", "lm_head"):
        assert pmap.covers(op), op
    entry = {e.key: e for e in pmap.entries}
    assert entry["Wq.A|Wkv.A"].tensors == ("layers.0.attn.wq_a.weight", "layers.0.attn.wkv.weight")
    assert entry["Wq.A|Wkv.A"].scales == ("layers.0.attn.wq_a.scale", "layers.0.attn.wkv.scale")
    assert entry["experts.w13"].tensors == tuple(f"layers.0.ffn.experts.{e}.w{i}.weight"
                                                 for e in range(EXPERTS) for i in (1, 3))
    assert entry["gate.bias"].scales == (None,)
    # Listed, not skipped: dense attention's per-head q norm has no V4.1 tensor.
    assert [(u.op, u.key) for u in pmap.unmapped] == [("attention", "q_norm.weight")]
    assert pmap.unclaimed == ["layers.0.attn.attn_sink"]
    with pytest.raises(w.UnmappedOpError, match="plan op attention .* 'q_norm.weight'"):
        pmap.require_complete()


def test_absent_shard_is_named(tmp_path):
    root = _write(tmp_path / "ckpt", skip=(SHARD_B,))
    with pytest.raises(w.MissingShardError) as failure:
        w.open_checkpoint(root)
    assert str(root / SHARD_B) in str(failure.value)
    assert "1 of 2 shards" in str(failure.value)
