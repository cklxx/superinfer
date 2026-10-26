"""Checkpoint -> GraphPlan parameters (docs/mpk-v41-run.md §10 I-2), on checkpoints written in a tmp dir."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from superinfer.mpk.builders import deepseek_v4_1 as b41
from superinfer.mpk.builders import weights as w
from superinfer.engine.deepinfer_adapter import load_tokenizer
from tests.mpk._checkpoint import CONFIG, write_shard

pytestmark = pytest.mark.portable  # CR-MPKRT-2: needs no device runtime adapter

_REPO = Path(__file__).resolve().parents[2]
SHARD_A, SHARD_B = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
# A one-layer, two-expert V4.1 with the released storage: FP8 attention with UE8M0 block scales, BF16 norms.
TINY = {"vocab_size": 16, "hidden_size": 8, "num_hidden_layers": 1, "num_attention_heads": 2, "head_dim": 4,
        "qk_rope_head_dim": 2, "q_lora_rank": 4, "o_lora_rank": 2, "o_groups": 2, "n_routed_experts": 2,
        "num_experts_per_tok": 1, "moe_intermediate_size": 2}
TENSORS = {
    SHARD_A: {"embed.weight": ("BF16", (16, 8)), "layers.0.attn_norm.weight": ("BF16", (8,)),
              "layers.0.attn.wq_a.weight": ("F8_E4M3", (4, 8)), "layers.0.attn.wq_a.scale": ("F8_E8M0", (1, 1)),
              "layers.0.attn.wkv.weight": ("F8_E4M3", (4, 8)), "layers.0.attn.wkv.scale": ("F8_E8M0", (1, 1))},
    SHARD_B: {"norm.weight": ("BF16", (8,)), "head.weight": ("BF16", (16, 8))},
}


def _write_tiny(root: Path, *, skip: tuple[str, ...] = ()) -> Path:
    root.mkdir(parents=True)
    cfg = copy.deepcopy(json.loads(CONFIG.read_text()))
    cfg["text_config"].update(TINY)
    (root / "config.json").write_text(json.dumps(cfg))
    width = {"BF16": 2, "F8_E4M3": 1, "F8_E8M0": 1}
    weight_map = {}
    for shard, spec in TENSORS.items():
        weight_map |= dict.fromkeys(spec, shard)
        if shard not in skip:
            write_shard(root / shard, {n: (dt, shape, bytes(range(int(np.prod(shape)) * width[dt])))
                                       for n, (dt, shape) in spec.items()})
    (root / w.INDEX).write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    return root


def test_index_sees_two_shards_and_reports_fp8_against_bf16(tmp_path):
    root = _write_tiny(tmp_path / "ckpt")
    index = w.open_checkpoint(root)
    assert index.shards == [SHARD_A, SHARD_B]
    assert index.dtype == "bfloat16"
    assert index.total_bytes == 16 * 8 * 2 + 8 * 2 + 2 * (4 * 8 + 1) + 8 * 2 + 16 * 8 * 2
    assert index.tensor_names("layers.0.attn.") == ["layers.0.attn.wkv.scale", "layers.0.attn.wkv.weight",
                                                    "layers.0.attn.wq_a.scale", "layers.0.attn.wq_a.weight"]
    loaded = w.load_shard(index, SHARD_A)
    assert set(loaded) == set(TENSORS[SHARD_A])
    assert loaded["layers.0.attn.wq_a.weight"].shape == (4, 8)
    assert loaded["layers.0.attn.wq_a.weight"].ravel().tolist() == list(range(32))

    plan = b41.build_v41_graph(json.loads((root / "config.json").read_text()), seq_len=8, max_new=8)
    with pytest.raises(w.DtypeMismatchError, match=r"layers\.0\.attn\.wq_a\.weight is F8_E4M3, plan dtype is bf16"):
        w.map_parameters(index, plan, packed_weights=False)
    # the config declares the release quantization, so by default the FP8 tensors stay packed, and an 8-column one
    # cannot: refused by name, never skipped
    with pytest.raises(w.PackedRefusalError, match=r"layers\.0\.attn\.wq_a\.weight has 8 columns"):
        w.map_parameters(index, plan)


def test_synthetic_checkpoint_maps_every_mla_and_moe_op(tmp_path):
    root = tmp_path / "synthetic"
    run = subprocess.run([sys.executable, "-m", "superinfer.mpk.builders.weights", "--synthetic", str(root),
                          "--layers", "2", "--experts", "8", "--seed", "0"],
                         cwd=_REPO, capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    cfg = json.loads((root / "config.json").read_text())
    t = cfg["text_config"]
    assert (t["num_hidden_layers"], t["n_routed_experts"], len(t["compress_ratios"])) == (2, 8, 2 + 3)

    index = w.open_checkpoint(root)
    assert len(index.shards) >= 2
    plan = b41.build_v41_graph(cfg, seq_len=16, max_new=8)
    pmap = w.map_parameters(index, plan)
    assert pmap.unmapped_ops == []
    mla_moe = {"q_a_kv_proj", "q_a_norm", "q_b_proj", "wv_group", "o_proj", "router_gate", "router_topk",
               "shared_w13", "shared_w2", "experts_w13", "experts_w2"}
    ops = [op for op in plan.ops if op.name in mla_moe]
    assert {(op.name, op.layer) for op in ops} == {(name, layer) for name in mla_moe for layer in (0, 1)}
    assert all(pmap.covers(op.index) for op in ops)
    w13 = next(op.index for op in ops if op.name == "experts_w13" and op.layer == 1)
    assert [n for n, (i, _) in pmap.entries.items() if i == w13] == [
        f"layers.1.ffn.experts.{e}.w{k}.weight" for e in range(8) for k in (1, 3)]
    assert "layers.0.hc_attn_fn" in pmap.unused_tensors

    # The loader `--engine mpk` uses for V4.1: release fixups put BOS at 0 and the 21 multimodal spans at vocab+.
    tokenizer = load_tokenizer(str(root), trust_remote_code=True)
    ids = tokenizer.encode("hi 世界", add_special_tokens=True)
    assert ids[0] == cfg["bos_token_id"]
    assert tokenizer.decode(ids, skip_special_tokens=True) == "hi 世界"
    assert tokenizer.decode([t["vocab_size"] - 1], skip_special_tokens=False)


def test_absent_shard_is_named(tmp_path):
    root = _write_tiny(tmp_path / "ckpt", skip=(SHARD_B,))
    with pytest.raises(w.MissingShardError) as failure:
        w.open_checkpoint(root)
    assert str(root / SHARD_B) in str(failure.value)
    assert "1 of 2 shards" in str(failure.value)
