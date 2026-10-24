from __future__ import annotations

from pathlib import Path

import pytest

from superinfer.bench import shapes as S

V41 = Path(__file__).resolve().parents[1] / "models/checkpoints/deepseek_v4_1"


@pytest.fixture
def cfg():
    return S.load_config(V41)


def test_gemm_shapes_from_real_v41_config(cfg):
    got = [(s.name, s.kind, s.n.value, s.k.value, s.n.source, s.k.source) for s in S.gemm_shapes(cfg)]
    assert got == [
        ("attn.q_a_kv_swa_proj", "dense", 1280 + 512, 5120, "q_lora_rank+head_dim", "hidden_size"),
        ("attn.q_b_proj", "dense", 64 * 512 + 32 * 128, 1280,
         "num_attention_heads*head_dim+index_n_heads*index_head_dim", "q_lora_rank"),
        ("attn.out_proj", "dense", 5120, 8 * 1024, "hidden_size", "o_groups*o_lora_rank"),
        ("shared_expert.w13", "dense", 2 * 2304, 5120, "2*n_shared_experts*moe_intermediate_size", "hidden_size"),
        ("shared_expert.w2", "dense", 5120, 2304, "hidden_size", "n_shared_experts*moe_intermediate_size"),
        ("routed_expert.w13", "expert", 2 * 2304, 5120, "2*moe_intermediate_size", "hidden_size"),
        ("routed_expert.w2", "expert", 5120, 2304, "hidden_size", "moe_intermediate_size"),
    ]
    # Every K is a whole number of 128-wide scale blocks, as the SM90 FP8 path requires.
    assert all(s.k.value % 128 == 0 for s in S.gemm_shapes(cfg))


def test_low_m_shapes_add_bf16_gate_and_wv_group(cfg):
    extra = [(s.name, s.n.value, s.k.value, s.n.source, s.k.source) for s in S.low_m_shapes(cfg)][-2:]
    assert extra == [
        ("moe.gate", 384, 5120, "n_routed_experts", "hidden_size"),
        ("attn.wv_group", 1024, 8 * 512, "o_lora_rank", "num_attention_heads/o_groups*head_dim"),
    ]
    assert all(s.kind == "dense" for s in S.low_m_shapes(cfg))
    assert S.LOW_M == (1, 2, 4, 8, 16) and S.GEMM_M == (1, 8, 32, 128, 512)


def test_attention_and_indexer_shapes(cfg):
    att = S.attention_shape(cfg)
    assert (att.heads, att.head_dim, att.kv_heads, att.topk) == (
        S.Dim(64, "num_attention_heads"), S.Dim(512, "head_dim"), S.Dim(1, "num_key_value_heads"), S.Dim(512, "index_topk"))
    idx = S.indexer_shape(cfg)
    assert (idx.heads, idx.head_dim, idx.topk) == (
        S.Dim(32, "index_n_heads"), S.Dim(128, "index_head_dim"), S.Dim(512, "index_topk"))
    assert att.as_json()["topk"] == {"value": 512, "source": "index_topk"}


def test_flat_config_and_missing_keys(tmp_path, cfg):
    assert S.text_config(cfg) == cfg  # already flat
    broken = dict(cfg)
    del broken["o_lora_rank"]
    with pytest.raises(KeyError, match="o_lora_rank"):
        S.gemm_shapes(broken)
    with pytest.raises(FileNotFoundError, match="config.json"):
        S.load_config(tmp_path)
    with pytest.raises(ValueError, match="o_groups"):
        S.low_m_shapes({**cfg, "o_groups": 7})
