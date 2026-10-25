"""Blocker 6 (docs/brief-plan41.md): the three V4.1 features the sparse plan left out, one test each.

None of the three gained an op: each needs an SM90 task that does not exist (docs/plan41-summary.md). So each test
proves the key stays in `plan.unmodeled` with its named refusal, that the plan's op count is the one the config's
arithmetic gives with zero ops for the feature, and that every op still has a producer and a registration function.
The candidate restriction also proves its exact range and its refusal at the first context past it.
"""

from __future__ import annotations

import json

import pytest

from superinfer.mpk.adapters.mirage.wire import plan_gaps, resolve
from superinfer.mpk.builders.deepseek_v4_1 import H200_HBM_BYTES, GraphPlan, build_v41_graph, sparse_attention
from superinfer.mpk.builders.v41_attention import V41AttentionShape
from superinfer.mpk.builders.weights import FIXTURE_CONFIG

FULL = json.loads(FIXTURE_CONFIG.read_text())
T = FULL.get("text_config", FULL)
SHAPE = V41AttentionShape.from_config(FULL)
SEQ_LEN, MAX_NEW = 2048, 256  # wire --coverage's plan

# Ops per decoder layer of the sparse path, by the builder's construction: attn_norm, q_a_kv_proj, q_a_norm, q_b_proj;
# swa_kv_store, kv_gather, attend_split, attend_merge; inverse_rope, wv_group, o_proj, ffn_norm; and the nine MoE ops
# (router_gate, router_topk, shared w13/act/w2, experts w13/act/w2, moe_combine). A KV source adds the compressor and
# index-K pair (4 ops), an index source the index query (3 ops) and the indexer (index_logits, index_topk).
PER_LAYER, PER_KV_SOURCE, PER_INDEX_SOURCE, EMBED, HEAD = 4 + 4 + 4 + 9, 4, 3 + 2, 1, 4


def expected_ops(cfg: dict) -> int:
    """The plan's op count from the config alone, with no op for hc_mult, Engram or the candidate restriction."""
    t = cfg.get("text_config", cfg)
    shape = V41AttentionShape.from_config(cfg)
    layers = range(t["num_hidden_layers"])
    return (EMBED + HEAD + PER_LAYER * len(layers)
            + PER_KV_SOURCE * sum(shape.is_kv_source(i) for i in layers)
            + PER_INDEX_SOURCE * sum(shape.is_index_source(i) for i in layers))


@pytest.fixture(scope="module")
def plan() -> GraphPlan:
    p = build_v41_graph(FULL, seq_len=SEQ_LEN, max_new=MAX_NEW)
    assert p.attention_impl.endswith("sparse_attention")
    return p


def assert_wires(p: GraphPlan) -> None:
    assert plan_gaps(p) == []
    assert [op.index for op, _kernel, _fn in resolve(p)] == list(range(len(p.ops)))


def test_hc_mult_stays_unmodelled_with_the_missing_glue_kind_named(plan: GraphPlan) -> None:
    assert T["hc_mult"] > 1
    why = plan.unmodeled["hc_mult"]
    assert "glue kind hc_mix, no SM90 task" in why and "hc.py:272" in why and "hc_sinkhorn_iters Sinkhorn" in why
    assert f"({(2 + T['hc_mult']) * T['hc_mult']} at hc_mult {T['hc_mult']})" in why
    assert "fit moe_mul_sum_add_sm100" in why and "would read weights with no producer" in why
    assert not [op for op in plan.ops if op.name.startswith(("hc_", "mhc"))]
    # the residual stays one hidden_size stream: every o_proj writes x of hidden_size, not hc_mult copies
    assert {op.outputs["x"] for op in plan.ops if op.name == "o_proj"} == {(1, T["hidden_size"])}
    assert len(plan.ops) == expected_ops(FULL)
    assert_wires(plan)


def test_engram_stays_unmodelled_with_embed_layer_refused_by_name(plan: GraphPlan) -> None:
    why = plan.unmodeled["engram_layer_ids"]
    table = max(T["engram_num_embeddings"]) * T["engram_head_dim"] * 2
    assert table > H200_HBM_BYTES
    assert "embed_layer is refused" in why and "glue kind engram_gate" in why and "engram.py:221" in why
    assert f"{table / 1e9:.2f} GB" in why
    assert "the hash has no producer" in why
    # the Engram layers plan exactly the ops a non-Engram layer of the same source kind plans
    names = {i: [op.name for op in plan.ops if op.layer == i] for i in range(T["num_hidden_layers"])}
    for layer in T["engram_layer_ids"]:
        twin = next(i for i in names if i not in T["engram_layer_ids"] and SHAPE.is_kv_source(i) == SHAPE.is_kv_source(
            layer) and SHAPE.is_index_source(i) == SHAPE.is_index_source(layer) and SHAPE.is_sparse(i) == SHAPE.is_sparse(
            layer))
        assert names[layer] == names[twin], (layer, twin)
    assert [op.name for op in plan.ops if op.layer is None and op.stage == "embed"] == ["embedding"]
    assert len(plan.ops) == expected_ops(FULL)
    assert_wires(plan)


def consumers() -> list[int]:
    source = T["candidate_source_layer_id"]
    return [i for i in range(source + 1, T["num_hidden_layers"]) if SHAPE.is_index_source(i)]


def test_candidate_restriction_is_exact_up_to_its_block_count_and_refused_past_it(plan: GraphPlan) -> None:
    source, blocks, size = T["candidate_source_layer_id"], T["candidate_topk_blocks"], T["candidate_block_size"]
    assert consumers() and "candidate_topk_blocks" in plan.unmodeled
    assert "fits argmax_partial_sm100" in plan.unmodeled["candidate_topk_blocks"]
    assert not [op for op in plan.ops if op.name.startswith("candidate")]  # no consumer-less block ops
    # in the coverage plan every consumer's indexer notes that the source's blocks cover all its valid blocks
    for op in plan.ops:
        if op.name == "index_logits":
            noted = [n for n in op.notes if n.startswith("candidate restriction")]
            assert bool(noted) == (op.layer in consumers()), op.layer
            if noted:
                block = size * SHAPE.compress_ratios[source] // SHAPE.compress_ratios[op.layer]
                tokens = (SEQ_LEN + MAX_NEW) // SHAPE.compress_ratios[op.layer]
                assert f"{blocks} candidate blocks of {block} cover all {-(-tokens // block)} valid blocks" in noted[0]
    assert len(plan.ops) == expected_ops(FULL)
    assert_wires(plan)
    # the largest context whose consumers' valid blocks all fit in the candidate set builds and wires ...
    assert {SHAPE.compress_ratios[i] for i in consumers()} == {SHAPE.compress_ratios[source]}  # cross_layer.py:231
    last = blocks * size * SHAPE.compress_ratios[source]
    edge = build_v41_graph(FULL, seq_len=last - 1, max_new=1)
    assert len(edge.ops) == expected_ops(FULL)
    assert_wires(edge)
    # ... one token more is refused, naming the block size
    with pytest.raises(ValueError, match=rf"candidate_topk_blocks: layer {consumers()[0]}'s indexer .* "
                                         rf"candidate_block_size {size} .* in {blocks + 1} blocks"):
        build_v41_graph(FULL, seq_len=last, max_new=1)


def test_a_config_without_the_candidate_keys_plans_no_restriction() -> None:
    cfg = {k: v for k, v in T.items() if not k.startswith("candidate_")}
    p = build_v41_graph(cfg, seq_len=SEQ_LEN, max_new=MAX_NEW, attention_impl=sparse_attention)
    assert "candidate_topk_blocks" not in p.unmodeled
    assert not [n for op in p.ops for n in op.notes if n.startswith("candidate restriction")]
    assert len(p.ops) == expected_ops(cfg)
