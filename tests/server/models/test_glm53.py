from __future__ import annotations

import pytest

from superinfer.models.ports.glm53 import Glm5NextForConditionalGeneration, build_plan
from superinfer.models.ports.plan import Attention
from tests.server.models.helpers import RecordingRuntime, config_for


def test_glm53_release_layer_plan():
    plan = build_plan(config_for("glm_5_3"))
    assert len(plan.layers) == 45
    assert len(plan.kda_layers) == 34
    assert plan.mla_layers == (3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43)
    assert plan.dense_layers == (0, 1, 2)
    assert all(layer.attention == Attention.SPARSE_MLA for layer in plan.layers if layer.index in plan.mla_layers)
    assert plan.mtp_layers == 1  # separate from the target's 45 attention layers


def test_glm53_shapes_and_numerics_from_checkpoint_inventory():
    plan = build_plan(config_for("glm_5_3"))
    assert (plan.hidden_size, plan.vocab_size, plan.checkpoint_context) == (4096, 154880, 1048576)
    assert (plan.kda.heads, plan.kda.head_dim, plan.kda.conv_width, plan.kda.gate_lower_bound) == (64, 128, 4, -5)
    assert (plan.mla.heads, plan.mla.q_rank, plan.mla.kv_rank) == (64, 1536, 512)
    assert (plan.mla.cache_width, plan.mla.nope_dim, plan.mla.unrotated_dim, plan.mla.value_dim) == (512, 256, 0, 256)
    assert plan.mla.page_size == 1
    assert not plan.mla.output_gate
    assert (plan.experts.routed, plan.experts.top_k, plan.experts.shared, plan.experts.intermediate) == (288, 8, 1, 2048)
    assert plan.experts.dense_intermediate == 12288
    assert (plan.experts.activation, plan.experts.activation_parameters) == ("clamped_swiglu", (10,))
    assert (plan.experts.weight_format, plan.experts.scale_block, plan.experts.router_dtype) == ("fp8_e4m3", (128, 128), "float32")
    assert plan.experts.routed_scaling_factor == 2.5
    assert (plan.experts.scoring_function, plan.experts.topk_method, plan.experts.renormalize) == ("sigmoid", "noaux_tc", True)
    assert (plan.residual.kind, plan.residual.streams, plan.residual.sinkhorn_iterations, plan.residual.epsilon) == ("mhc", 4, 20, 1e-6)
    assert (plan.indexer.heads, plan.indexer.head_dim, plan.indexer.top_k, plan.indexer.pool_size) == (32, 128, 2048, 4)
    assert plan.indexer.compress and plan.indexer.always_select_tail


def test_glm53_dispatches_sparse_attention_and_mhc_for_both_sublayers():
    runtime = RecordingRuntime()
    port = Glm5NextForConditionalGeneration(config_for("glm_5_3"), runtime)
    caches, metadata = object(), object()
    assert port.forward(caches, metadata) == 91
    events = runtime.events
    assert events[:2] == [("embed", metadata), ("residual", "mhc")]
    assert sum(e[0] == "kda" for e in events) == 34
    assert sum(e[0] == "sparse_mla" for e in events) == 11
    assert not any(e[0] == "gated_mla" for e in events)
    assert [e[1] for e in events if e[0] == "dense"] == [0, 1, 2]
    assert sum(e[0] == "moe" for e in events) == 42
    for i in range(45):
        assert [(e[0], e[2]) for e in events if e[0] in ("prepare", "complete") and e[1] == i] == [
            ("prepare", "attention"), ("complete", "attention"), ("prepare", "mlp"), ("complete", "mlp")]
    assert all(e[2:] == (caches, metadata) for e in events if e[0] in ("kda", "sparse_mla"))
    assert events[-1] == ("head", 90, metadata)


def test_glm53_rejects_disagreeing_layer_types():
    config = config_for("glm_5_3")
    config["text_config"]["layer_types"][0] = "deepseek_sparse_attention"
    with pytest.raises(ValueError, match="disagrees"):
        build_plan(config)


def test_glm53_requires_mhc():
    config = config_for("glm_5_3")
    config["text_config"]["mhc"] = False
    with pytest.raises(ValueError, match="mHC"):
        build_plan(config)
