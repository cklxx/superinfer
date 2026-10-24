from __future__ import annotations

import pytest

from superinfer.models.ports.kimi_k3 import KimiK3ForConditionalGeneration, build_plan
from superinfer.models.ports.plan import Attention
from tests.server.models.helpers import RecordingRuntime, config_for


def test_kimi_release_layer_plan_counts_dense_mlp_separately():
    plan = build_plan(config_for("kimi_k3"))
    assert len(plan.layers) == 93
    assert len(plan.kda_layers) == 69
    assert plan.mla_layers == (3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63, 67, 71, 75, 79, 83, 87, 91, 92)
    assert plan.dense_layers == (0,)  # not a 94th attention layer
    assert plan.layers[0].attention == Attention.KDA
    assert [layer.attention for layer in plan.layers[-2:]] == [Attention.GATED_MLA, Attention.GATED_MLA]
    assert plan.mtp_layers == 0
    assert plan.residual_blocks == 8
    assert [plan.layers[i].residual_block for i in (0, 11, 12, 83, 84, 92)] == [0, 0, 1, 6, 7, 7]


def test_kimi_geometry_and_quantization_are_not_deepseek_defaults():
    plan = build_plan(config_for("kimi_k3"))
    assert (plan.hidden_size, plan.vocab_size, plan.checkpoint_context) == (7168, 163840, 1048576)
    assert (plan.kda.heads, plan.kda.head_dim, plan.kda.conv_width, plan.kda.gate_lower_bound) == (96, 128, 4, -5)
    assert plan.kda.full_rank_gate
    assert (plan.mla.heads, plan.mla.q_rank, plan.mla.kv_rank) == (96, 1536, 512)
    assert (plan.mla.cache_width, plan.mla.nope_dim, plan.mla.unrotated_dim, plan.mla.value_dim) == (576, 128, 64, 128)
    assert plan.mla.output_gate and plan.mla.page_size == 64
    assert (plan.experts.routed, plan.experts.top_k, plan.experts.shared) == (896, 16, 2)
    assert (plan.experts.latent_size, plan.experts.intermediate, plan.experts.dense_intermediate) == (3584, 3072, 33792)
    assert plan.experts.latent_norm
    assert (plan.experts.activation, plan.experts.activation_parameters) == ("situ_glu", (4, 25))
    assert (plan.experts.weight_format, plan.experts.scale_block, plan.experts.router_dtype) == ("mxfp4_e2m1_e8m0", (32,), "float32")
    assert plan.experts.routed_scaling_factor == 1
    assert (plan.experts.scoring_function, plan.experts.topk_method, plan.experts.renormalize) == ("sigmoid", "noaux_tc", True)
    assert (plan.residual.kind, plan.residual.block_size) == ("attn_res", 12)
    # 24 * 576 latent elements * 2 bytes, independently of the recurrent KDA state.
    assert len(plan.mla_layers) * plan.mla.cache_width * 2 == 27648
    assert len(plan.kda_layers) * plan.kda.state_elements * 2 == 207 * 1024**2
    assert len(plan.kda_layers) * plan.kda.conv_state_elements * 2 == 20348928


def test_kimi_dispatches_gated_mla_and_186_attnres_sublayers():
    runtime = RecordingRuntime()
    port = KimiK3ForConditionalGeneration(config_for("kimi_k3"), runtime)
    caches, metadata = object(), object()
    assert port.forward(caches, metadata, hidden_states=0) == 186
    events = runtime.events
    assert events[0] == ("residual", "attn_res")  # provided embeddings are respected
    assert not any(e[0] == "embed" for e in events)
    assert sum(e[0] == "kda" for e in events) == 69
    assert sum(e[0] == "gated_mla" for e in events) == 24
    assert not any(e[0] == "sparse_mla" for e in events)
    assert [e[1] for e in events if e[0] == "dense"] == [0]
    assert sum(e[0] == "moe" for e in events) == 92
    assert sum(e[0] == "prepare" for e in events) == 186
    assert sum(e[0] == "complete" for e in events) == 186
    assert all(e[2:] == (caches, metadata) for e in events if e[0] in ("kda", "gated_mla"))
    # A subsequent request starts a fresh depth-residual computation.
    assert port.forward(object(), object(), hidden_states=0) == 186


@pytest.mark.parametrize("key,value", [("hidden_act", "silu"), ("mla_use_output_gate", False), ("attn_res_block_size", 0)])
def test_kimi_rejects_incorrect_model_semantics(key, value):
    config = config_for("kimi_k3")
    config["text_config"][key] = value
    with pytest.raises(ValueError):
        build_plan(config)
