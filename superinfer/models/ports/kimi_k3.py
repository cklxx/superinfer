"""Kimi-K3 topology and hybrid decoder port.

Source: moonshotai/Kimi-K3 config.json and modeling_kimi_linear.py, recorded in
research-kimi-k3 §1. Checkpoint layer numbers are ONE-based, unlike GLM's. Dense describes
the first layer's MLP, so 69 KDA + 24 gated MLA is still 93 target layers, not 94.
"""

from __future__ import annotations

from superinfer.models.ports.plan import (
    Attention, ExpertConfig, KDAConfig, LayerPlan, MLAConfig, ModelPlan, ResidualConfig,
    layer_schedule, text_config,
)
from superinfer.models.ports.runtime import HybridPort, PortRuntime
from superinfer.models.registry import ModelFamily, resolve_family


def build_plan(hf_config: dict) -> ModelPlan:
    if resolve_family(hf_config).family != ModelFamily.KIMI_K3:
        raise ValueError("Kimi-K3 port requires KimiK3ForConditionalGeneration")
    text = text_config(hf_config)
    kda, _ = layer_schedule(text, one_based=True)
    block_size = text["attn_res_block_size"]
    if type(block_size) is not int or block_size < 1:
        raise ValueError("Kimi-K3 requires a positive attn_res_block_size")
    if text["hidden_act"] != "situ" or text["mla_use_output_gate"] is not True:
        raise ValueError("Kimi-K3 requires SiTU-GLU and gated MLA")
    linear = text["linear_attn_config"]
    if linear["use_full_rank_gate"] is not True:
        raise ValueError("Kimi-K3 requires a full-rank KDA gate")
    return ModelPlan(
        family=ModelFamily.KIMI_K3,
        layers=tuple(LayerPlan(i, Attention.KDA if i in kda else Attention.GATED_MLA,
                               i < text["first_k_dense_replace"], i // block_size)
                     for i in range(text["num_hidden_layers"])),
        hidden_size=text["hidden_size"], vocab_size=text["vocab_size"],
        checkpoint_context=text["max_position_embeddings"], mtp_layers=text["num_nextn_predict_layers"],
        kda=KDAConfig(linear["num_heads"], linear["head_dim"], linear["short_conv_kernel_size"],
                      linear["gate_lower_bound"], linear["use_full_rank_gate"]),
        mla=MLAConfig(text["num_attention_heads"], text["q_lora_rank"], text["kv_lora_rank"],
                      text["qk_nope_head_dim"], text["qk_rope_head_dim"], text["v_head_dim"], True, 64),
        experts=ExpertConfig(
            text["num_experts"], text["num_experts_per_token"], text["num_shared_experts"],
            text["moe_intermediate_size"], text["intermediate_size"], text["routed_expert_hidden_size"],
            text["latent_moe_use_norm"], "situ_glu",
            (text["activation_situ_beta"], text["activation_situ_linear_beta"]),
            "mxfp4_e2m1_e8m0", (32,), "float32", text["routed_scaling_factor"],
            text["moe_router_activation_func"], text["topk_method"], text["moe_renormalize"],
        ),
        residual=ResidualConfig("attn_res", block_size=block_size),
    )


class KimiK3ForConditionalGeneration(HybridPort):
    def __init__(self, hf_config: dict, runtime: PortRuntime) -> None:
        super().__init__(build_plan(hf_config), runtime)
