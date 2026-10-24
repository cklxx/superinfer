"""GLM-5.3-Flash topology and hybrid decoder port.

Source: zai-org/GLM-5.3-Flash config.json, transcribed in research-glm53 §1.
The kernel selections below follow docs/kernels.md's GLM rows, including the SM90 fallbacks.
MTP is recorded separately; this executor runs the 45-layer target, not its draft head.
"""

from __future__ import annotations

from superinfer.models.ports.plan import (
    Attention, ExpertConfig, IndexerConfig, KDAConfig, LayerPlan, MLAConfig, ModelPlan,
    ResidualConfig, layer_schedule, text_config,
)
from superinfer.models.ports.runtime import HybridPort, PortRuntime
from superinfer.models.registry import ModelFamily, resolve_family


def build_plan(hf_config: dict) -> ModelPlan:
    if resolve_family(hf_config).family != ModelFamily.GLM_5_3:
        raise ValueError("GLM-5.3 port requires Glm5NextForConditionalGeneration")
    text = text_config(hf_config)
    kda, _ = layer_schedule(text, one_based=False)
    types = text["layer_types"]
    expected = ["linear_attention" if i in kda else "deepseek_sparse_attention" for i in range(text["num_hidden_layers"])]
    if types != expected:
        raise ValueError("GLM layer_types disagrees with linear_attn_config")
    if text["mhc"] is not True:
        raise ValueError("GLM-5.3 requires mHC residual mixing")
    linear = text["linear_attn_config"]
    return ModelPlan(
        family=ModelFamily.GLM_5_3,
        layers=tuple(LayerPlan(i, Attention.KDA if i in kda else Attention.SPARSE_MLA,
                               i < text["first_k_dense_replace"], 0)
                     for i in range(text["num_hidden_layers"])),
        hidden_size=text["hidden_size"], vocab_size=text["vocab_size"],
        checkpoint_context=text["max_position_embeddings"], mtp_layers=text["num_nextn_predict_layers"],
        kda=KDAConfig(linear["num_heads"], linear["head_dim"], linear["short_conv_kernel_size"],
                      linear["gate_lower_bound"], linear.get("use_full_rank_gate")),
        mla=MLAConfig(text["num_attention_heads"], text["q_lora_rank"], text["kv_lora_rank"],
                      text["qk_nope_head_dim"], text["qk_rope_head_dim"], text["v_head_dim"], False, 1),
        experts=ExpertConfig(
            text["n_routed_experts"], text["num_experts_per_tok"], text["n_shared_experts"],
            text["moe_intermediate_size"], text["intermediate_size"], text["hidden_size"], False,
            "clamped_swiglu", (text["swiglu_limit"],), "fp8_e4m3", (128, 128),
            text["moe_router_dtype"], text["routed_scaling_factor"],
            text["scoring_func"], text["topk_method"], text["norm_topk_prob"],
        ),
        residual=ResidualConfig("mhc", text["hc_mult"], text["hc_sinkhorn_iters"], text["hc_eps"]),
        indexer=IndexerConfig(text["index_n_heads"], text["index_head_dim"], text["index_topk"],
                              text["index_kpool"], text["index_kpool_compress"], text["index_kpool_always_select_tail"]),
    )


class Glm5NextForConditionalGeneration(HybridPort):
    def __init__(self, hf_config: dict, runtime: PortRuntime) -> None:
        super().__init__(build_plan(hf_config), runtime)
