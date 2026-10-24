"""Model families the server knows how to serve, and the facts the server layer needs about each.

A `ModelSpec` is data only. The chat encoder, reasoning parser and tool-call parser are looked up
by the names stored here (see superinfer.models.chat and superinfer.models.parsers), so adding a
family touches this file plus one encoder and one parser module, never the HTTP layer.

Values come from docs/research/research-{glm53,kimi-k3}.md and docs/facts-models-h200.md. Fields
marked TODO(research) were not verifiable from a primary source in round 1.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass


class ModelFamily(enum.StrEnum):
    DEEPSEEK_V4_1 = "deepseek_v4_1"  # deepseek-ai/DeepSeek-V4.1-Flash, native in DeepInfer today
    GLM_5_3 = "glm_5_3"  # zai-org/GLM-5.3-Flash
    KIMI_K3 = "kimi_k3"  # MoonshotAI/Kimi-K3


class AttentionKind(enum.StrEnum):
    """Decides which per-sequence state the prefix cache must checkpoint besides paged KV blocks."""

    SPARSE_MLA_SWA = "sparse_mla_swa"  # DeepSeek-V4.1: sparse MLA, paged block KV + SWA window in the state cache
    KDA_SPARSE_MLA = "kda_sparse_mla"  # GLM-5.3: 34 KDA layers (recurrent state) + 11 NoPE DSA sparse-MLA layers (paged KV)
    KDA_MLA_ATTNRES = "kda_mla_attnres"  # Kimi-K3: 69 KDA layers + 24 gated NoPE MLA layers, Attention Residuals


class StateKind(enum.StrEnum):
    """What the non-paged per-sequence state is, and therefore when a prefix hit may reuse it."""

    SWA_WINDOW = "swa_window"  # recomputable from the last `window` tokens (SWA bounded replay)
    RECURRENT = "recurrent"  # only valid at the exact position it was snapshotted; not recomputable cheaply


@dataclass(frozen=True, slots=True)
class ModelSpec:
    family: ModelFamily
    default_repo: str  # Hugging Face repo id
    hf_architectures: tuple[str, ...]  # config.json "architectures" values that select this family
    engine_architecture: str | None  # key in deepinfer.model_executor.models._MODELS; None = not ported yet
    attention: AttentionKind
    state: StateKind
    max_context: int | None  # tokens; None = TODO(research)
    total_params_b: float | None  # billions; None = unknown
    active_params_b: float | None
    prefix_tail_margin: int  # tokens at the prompt tail that are never served from cache (replay window + spec backtrack)
    chat_encoder: str  # key in superinfer.models.chat.CHAT_ENCODERS
    reasoning_parser: str | None  # key in superinfer.models.parsers.REASONING_PARSERS
    tool_parser: str | None  # key in superinfer.models.parsers.TOOL_PARSERS
    supports_images: bool


MODEL_SPECS: dict[ModelFamily, ModelSpec] = {
    ModelFamily.DEEPSEEK_V4_1: ModelSpec(
        family=ModelFamily.DEEPSEEK_V4_1,
        default_repo="deepseek-ai/DeepSeek-V4.1-Flash-1017",
        hf_architectures=("DeepseekV41ForCausalLM",),
        engine_architecture="DeepseekV41ForCausalLM",
        attention=AttentionKind.SPARSE_MLA_SWA,
        state=StateKind.SWA_WINDOW,
        max_context=None,  # TODO(research)
        total_params_b=None,  # TODO(research)
        active_params_b=None,  # TODO(research)
        prefix_tail_margin=134,  # 128-token SWA replay window + 6 speculative backtrack (doc/inference_deployment_qa.md)
        chat_encoder="deepseek_v4_1",
        reasoning_parser="deepseek_v4_1",
        tool_parser="deepseek_v4_1",
        supports_images=True,  # DeepseekVLForCausalLM, examples/_prompts.py VL samples
    ),
    ModelFamily.GLM_5_3: ModelSpec(
        family=ModelFamily.GLM_5_3,
        default_repo="zai-org/GLM-5.3-Flash",
        hf_architectures=("Glm5NextForConditionalGeneration",),  # config.json, model_type glm5_next
        engine_architecture=None,  # group E ports it
        attention=AttentionKind.KDA_SPARSE_MLA,
        state=StateKind.RECURRENT,
        max_context=1048576,  # config.json max_position_embeddings
        total_params_b=320.0,  # README "320B / A18B"; the vLLM recipe says ~321B
        active_params_b=18.0,
        prefix_tail_margin=0,  # TODO(research): depends on the linear-attention state snapshot cadence
        chat_encoder="glm_5_3",
        reasoning_parser="glm_5_3",
        tool_parser="glm_5_3",
        supports_images=False,  # TODO(research)
    ),
    ModelFamily.KIMI_K3: ModelSpec(
        family=ModelFamily.KIMI_K3,
        default_repo="moonshotai/Kimi-K3",  # HF org is lowercase; GitHub MoonshotAI/Kimi-K3 holds no code
        hf_architectures=(),  # TODO(research): config.json "architectures" value not recorded in round 1
        engine_architecture=None,  # group E ports it
        attention=AttentionKind.KDA_MLA_ATTNRES,
        state=StateKind.RECURRENT,
        max_context=1048576,  # config.json max_position_embeddings; vLLM's verified H200 recipe caps at 32768
        total_params_b=2800.0,
        active_params_b=104.0,
        prefix_tail_margin=0,  # TODO(research)
        chat_encoder="kimi_k3",
        reasoning_parser="kimi_k3",
        tool_parser="kimi_k3",
        supports_images=True,  # MoonViT-V2 vision tower (vision_config in config.json)
    ),
}


def resolve_family(hf_config: dict) -> ModelSpec:
    """Pick the spec whose `hf_architectures` contains config.json's first architecture.

    Raises ValueError naming the supported architectures when none matches.
    """
    raise NotImplementedError("group E")


def spec_for(family: ModelFamily) -> ModelSpec:
    return MODEL_SPECS[family]
