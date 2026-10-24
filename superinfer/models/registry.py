"""Model families the server knows how to serve, and the facts the server layer needs about each.

A `ModelSpec` is data only. The chat encoder, reasoning parser and tool-call parser are looked up
by the names stored here (see superinfer.models.chat and superinfer.models.parsers), so adding a
family touches this file plus one encoder and one parser module, never the HTTP layer.

Fields marked TODO(research) are filled from the research reports referenced in docs/kernels.md.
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

    SPARSE_MLA_SWA = "sparse_mla_swa"  # DeepSeek-V4.1: paged block KV + SWA window in the state cache
    HYBRID_LINEAR = "hybrid_linear"  # GLM-5.3: full-attention layers (paged KV) + linear-attention layers (recurrent state)
    KDA_ATTNRES = "kda_attnres"  # Kimi-K3: Kimi Delta Attention (recurrent state) + full layers, Attention Residuals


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
    total_params_b: float | None  # billions, from the owner's brief; None = unknown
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
        hf_architectures=(),  # TODO(research): config.json "architectures"
        engine_architecture=None,  # group E ports it
        attention=AttentionKind.HYBRID_LINEAR,
        state=StateKind.RECURRENT,
        max_context=1 << 20,  # "1M context" per the owner's brief; exact value TODO(research)
        total_params_b=321.0,
        active_params_b=18.0,
        prefix_tail_margin=0,  # TODO(research): depends on the linear-attention state snapshot cadence
        chat_encoder="glm_5_3",
        reasoning_parser="glm_5_3",
        tool_parser="glm_5_3",
        supports_images=False,  # TODO(research)
    ),
    ModelFamily.KIMI_K3: ModelSpec(
        family=ModelFamily.KIMI_K3,
        default_repo="MoonshotAI/Kimi-K3",
        hf_architectures=(),  # TODO(research)
        engine_architecture=None,  # group E ports it
        attention=AttentionKind.KDA_ATTNRES,
        state=StateKind.RECURRENT,
        max_context=None,  # TODO(research)
        total_params_b=2800.0,
        active_params_b=None,  # TODO(research)
        prefix_tail_margin=0,  # TODO(research)
        chat_encoder="kimi_k3",
        reasoning_parser="kimi_k3",
        tool_parser="kimi_k3",
        supports_images=False,  # TODO(research)
    ),
}


def resolve_family(hf_config: dict) -> ModelSpec:
    """Pick the spec whose `hf_architectures` contains config.json's first architecture.

    Raises ValueError naming the supported architectures when none matches.
    """
    raise NotImplementedError("group E")


def spec_for(family: ModelFamily) -> ModelSpec:
    return MODEL_SPECS[family]
