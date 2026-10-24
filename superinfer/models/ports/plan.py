"""CPU model topology and dimensions; sources are the config tables in docs/research/."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from superinfer.models.registry import ModelFamily


class Attention(StrEnum):
    KDA = "kda"
    SPARSE_MLA = "sparse_mla"
    GATED_MLA = "gated_mla"


@dataclass(frozen=True, slots=True)
class LayerPlan:
    index: int
    attention: Attention
    dense_mlp: bool
    residual_block: int


@dataclass(frozen=True, slots=True)
class KDAConfig:
    heads: int
    head_dim: int
    conv_width: int
    gate_lower_bound: float
    full_rank_gate: bool | None

    @property
    def state_elements(self) -> int:
        return self.heads * self.head_dim * self.head_dim

    @property
    def conv_state_elements(self) -> int:
        return 3 * self.conv_width * self.heads * self.head_dim


@dataclass(frozen=True, slots=True)
class MLAConfig:
    heads: int
    q_rank: int
    kv_rank: int
    nope_dim: int
    unrotated_dim: int
    value_dim: int
    output_gate: bool
    page_size: int

    @property
    def cache_width(self) -> int:
        return self.kv_rank + self.unrotated_dim


@dataclass(frozen=True, slots=True)
class ExpertConfig:
    routed: int
    top_k: int
    shared: int
    intermediate: int
    dense_intermediate: int
    latent_size: int
    latent_norm: bool
    activation: str
    activation_parameters: tuple[float, ...]
    weight_format: str
    scale_block: tuple[int, ...]
    router_dtype: str
    routed_scaling_factor: float
    scoring_function: str
    topk_method: str
    renormalize: bool


@dataclass(frozen=True, slots=True)
class ResidualConfig:
    kind: str
    streams: int = 1
    sinkhorn_iterations: int = 0
    epsilon: float = 0
    block_size: int = 0


@dataclass(frozen=True, slots=True)
class IndexerConfig:
    heads: int
    head_dim: int
    top_k: int
    pool_size: int
    compress: bool
    always_select_tail: bool


@dataclass(frozen=True, slots=True)
class ModelPlan:
    family: ModelFamily
    layers: tuple[LayerPlan, ...]
    hidden_size: int
    vocab_size: int
    checkpoint_context: int
    mtp_layers: int
    kda: KDAConfig
    mla: MLAConfig
    experts: ExpertConfig
    residual: ResidualConfig
    indexer: IndexerConfig | None = None

    @property
    def kda_layers(self) -> tuple[int, ...]:
        return tuple(layer.index for layer in self.layers if layer.attention == Attention.KDA)

    @property
    def mla_layers(self) -> tuple[int, ...]:
        return tuple(layer.index for layer in self.layers if layer.attention != Attention.KDA)

    @property
    def dense_layers(self) -> tuple[int, ...]:
        return tuple(layer.index for layer in self.layers if layer.dense_mlp)

    @property
    def residual_blocks(self) -> int:
        return max(layer.residual_block for layer in self.layers) + 1


def text_config(config: dict) -> dict:
    """Accept both the conditional-generation wrapper and a standalone text config."""
    text = config.get("text_config", config)
    if not isinstance(text, dict):
        raise ValueError("text_config must be an object")
    return text


def layer_schedule(text: dict, *, one_based: bool) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Validate a complete disjoint partition, including the checkpoint's index convention."""
    count = text["num_hidden_layers"]
    if type(count) is not int or count < 1:
        raise ValueError("num_hidden_layers must be a positive integer")
    linear = text["linear_attn_config"]
    start = 1 if one_based else 0
    groups = []
    for key in ("kda_layers", "full_attn_layers"):
        values = linear[key]
        if not isinstance(values, list) or any(type(i) is not int or not start <= i < count + start for i in values):
            raise ValueError(f"{key} must contain {'one' if one_based else 'zero'}-based layer indices")
        if len(set(values)) != len(values):
            raise ValueError(f"{key} contains duplicate layer indices")
        groups.append(set(i - start for i in values))
    kda, mla = groups
    if kda & mla or kda | mla != set(range(count)):
        raise ValueError("KDA and MLA layers must partition num_hidden_layers exactly")
    dense = text["first_k_dense_replace"]
    if type(dense) is not int or not 0 <= dense <= count:
        raise ValueError("first_k_dense_replace must be within num_hidden_layers")
    if text.get("mla_use_nope") is not True:
        raise ValueError("These ports require NoPE MLA; rotated draft models need a separate port")
    return tuple(sorted(kda)), tuple(sorted(mla))
