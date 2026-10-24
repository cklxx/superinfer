"""Kernel-harness shapes derived from a checkpoint `config.json`, with the config key behind each number.

Pure and torch-free. Every derived dimension carries the expression it came from so a JSON line can be
traced back to the checkpoint without reading this file. The formulas follow the DeepInfer V4.1 layer
definitions (`deepinfer/model_executor/models/v4_modules/attn.py`, `mla_attn.py`, `mlp.py`).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

GEMM_M = (1, 8, 32, 128, 512)
LOW_M = (1, 2, 4, 8, 16)
ATTENTION_BATCH = (1, 32)
ATTENTION_CONTEXT = (8192, 131072)
ATTENTION_CONTEXT_CPU = (1024,)
INDEXER_BATCH = (1, 32)
INDEXER_CONTEXT = (8192,)


@dataclass(frozen=True, slots=True)
class Dim:
    value: int
    source: str  # config expression, e.g. "num_attention_heads*head_dim"


@dataclass(frozen=True, slots=True)
class GemmShape:
    """One `y[M, N] = x[M, K] @ w[N, K]^T` projection."""

    name: str
    kind: str  # dense | expert
    n: Dim
    k: Dim

    def as_json(self) -> dict[str, Any]:
        return {"name": self.name, "gemm_kind": self.kind, "n": self.n.value, "k": self.k.value,
                "n_from": self.n.source, "k_from": self.k.source}


@dataclass(frozen=True, slots=True)
class AttentionShape:
    """V4.1 sparse MQA decode: one shared KV head, `heads` query heads, `topk` selected tokens."""

    heads: Dim
    head_dim: Dim
    kv_heads: Dim
    topk: Dim
    softmax_scale_from: str = "head_dim**-0.5"

    def as_json(self) -> dict[str, Any]:
        return {k: (asdict(v) if isinstance(v, Dim) else v) for k, v in
                (("heads", self.heads), ("head_dim", self.head_dim), ("kv_heads", self.kv_heads),
                 ("topk", self.topk), ("softmax_scale", self.softmax_scale_from))}


@dataclass(frozen=True, slots=True)
class IndexerShape:
    heads: Dim
    head_dim: Dim
    topk: Dim

    def as_json(self) -> dict[str, Any]:
        return {"heads": asdict(self.heads), "head_dim": asdict(self.head_dim), "topk": asdict(self.topk)}


def load_config(model_dir: str | Path) -> dict[str, Any]:
    """The text config of a checkpoint directory (multimodal configs nest it under `text_config`)."""
    path = Path(model_dir) / "config.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; --model must be a checkpoint directory with config.json")
    config = json.loads(path.read_text())
    return text_config(config)


def text_config(config: Mapping[str, Any]) -> dict[str, Any]:
    return dict(config.get("text_config", config))


def _get(cfg: Mapping[str, Any], key: str) -> int:
    if key not in cfg or cfg[key] is None:
        raise KeyError(f"config.json lacks {key!r}; the kernel harness derives shapes only from real config keys")
    return int(cfg[key])


def _dim(cfg: Mapping[str, Any], *keys: str, op: str = "*", factor: int = 1) -> Dim:
    values = [_get(cfg, key) for key in keys]
    if op == "*":
        value = factor
        for v in values:
            value *= v
    else:
        value = sum(values) * factor
    source = op.join(keys)
    if factor != 1:
        source = f"{factor}*({source})" if len(keys) > 1 else f"{factor}*{source}"
    return Dim(value, source)


def gemm_shapes(cfg: Mapping[str, Any]) -> tuple[GemmShape, ...]:
    """The FP8 projections of one V4.1 decoder layer (M1).

    `q_b_proj` is the index-source layer variant, which merges the indexer's `q_B` into the main `Wq.B`
    (`attn.py` `_init_q_projections`). The absorbed `Wv` einsum is BF16 on SM90, so it is in M7, not here.
    """
    hidden = Dim(_get(cfg, "hidden_size"), "hidden_size")
    q_b_n = (_get(cfg, "num_attention_heads") * _get(cfg, "head_dim")
             + _get(cfg, "index_n_heads") * _get(cfg, "index_head_dim"))
    shared = _get(cfg, "n_shared_experts")
    return (
        GemmShape("attn.q_a_kv_swa_proj", "dense", _dim(cfg, "q_lora_rank", "head_dim", op="+"), hidden),
        GemmShape("attn.q_b_proj", "dense", Dim(q_b_n, "num_attention_heads*head_dim+index_n_heads*index_head_dim"),
                  Dim(_get(cfg, "q_lora_rank"), "q_lora_rank")),
        GemmShape("attn.out_proj", "dense", hidden, _dim(cfg, "o_groups", "o_lora_rank")),
        GemmShape("shared_expert.w13", "dense",
                  Dim(2 * shared * _get(cfg, "moe_intermediate_size"), "2*n_shared_experts*moe_intermediate_size"), hidden),
        GemmShape("shared_expert.w2", "dense", hidden,
                  Dim(shared * _get(cfg, "moe_intermediate_size"), "n_shared_experts*moe_intermediate_size")),
        GemmShape("routed_expert.w13", "expert", _dim(cfg, "moe_intermediate_size", factor=2), hidden),
        GemmShape("routed_expert.w2", "expert", hidden, Dim(_get(cfg, "moe_intermediate_size"), "moe_intermediate_size")),
    )


def low_m_shapes(cfg: Mapping[str, Any]) -> tuple[GemmShape, ...]:
    """Dense projections run at decode batch sizes (M7): the M1 dense set plus the BF16 gate and Wv group."""
    heads, groups = _get(cfg, "num_attention_heads"), _get(cfg, "o_groups")
    if heads % groups:
        raise ValueError(f"num_attention_heads={heads} is not divisible by o_groups={groups}")
    hidden = Dim(_get(cfg, "hidden_size"), "hidden_size")
    return (
        *(shape for shape in gemm_shapes(cfg) if shape.kind == "dense"),
        GemmShape("moe.gate", "dense", Dim(_get(cfg, "n_routed_experts"), "n_routed_experts"), hidden),
        GemmShape("attn.wv_group", "dense", Dim(_get(cfg, "o_lora_rank"), "o_lora_rank"),
                  Dim(heads // groups * _get(cfg, "head_dim"), "num_attention_heads/o_groups*head_dim")),
    )


def attention_shape(cfg: Mapping[str, Any]) -> AttentionShape:
    return AttentionShape(
        heads=Dim(_get(cfg, "num_attention_heads"), "num_attention_heads"),
        head_dim=Dim(_get(cfg, "head_dim"), "head_dim"),
        kv_heads=Dim(_get(cfg, "num_key_value_heads"), "num_key_value_heads"),
        topk=Dim(_get(cfg, "index_topk"), "index_topk"),
    )


def indexer_shape(cfg: Mapping[str, Any]) -> IndexerShape:
    return IndexerShape(
        heads=Dim(_get(cfg, "index_n_heads"), "index_n_heads"),
        head_dim=Dim(_get(cfg, "index_head_dim"), "index_head_dim"),
        topk=Dim(_get(cfg, "index_topk"), "index_topk"),
    )
