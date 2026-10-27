"""DeepSeek-V4.1 RoPE per layer, from `plan.derived`: which theta and variant a layer rotates at, and its frequencies.

DeepInfer (hugging_face/config.py `_win_spec`, `_compress_spec`; layers/rotary_embedding.py): a window-only layer
rotates at rope_theta with base RoPE (the gpt-level rope_variant "base"); a compressed layer, its compressor and
its indexer at compress_rope_theta, YaRN when the config has rope_scaling (mscale False: unit magnitude).

    why, kind = rope_kind(plan, layer)            # (None, "window" | "compressed") or (one-line reason, "")
    inv_freq = rope_inv_freq(torch, plan.derived, kind, dtype)   # [qk_rope_head_dim / 2], in `dtype` throughout

Every adapter reads its tables from here, so the CPU runtime and the device rotate at the same frequencies.
Importing this module imports no torch; the caller passes it in.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

KINDS = ("window", "compressed")


def rope_kind(plan: Any, layer: int | None) -> tuple[str | None, str]:
    """(None, kind) for `layer`, or (why the plan cannot give its RoPE, ""). A main layer with compress_ratios[layer]
    > 0 is compressed, every op of it (SWA store, attention, inverse RoPE, compressor, indexer); an MTP layer is
    not: DeepInfer's rule (hugging_face/config.py `_compress_spec`) and `weights.rope_layer`'s, which builds the
    device tables. A plan without compress_ratios falls back to the layer having a kv_compress op."""
    ratios = plan.derived.get("compress_ratios", (None, ""))[0]
    if ratios is not None:
        layers = plan.derived["num_hidden_layers"][0]
        compressed = layer is not None and layer < layers and ratios[layer] > 0
    else:
        compressed = any(op.name == "kv_compress" and op.layer == layer for op in plan.ops)
    theta = "compress_rope_theta" if compressed else "rope_theta"
    if theta not in plan.derived:
        return f"the plan carries no {theta} for layer {layer}'s RoPE table (config.json lacks it)", ""
    return None, "compressed" if compressed else "window"


def rope_inv_freq(torch: Any, derived: Mapping[str, tuple[Any, str]], kind: str, dtype: Any) -> Any:
    """Per-pair rotation frequencies of `kind`, computed in `dtype` as DeepInfer computes them in fp32."""
    if kind not in KINDS:
        raise ValueError(f"RoPE kind {kind!r}; expected one of {KINDS}")
    dim = derived["qk_rope_head_dim"][0]
    base = derived["compress_rope_theta" if kind == "compressed" else "rope_theta"][0]
    inv_freq = 1.0 / base ** (torch.arange(0, dim, 2, dtype=dtype) / dim)
    if kind == "compressed" and "rope_yarn_factor" in derived:
        factor = derived["rope_yarn_factor"][0]
        original = derived["rope_yarn_original_max_position_embeddings"][0]

        def correction(rotations: float) -> float:
            return dim * math.log(original / (rotations * 2 * math.pi)) / (2 * math.log(base))

        low = max(math.floor(correction(derived["rope_yarn_beta_fast"][0])), 0)
        high = min(math.ceil(correction(derived["rope_yarn_beta_slow"][0])), dim - 1)
        if low == high:
            high += 0.001
        mask = 1 - ((torch.arange(dim // 2, dtype=dtype) - low) / (high - low)).clamp(0, 1)
        inv_freq = inv_freq / factor * (1 - mask) + inv_freq * mask
    return inv_freq
