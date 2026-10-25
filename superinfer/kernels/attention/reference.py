"""Numpy reference of V4.1 sparse MQA, the contract `sparse_attention` is tested against.

The semantics of `deepinfer...attention_backend._sparse_attention_selected` over the rows
`torch_sparse_prefill` gathers, computed in float64: an index is live when it is in `[0, kv.shape[0])` and,
with `lengths`, in the first `lengths[row]` columns. LSE is base e over the live scores, `-inf` for a row with
none (output 0). The sink is a zero-valued token: it scales the output by `sigmoid(lse - sink)` and does not
enter the returned LSE.
"""

from __future__ import annotations

import numpy as np


def sparse_attention_ref(
    query: np.ndarray,
    kv: np.ndarray,
    indices: np.ndarray,
    scale: float,
    sink: np.ndarray | None = None,
    lengths: np.ndarray | None = None,
    head_dim_v: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """query `[rows, heads, d]`, kv `[slots, 1, d]`, indices `[rows, topk]` -> (output `[rows, heads, d_v]`,
    lse `[rows, heads]`), both float64."""
    query, keys = np.asarray(query, np.float64), np.asarray(kv, np.float64)[:, 0]
    indices = np.asarray(indices, np.int64)
    valid = (indices >= 0) & (indices < keys.shape[0])
    if lengths is not None:
        valid &= np.arange(indices.shape[1])[None, :] < np.asarray(lengths)[:, None]
    selected = keys[np.clip(indices, 0, keys.shape[0] - 1)]  # [rows, topk, d]
    scores = np.einsum("qhd,qtd->qht", query, selected) * scale
    scores = np.where(valid[:, None, :], scores, -np.inf)
    peak = scores.max(axis=-1, keepdims=True)
    peak = np.where(np.isfinite(peak), peak, 0.0)
    mass = np.exp(scores - peak).sum(axis=-1)
    with np.errstate(divide="ignore"):
        lse = np.log(mass) + peak[..., 0]
    probabilities = np.exp(scores - peak) / np.where(mass > 0, mass, 1.0)[..., None]
    output = np.einsum("qht,qtd->qhd", probabilities, selected[..., :head_dim_v])
    if sink is not None:
        output = output / (1.0 + np.exp(np.asarray(sink, np.float64)[None, :] - lse))[..., None]
    return output, lse
