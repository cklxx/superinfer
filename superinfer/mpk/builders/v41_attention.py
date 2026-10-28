"""DSA sparse attention for DeepSeek-V4.1 decode on SM90, shaped for the MPK persistent kernel.

Two stages, each testable alone:

1. `index_topk`  — the DSA indexer: FP8 index Q against the paged FP8 index-K cache,
   `sum_h relu(q_h . k_t) * w_h` logits rounded to BF16, top-k per request, logical positions
   mapped to physical KV slots through the page table (-1 fills).
2. `attend_topk` — paged MLA decode over the gathered rows: one latent KV head (K = V), FP8 records
   with UE8M0 scales per 32 elements, optional sliding-window rows, optional per-head attention sink.

`_ref_index_topk` / `_ref_attend_topk` are the plain numpy references. The device path splits the same
work into the tiles a persistent kernel schedules (one index task per KV page, a top-k merge, split-KV
attention tasks, an LSE merge) and must equal the reference; on CPU those tiles run in numpy. No SM90
device task exists for them yet, so `executor="device"` raises and names the missing tasks.

The math follows the production SM90 fallbacks: `torch_candidate_mqa_logits`
(deepinfer/model_executor/models/v4_modules/index_attn.py:65) and `torch_sparse_decode` /
`_selected_cache_tokens` (deepinfer/model_executor/layers/attention_backend.py:89,43).
Candidate-block restriction (`candidate_source_layer_id`) is not modelled: every valid token is scored.

Every model dimension comes from the checkpoint config; see `V41AttentionShape.from_config`.
Array conventions: BF16 tensors are float32 arrays holding BF16-representable values; FP8 tensors are
uint8 arrays of E4M3FN codes.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# The V4.1 FP8 KV record: head_dim E4M3 bytes then one UE8M0 exponent byte per 32 elements
# (attention_backend.py `_selected_cache_tokens`). A cache-format constant, not a model shape.
KV_SCALE_GROUP = 32
FP8_E4M3_MAX = 448.0

# Persistent-kernel schedule choices (tile sizes), not model shapes.
ATTN_KV_TILE = 64  # gathered rows per split-KV attention task, unless MPK_ATTN_KV_TILE (attn_kv_tile)


def attn_kv_tile() -> int:
    """Gathered rows per split-KV attention task: ATTN_KV_TILE, or MPK_ATTN_KV_TILE=32 (T9), which doubles the splits
    and so the SMs a layer's attention spreads over (4070, 16 heads, cold L2: a split task 7.2 -> 5.0 us, the layer's
    split + merge 9.5 -> 7.9 us with the merge at 2 heads a task). Not bit-identical to 64: the partials re-tile, so
    the merge's sums reassociate (within ATTN-DEVICE-CHECK's bound)."""
    tile = int(os.environ.get("MPK_ATTN_KV_TILE", ATTN_KV_TILE))
    if tile not in (32, ATTN_KV_TILE):
        raise ValueError(f"MPK_ATTN_KV_TILE={tile}: 32 or {ATTN_KV_TILE}")
    return tile


SM90_TASKS = (
    "v41_sm90_index_logits_fp8",
    "v41_sm90_index_topk_merge",
    "v41_sm90_sparse_mla_split",
    "v41_sm90_sparse_mla_merge",
)


# ---------------------------------------------------------------------------------------------
# Shapes
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class V41AttentionShape:
    num_heads: int
    head_dim: int  # latent K = V width
    rope_dim: int
    index_n_heads: int
    index_head_dim: int
    index_topk: int
    window: int
    compress_ratios: tuple[int, ...]
    index_source_layer_ids: tuple[int, ...]
    # layers that compress their own KV (and project their own index-K); the others read the nearest one before
    # them (deepinfer/hugging_face/config.py:73-74: index-K sources default to the KV sources)
    kv_source_layer_ids: tuple[int, ...] = ()

    @classmethod
    def from_config(cls, cfg: dict) -> V41AttentionShape:
        text = cfg.get("text_config", cfg)
        return cls(
            num_heads=text["num_attention_heads"],
            head_dim=text["head_dim"],
            rope_dim=text["qk_rope_head_dim"],
            index_n_heads=text["index_n_heads"],
            index_head_dim=text["index_head_dim"],
            index_topk=text["index_topk"],
            window=text["sliding_window"],
            compress_ratios=tuple(text["compress_ratios"]),
            index_source_layer_ids=tuple(text["index_source_layer_ids"]),
            kv_source_layer_ids=tuple(text.get("kv_source_layer_ids") or text["index_source_layer_ids"]),
        )

    @classmethod
    def from_path(cls, path: str | Path) -> V41AttentionShape:
        return cls.from_config(json.loads(Path(path).read_text()))

    @property
    def softmax_scale(self) -> float:
        return self.head_dim**-0.5

    @property
    def kv_record_bytes(self) -> int:
        return self.head_dim + self.head_dim // KV_SCALE_GROUP

    def is_sparse(self, layer: int) -> bool:
        return self.compress_ratios[layer] > 0

    @staticmethod
    def _nearest(sources: tuple[int, ...], layer: int) -> int | None:
        before = [s for s in sources if s <= layer]
        return max(before) if before else None

    def index_layer(self, layer: int) -> int | None:
        """The layer whose top-k this sparse layer attends with: the nearest index source at or before it
        (deepinfer/hugging_face/config.py:72; attn.py `has_local_index = is_sparse and is_index_source`)."""
        return self._nearest(self.index_source_layer_ids, layer) if self.is_sparse(layer) else None

    def is_index_source(self, layer: int) -> bool:
        return self.is_sparse(layer) and self.index_layer(layer) == layer

    def kv_layer(self, layer: int) -> int | None:
        """The layer whose compressed KV cache and index-K cache this sparse layer reads."""
        return self._nearest(self.kv_source_layer_ids, layer) if self.is_sparse(layer) else None

    def is_kv_source(self, layer: int) -> bool:
        return self.is_sparse(layer) and self.kv_layer(layer) == layer

    def index_k_layer(self, layer: int) -> int | None:
        """The layer whose index-K cache this layer's indexer reads (the KV source of its index layer)."""
        source = self.index_layer(layer)
        return None if source is None else self.kv_layer(source)


# ---------------------------------------------------------------------------------------------
# Number formats
# ---------------------------------------------------------------------------------------------


def _e4m3_table() -> np.ndarray:
    codes = np.arange(256)
    sign = np.where(codes >> 7, -1.0, 1.0)
    exp = (codes >> 3) & 0xF
    man = codes & 0x7
    value = np.where(exp == 0, man / 8.0 * 2.0**-6, (1.0 + man / 8.0) * 2.0 ** (exp - 7.0))
    value = sign * value
    value[(exp == 0xF) & (man == 0x7)] = np.nan
    return value.astype(np.float32)


_E4M3 = _e4m3_table()
_E4M3_POS = _E4M3[:127].astype(np.float64)  # codes 0..126, increasing, 0 .. 448


def fp8_decode(codes: np.ndarray) -> np.ndarray:
    return _E4M3[np.asarray(codes, dtype=np.uint8)]


def fp8_encode(x: np.ndarray) -> np.ndarray:
    """Round to nearest E4M3FN (ties to even code), saturating at +-448."""
    x = np.asarray(x, dtype=np.float64)
    a = np.minimum(np.abs(x), FP8_E4M3_MAX)
    hi = np.clip(np.searchsorted(_E4M3_POS, a, side="left"), 1, 126)
    lo = hi - 1
    d_lo, d_hi = a - _E4M3_POS[lo], _E4M3_POS[hi] - a
    pick_lo = (d_lo < d_hi) | ((d_lo == d_hi) & (lo % 2 == 0))
    code = np.where(pick_lo, lo, hi)
    code = np.where(a == 0, 0, code)
    return (code | np.where(x < 0, 0x80, 0)).astype(np.uint8)


def bf16_round(x: np.ndarray) -> np.ndarray:
    """float32 -> nearest BF16 (ties to even), returned as float32."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return u.astype(np.uint32).view(np.float32)


def quantize_kv_records(latent: np.ndarray) -> np.ndarray:
    """[..., head_dim] float -> [..., head_dim + head_dim/32] uint8 V4.1 FP8/UE8M0-32 records."""
    latent = np.asarray(latent, dtype=np.float32)
    groups = latent.reshape(*latent.shape[:-1], -1, KV_SCALE_GROUP)
    amax = np.abs(groups).max(axis=-1)
    exponent = np.ceil(np.log2(np.maximum(amax, np.finfo(np.float32).tiny) / FP8_E4M3_MAX))
    exponent = np.clip(np.where(amax > 0, exponent, 0), -127, 127)
    codes = fp8_encode(groups / np.ldexp(1.0, exponent.astype(int))[..., None])
    return np.concatenate([codes.reshape(latent.shape), (exponent + 127).astype(np.uint8)], axis=-1)


def dequantize_kv_records(records: np.ndarray, head_dim: int) -> np.ndarray:
    values = fp8_decode(records[..., :head_dim])
    scales = np.ldexp(np.float32(1.0), records[..., head_dim:].astype(np.int32) - 127).astype(np.float32)
    return values * np.repeat(scales, KV_SCALE_GROUP, axis=-1)


def quantize_per_row(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """FP8 codes with one fp32 scale per row of the last axis (index-K tokens, index-Q heads)."""
    x = np.asarray(x, dtype=np.float32)
    amax = np.abs(x).max(axis=-1)
    scale = np.where(amax > 0, amax / FP8_E4M3_MAX, 1.0).astype(np.float32)
    return fp8_encode(x / scale[..., None]), scale


# ---------------------------------------------------------------------------------------------
# Stage 1: indexer
# ---------------------------------------------------------------------------------------------


def _index_logits(q: np.ndarray, weights: np.ndarray, keys: np.ndarray) -> np.ndarray:
    """BF16 `sum_h relu(q_h . k_t) * w_h`; q [H, D] and keys [T, D] dequantized fp32, fp64 accumulation."""
    dots = q.astype(np.float64) @ keys.astype(np.float64).T  # [H, T]
    logits = (np.maximum(dots, 0.0) * weights.astype(np.float64)[:, None]).sum(axis=0)
    return bf16_round(logits.astype(np.float32))


def _ordered_topk(scores: np.ndarray, positions: np.ndarray, topk: int) -> tuple[np.ndarray, np.ndarray]:
    """Highest score first, ties to the lower logical position."""
    order = np.lexsort((positions, -scores))[:topk]
    return positions[order], scores[order]


def _paged_index_k(k_index: tuple[np.ndarray, np.ndarray], pages: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    codes, scale = k_index
    return fp8_decode(codes[pages, offsets]) * scale[pages, offsets][:, None]


def _finish_index(
    logical: np.ndarray, scores: np.ndarray, row_pages: np.ndarray, page_size: int, topk: int
) -> tuple[np.ndarray, np.ndarray]:
    indices = np.full(topk, -1, dtype=np.int32)
    out_scores = np.full(topk, -np.inf, dtype=np.float32)
    n = logical.shape[0]
    indices[:n] = row_pages[logical // page_size] * page_size + logical % page_size
    out_scores[:n] = scores
    return indices, out_scores


def _ref_index_topk(
    q: np.ndarray,
    k_index: tuple[np.ndarray, np.ndarray],
    page_table: np.ndarray,
    topk: int,
    *,
    weights: np.ndarray,
    lengths: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Reference indexer over every valid token of each request at once."""
    page_size = k_index[0].shape[1]
    batch = q.shape[0]
    indices = np.full((batch, topk), -1, dtype=np.int32)
    scores = np.full((batch, topk), -np.inf, dtype=np.float32)
    for b in range(batch):
        logical = np.arange(int(lengths[b]))
        keys = _paged_index_k(k_index, page_table[b, logical // page_size], logical % page_size)
        logits = _index_logits(fp8_decode(q[b]), weights[b], keys)
        top, top_scores = _ordered_topk(logits, logical, topk)
        indices[b], scores[b] = _finish_index(top, top_scores, page_table[b], page_size, topk)
    return indices, scores


def index_topk(
    q: np.ndarray,
    k_index: tuple[np.ndarray, np.ndarray],
    page_table: np.ndarray,
    topk: int,
    *,
    weights: np.ndarray,
    lengths: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """DSA indexer as device tasks: one logits+local-top-k task per (request, KV page), then a merge.

    Args:
        q: [batch, index_n_heads, index_head_dim] uint8 E4M3 index query (RoPE applied).
        k_index: (codes [pages, page_size, index_head_dim] uint8, scale [pages, page_size] fp32).
        page_table: [batch, max_pages] int32, logical page -> physical page.
        topk: tokens kept per request (`index_topk`).
        weights: [batch, index_n_heads] fp32 head weights with the index-Q scales folded in.
        lengths: [batch] valid compressed tokens per request.

    Returns:
        indices: [batch, topk] int32 physical KV slots (page * page_size + offset), -1 past the valid count.
        scores: [batch, topk] BF16 logits of those slots, -inf past the valid count.
    """
    page_size = k_index[0].shape[1]
    batch = q.shape[0]
    indices = np.full((batch, topk), -1, dtype=np.int32)
    scores = np.full((batch, topk), -np.inf, dtype=np.float32)
    for b in range(batch):
        length = int(lengths[b])
        qb = fp8_decode(q[b])
        cand_pos, cand_scores = [], []
        for page in range(math.ceil(length / page_size)):  # task v41_sm90_index_logits_fp8
            logical = np.arange(page * page_size, min((page + 1) * page_size, length))
            keys = _paged_index_k(k_index, np.full(logical.shape, page_table[b, page]), logical % page_size)
            pos, sc = _ordered_topk(_index_logits(qb, weights[b], keys), logical, topk)
            cand_pos.append(pos)
            cand_scores.append(sc)
        if not cand_pos:
            continue
        top, top_scores = _ordered_topk(np.concatenate(cand_scores), np.concatenate(cand_pos), topk)  # task v41_sm90_index_topk_merge
        indices[b], scores[b] = _finish_index(top, top_scores, page_table[b], page_size, topk)
    return indices, scores


# ---------------------------------------------------------------------------------------------
# Stage 2: sparse MLA decode over the selected rows
# ---------------------------------------------------------------------------------------------


def _gather_rows(cache: np.ndarray, indices: np.ndarray, lengths: np.ndarray | None, head_dim: int) -> tuple[np.ndarray, np.ndarray]:
    """[B, W] physical slots -> dequantized rows [B, W, head_dim] and their validity."""
    slots = cache.shape[0] * cache.shape[1]
    valid = (indices >= 0) & (indices < slots)
    if lengths is not None:
        valid &= np.arange(indices.shape[1])[None, :] < np.asarray(lengths)[:, None]
    safe = np.clip(indices, 0, slots - 1)
    records = cache[safe // cache.shape[1], safe % cache.shape[1], 0]
    return dequantize_kv_records(records, head_dim), valid


def _selected(
    cache: np.ndarray,
    indices: np.ndarray,
    lengths: np.ndarray | None,
    extra_cache: np.ndarray | None,
    extra_indices: np.ndarray | None,
    extra_lengths: np.ndarray | None,
    head_dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    keys, valid = _gather_rows(cache, indices, lengths, head_dim)
    if extra_indices is not None:
        if extra_cache is None:
            raise ValueError("extra sparse indices require an extra KV cache")
        extra, extra_valid = _gather_rows(extra_cache, extra_indices, extra_lengths, head_dim)
        keys, valid = np.concatenate([keys, extra], axis=1), np.concatenate([valid, extra_valid], axis=1)
    return keys, valid


def _ref_attend_topk(
    q: np.ndarray,
    kv_cache: np.ndarray,
    indices: np.ndarray,
    *,
    softmax_scale: float,
    head_dim_v: int | None = None,
    attn_sink: np.ndarray | None = None,
    lengths: np.ndarray | None = None,
    extra_cache: np.ndarray | None = None,
    extra_indices: np.ndarray | None = None,
    extra_lengths: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Reference: one fp32 softmax over all selected rows. Returns (out fp32 [B, H, Dv], lse [B, H])."""
    head_dim = q.shape[-1]
    head_dim_v = head_dim_v or head_dim
    keys, valid = _selected(kv_cache, indices, lengths, extra_cache, extra_indices, extra_lengths, head_dim)
    scores = np.einsum("bhd,btd->bht", q.astype(np.float32), keys) * np.float32(softmax_scale)
    scores = np.where(valid[:, None, :], scores, -np.inf)
    peak = scores.max(axis=-1, keepdims=True)
    safe_peak = np.where(np.isfinite(peak), peak, 0.0)
    expd = np.exp(scores - safe_peak)
    total = expd.sum(axis=-1)
    with np.errstate(divide="ignore"):
        lse = np.log(total) + safe_peak[..., 0]
    denominator = np.logaddexp(lse, attn_sink.astype(np.float32)[None, :]) if attn_sink is not None else lse
    probs = np.nan_to_num(np.exp(scores - denominator[..., None]), nan=0.0)
    out = np.einsum("bht,btd->bhd", probs, keys[..., :head_dim_v]).astype(np.float32)
    return out, lse.astype(np.float32)


def _attend_tiles(
    q: np.ndarray,
    keys: np.ndarray,
    valid: np.ndarray,
    softmax_scale: float,
    head_dim_v: int,
    attn_sink: np.ndarray | None,
    kv_tile: int,
) -> tuple[np.ndarray, np.ndarray]:
    batch, heads = q.shape[:2]
    width = keys.shape[1]
    m_parts, l_parts, acc_parts = [], [], []
    for start in range(0, max(width, 1), kv_tile):  # task v41_sm90_sparse_mla_split
        k = keys[:, start : start + kv_tile]
        v = valid[:, start : start + kv_tile]
        s = np.einsum("bhd,btd->bht", q, k) * np.float32(softmax_scale)
        s = np.where(v[:, None, :], s, -np.inf)
        m = s.max(axis=-1) if s.shape[-1] else np.full((batch, heads), -np.inf, np.float32)
        safe_m = np.where(np.isfinite(m), m, 0.0)
        p = np.exp(s - safe_m[..., None])
        m_parts.append(m)
        l_parts.append(p.sum(axis=-1))
        acc_parts.append(np.einsum("bht,btd->bhd", p, k[..., :head_dim_v]))
    # task v41_sm90_sparse_mla_merge
    m_all = np.stack(m_parts)
    peak = m_all.max(axis=0)
    safe_peak = np.where(np.isfinite(peak), peak, 0.0)
    rescale = np.where(np.isfinite(m_all), np.exp(m_all - safe_peak), 0.0)
    total = (np.stack(l_parts) * rescale).sum(axis=0)
    acc = (np.stack(acc_parts) * rescale[..., None]).sum(axis=0)
    with np.errstate(divide="ignore"):
        lse = np.log(total) + safe_peak
    denominator = total + (np.exp(attn_sink.astype(np.float32)[None, :] - safe_peak) if attn_sink is not None else 0.0)
    out = np.where(total[..., None] > 0, acc / np.where(denominator > 0, denominator, 1.0)[..., None], 0.0)
    return bf16_round(out.astype(np.float32)), lse.astype(np.float32)


def attend_topk(
    q: np.ndarray,
    kv_cache: np.ndarray,
    indices: np.ndarray,
    *,
    softmax_scale: float,
    head_dim_v: int | None = None,
    attn_sink: np.ndarray | None = None,
    lengths: np.ndarray | None = None,
    extra_cache: np.ndarray | None = None,
    extra_indices: np.ndarray | None = None,
    extra_lengths: np.ndarray | None = None,
    kv_tile: int | None = None,
) -> np.ndarray:
    """Paged MLA decode over the selected rows as device split-KV tasks plus an LSE merge.

    Args:
        q: [batch, num_heads, head_dim] BF16 latent query (RoPE applied).
        kv_cache: [pages, page_size, 1, head_dim + head_dim/32] uint8 V4.1 FP8/UE8M0-32 records.
        indices: [batch, width] int32 physical slots into kv_cache; -1 is skipped.
        softmax_scale: logit scale (`head_dim ** -0.5` for V4.1).
        head_dim_v: value width, the leading part of each row (defaults to head_dim).
        attn_sink: [num_heads] fp32 sink logits, a zero-valued extra token per head.
        lengths: [batch] valid prefix of `indices` (None: all).
        extra_cache / extra_indices / extra_lengths: a second paged cache (the sliding window) attended jointly.

    Returns:
        [batch, num_heads, head_dim_v] BF16 output.
    """
    head_dim = q.shape[-1]
    keys, valid = _selected(kv_cache, indices, lengths, extra_cache, extra_indices, extra_lengths, head_dim)
    out, _ = _attend_tiles(q.astype(np.float32), keys, valid, softmax_scale, head_dim_v or head_dim, attn_sink, kv_tile or attn_kv_tile())
    return out


# ---------------------------------------------------------------------------------------------
# Entry point (the V41BUILD builder's `attention_impl`)
# ---------------------------------------------------------------------------------------------


def _device_tasks() -> None:
    """The compiled SM90 device tasks for this module; None until the task headers exist."""
    return None


# Bound only when the device tasks exist: the symbol the proposed sparse-MLA SM90 build capability
# checks for (docs/CHANGE-REQUESTS.md, V41INDEX), so importing this numpy module alone never declares it.
if _device_tasks() is not None:
    SM90_SPARSE_MLA_TASKS = _device_tasks()


def sparse_mla_decode(
    shape: V41AttentionShape,
    layer: int,
    q: np.ndarray,
    kv_cache: np.ndarray,
    page_table: np.ndarray,
    lengths: np.ndarray,
    *,
    index_q: np.ndarray | None = None,
    index_weights: np.ndarray | None = None,
    index_k: tuple[np.ndarray, np.ndarray] | None = None,
    window_cache: np.ndarray | None = None,
    window_indices: np.ndarray | None = None,
    window_lengths: np.ndarray | None = None,
    attn_sink: np.ndarray | None = None,
    executor: str = "cpu",
) -> np.ndarray:
    """One V4.1 decode attention layer: index top-k (sparse layers) then sparse MLA over top-k + window.

    `executor="cpu"` runs the device tile schedule in numpy; `"reference"` runs `_ref_*`;
    `"device"` needs the SM90 tasks in `SM90_TASKS`, which are not written yet.
    Signature and plan contract: docs/mpk-v41-run.md.
    """
    if executor == "device":
        if _device_tasks() is None:
            raise NotImplementedError(f"SM90 device tasks not built: {', '.join(SM90_TASKS)}")
    elif executor not in ("cpu", "reference"):
        raise ValueError(f"executor must be cpu, reference or device, got {executor!r}")
    reference = executor == "reference"
    indices = None
    if shape.is_sparse(layer):
        if index_q is None or index_weights is None or index_k is None:
            raise ValueError(
                f"layer {layer} is sparse (compress ratio {shape.compress_ratios[layer]}): index_q, index_weights, index_k required"
            )
        select = _ref_index_topk if reference else index_topk
        indices, _ = select(index_q, index_k, page_table, shape.index_topk, weights=index_weights, lengths=lengths)
    elif window_indices is None:
        raise ValueError(f"layer {layer} has no compressed KV: window_indices required")

    kwargs = dict(softmax_scale=shape.softmax_scale, head_dim_v=shape.head_dim, attn_sink=attn_sink)
    if indices is None:  # window-only layer
        main = (window_cache, window_indices, window_lengths)
        extra = (None, None, None)
    else:
        main = (kv_cache, indices, None)
        extra = (window_cache, window_indices, window_lengths)
    args = dict(lengths=main[2], extra_cache=extra[0], extra_indices=extra[1], extra_lengths=extra[2], **kwargs)
    if reference:
        out, _ = _ref_attend_topk(q, main[0], main[1], **args)
        return out
    return attend_topk(q, main[0], main[1], **args)


def plan_sparse_mla_decode(shape: V41AttentionShape, *, layer: int, batch: int, context_len: int, page_size: int) -> list[dict]:
    """The device tasks one decode step of `layer` emits, for the builder's GraphPlan. No device calls.

    Only an index source layer scores the index keys; a later sparse layer attends with its source's top-k
    (`index_layer`), so it plans no indexer ops of its own.
    """
    ops = []
    window = min(shape.window, context_len)
    width = window
    if shape.is_sparse(layer):
        ratio = shape.compress_ratios[layer]
        compressed = context_len // ratio
        pages = math.ceil(compressed / page_size)
        topk = min(shape.index_topk, compressed)
        width += topk
    if shape.is_index_source(layer):
        ops.append(
            dict(
                op="index_logits",
                kernel=SM90_TASKS[0],
                grid=(batch, pages),
                shapes=dict(
                    q=(batch, shape.index_n_heads, shape.index_head_dim),
                    weights=(batch, shape.index_n_heads),
                    k=(pages, page_size, shape.index_head_dim),
                    k_scale=(pages, page_size),
                    out=(batch, compressed),
                ),
                dtype="fp4_e2m1->bf16",
                index_k_layer=shape.index_k_layer(layer),
                read_bytes=batch * compressed * (shape.index_head_dim // 2 + shape.index_head_dim // 32),
            )
        )
        ops.append(
            dict(
                op="index_topk",
                kernel=SM90_TASKS[1],
                grid=(batch,),
                shapes=dict(candidates=(batch, pages * min(shape.index_topk, page_size)), out=(batch, topk)),
                dtype="bf16->int32",
                read_bytes=batch * pages * min(shape.index_topk, page_size) * 6,
            )
        )
    splits = math.ceil(width / attn_kv_tile())
    # equal shares: v41_sparse_mla_split asserts rows % splits == 0, which window + top-k alone meets only by
    # chance below index_topk candidates (990 + 32: 128 + 511 = 639 rows over 10 splits). The rows past
    # window + top-k are padding window rows, invalid (the gather's sliding window ends before them)
    width = splits * math.ceil(width / splits)
    ops.append(
        dict(
            op="attend_split",
            kernel=SM90_TASKS[2],
            grid=(batch, splits),
            shapes=dict(
                q=(batch, shape.num_heads, shape.head_dim),
                rows=(batch, width, shape.head_dim),
                partial=(batch, splits, shape.num_heads, shape.head_dim),
            ),
            dtype="bf16 q x fp8 kv -> fp32 partials",
            read_bytes=batch * width * shape.kv_record_bytes,
        )
    )
    ops.append(
        dict(
            op="attend_merge",
            kernel=SM90_TASKS[3],
            grid=(batch,),
            shapes=dict(partial=(batch, splits, shape.num_heads, shape.head_dim), out=(batch, shape.num_heads, shape.head_dim)),
            dtype="fp32->bf16",
            read_bytes=batch * splits * shape.num_heads * (shape.head_dim + 2) * 4,
        )
    )
    return ops


sparse_mla_decode.plan = plan_sparse_mla_decode  # type: ignore[attr-defined]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--context-len", type=int, required=True)
    parser.add_argument("--page-size", type=int, required=True)
    args = parser.parse_args()
    shape = V41AttentionShape.from_path(args.config)
    for op in plan_sparse_mla_decode(shape, layer=args.layer, batch=args.batch, context_len=args.context_len, page_size=args.page_size):
        print(json.dumps(op))


if __name__ == "__main__":
    main()
