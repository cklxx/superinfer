"""Shared inputs for the V4.1 sparse attention tests: shapes from the checkpoint config, data from a seeded RNG."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from third_party.mirage_mpk.builders import v41_attention as v41

CONFIG = Path(__file__).resolve().parents[1] / "server/models/checkpoints/deepseek_v4_1/config.json"
SHAPE = v41.V41AttentionShape.from_path(CONFIG)

# Brief thresholds (docs/brief-v41-index.md).
INDEX_OVERLAP_MIN = 0.95  # FP8 index top-k vs a BF16 reference, context 8K
INDEX_OVERLAP_CONTEXT = 8192
ATTN_MAX_ABS_ERR = 1e-2  # sparse MLA output vs dense fp32 over the same FP8 KV


@dataclass
class IndexCase:
    q: np.ndarray  # fp32 index query [B, Hi, Di]
    k: np.ndarray  # fp32 index keys, physical order [pages * page_size, Di]
    weights: np.ndarray  # [B, Hi]
    q_codes: np.ndarray
    q_scale: np.ndarray
    k_index: tuple[np.ndarray, np.ndarray]
    page_table: np.ndarray
    lengths: np.ndarray
    page_size: int

    @property
    def folded_weights(self) -> np.ndarray:
        return self.weights * self.q_scale

    def physical(self, b: int, logical: np.ndarray) -> np.ndarray:
        return self.page_table[b, logical // self.page_size] * self.page_size + logical % self.page_size


def index_case(rng: np.random.Generator, lengths: list[int], page_size: int) -> IndexCase:
    batch = len(lengths)
    heads, dim = SHAPE.index_n_heads, SHAPE.index_head_dim
    max_pages = max(1, -(-max(lengths) // page_size))
    pages = batch * max_pages + 3  # spare pages so the table is not the identity
    q = rng.standard_normal((batch, heads, dim)).astype(np.float32)
    k = rng.standard_normal((pages * page_size, dim)).astype(np.float32)
    weights = (rng.standard_normal((batch, heads)) * heads**-0.5).astype(np.float32)
    q_codes, q_scale = v41.quantize_per_row(q)
    k_codes, k_scale = v41.quantize_per_row(k)
    page_table = rng.permutation(pages)[: batch * max_pages].reshape(batch, max_pages).astype(np.int32)
    return IndexCase(
        q,
        k,
        weights,
        q_codes,
        q_scale,
        (k_codes.reshape(pages, page_size, dim), k_scale.reshape(pages, page_size)),
        page_table,
        np.asarray(lengths),
        page_size,
    )


@dataclass
class AttnCase:
    q: np.ndarray  # BF16 [B, H, D]
    cache: np.ndarray  # uint8 records [pages, page_size, 1, record]
    indices: np.ndarray  # [B, topk] unique physical slots, -1 holes
    window_cache: np.ndarray
    window_indices: np.ndarray  # [B, window]
    window_lengths: np.ndarray
    sink: np.ndarray


def attn_case(rng: np.random.Generator, batch: int, slots: int, page_size: int, holes: int = 0) -> AttnCase:
    heads, dim = SHAPE.num_heads, SHAPE.head_dim
    topk, window = SHAPE.index_topk, SHAPE.window
    q = v41.bf16_round(rng.standard_normal((batch, heads, dim)).astype(np.float32))
    pages = -(-slots // page_size)
    cache = v41.quantize_kv_records(rng.standard_normal((pages, page_size, 1, dim)).astype(np.float32))
    indices = np.stack([rng.permutation(pages * page_size)[:topk] for _ in range(batch)]).astype(np.int32)
    if holes:
        indices[:, -holes:] = -1
    window_pages = -(-batch * window // page_size)
    window_cache = v41.quantize_kv_records(rng.standard_normal((window_pages, page_size, 1, dim)).astype(np.float32))
    window_indices = np.arange(batch * window, dtype=np.int32).reshape(batch, window)
    window_lengths = rng.integers(1, window + 1, size=batch)
    sink = rng.standard_normal(heads).astype(np.float32)
    return AttnCase(q, cache, indices, window_cache, window_indices, window_lengths, sink)


def dense_fp32_attention(case: AttnCase, *, sink: bool, window: bool) -> np.ndarray:
    """Softmax over every row of both caches in fp32, masking the rows the case does not select."""
    dim = SHAPE.head_dim
    rows = [v41.dequantize_kv_records(case.cache.reshape(-1, case.cache.shape[-1]), dim)]
    if window:
        rows.append(v41.dequantize_kv_records(case.window_cache.reshape(-1, case.window_cache.shape[-1]), dim))
    keys = np.concatenate(rows)
    main_slots = rows[0].shape[0]
    out = np.zeros(case.q.shape, dtype=np.float32)
    for b in range(case.q.shape[0]):
        mask = np.zeros(keys.shape[0], dtype=bool)
        mask[case.indices[b][case.indices[b] >= 0]] = True
        if window:
            mask[main_slots + case.window_indices[b, : case.window_lengths[b]]] = True
        scores = (case.q[b] @ keys.T) * np.float32(SHAPE.softmax_scale)
        scores = np.where(mask[None, :], scores, -np.inf)
        if sink:
            scores = np.concatenate([scores, case.sink[:, None]], axis=1)
        p = np.exp(scores - scores.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        out[b] = p[:, : keys.shape[0]] @ keys
    return out
