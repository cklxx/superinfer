"""V4.1 sparse attention references (`_ref_index_topk`, `_ref_attend_topk`) on CPU, numpy only.

Thresholds (docs/brief-v41-index.md): index top-k overlap >= 0.95 against a BF16 reference at context 8K;
attention max_abs_err <= 1e-2 against dense fp32 over the same FP8 KV.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from tests.mpk._v41_attention_data import (
    ATTN_MAX_ABS_ERR,
    CONFIG,
    INDEX_OVERLAP_CONTEXT,
    INDEX_OVERLAP_MIN,
    SHAPE,
    attn_case,
    dense_fp32_attention,
    index_case,
)
from third_party.mirage_mpk.builders import v41_attention as v41


def test_shape_reads_the_checkpoint_config() -> None:
    text = json.loads(CONFIG.read_text())["text_config"]
    assert SHAPE.num_heads == text["num_attention_heads"]
    assert SHAPE.head_dim == text["head_dim"]
    assert SHAPE.index_n_heads == text["index_n_heads"]
    assert SHAPE.index_head_dim == text["index_head_dim"]
    assert SHAPE.index_topk == text["index_topk"]
    assert SHAPE.window == text["sliding_window"]
    assert SHAPE.softmax_scale == text["head_dim"] ** -0.5
    assert [SHAPE.is_sparse(i) for i in range(len(text["compress_ratios"]))] == [r > 0 for r in text["compress_ratios"]]
    for source in text["index_source_layer_ids"]:
        assert SHAPE.index_k_layer(source) == source


def test_fp8_codes_round_trip_and_round_to_nearest() -> None:
    finite = np.array([c for c in range(256) if c not in (0x7F, 0xFF, 0x80)], dtype=np.uint8)
    assert (v41.fp8_encode(v41.fp8_decode(finite)) == finite).all()
    x = np.random.default_rng(0).standard_normal(10_000).astype(np.float32) * 50
    decoded = v41.fp8_decode(v41.fp8_encode(x))
    positive = np.sort(v41.fp8_decode(np.arange(127, dtype=np.uint8)))
    gaps = np.diff(positive)
    nearest_gap = gaps[np.clip(np.searchsorted(positive, np.abs(x)) - 1, 0, gaps.size - 1)]
    assert (np.abs(decoded - x) <= nearest_gap / 2 + 1e-6).all()
    assert v41.fp8_decode(v41.fp8_encode(np.array([1e6, -1e6]))).tolist() == [v41.FP8_E4M3_MAX, -v41.FP8_E4M3_MAX]


def test_bf16_round_is_nearest_even() -> None:
    x = np.random.default_rng(1).standard_normal(10_000).astype(np.float32)
    r = v41.bf16_round(x)
    assert (r.view(np.uint32) & 0xFFFF == 0).all()
    assert (np.abs(r - x) <= np.abs(x) * 2.0**-8).all()
    assert v41.bf16_round(np.array([1 + 2.0**-8], dtype=np.float32))[0] == 1.0  # tie to even


def test_kv_records_dequantize_within_one_fp8_step() -> None:
    latent = np.random.default_rng(2).standard_normal((16, SHAPE.head_dim)).astype(np.float32) * 3
    records = v41.quantize_kv_records(latent)
    assert records.shape == (16, SHAPE.kv_record_bytes) and records.dtype == np.uint8
    back = v41.dequantize_kv_records(records, SHAPE.head_dim)
    group_max = np.abs(latent.reshape(16, -1, v41.KV_SCALE_GROUP)).max(-1)
    bound = np.repeat(group_max, v41.KV_SCALE_GROUP, axis=-1) * 2.0**-3  # E4M3 half-step after a <= 2x pow2 scale
    assert (np.abs(back - latent) <= bound).all()


@pytest.mark.parametrize("lengths", [[300, 77], [SHAPE.index_topk // 2, 0]])
def test_ref_index_topk_matches_brute_force(lengths: list[int]) -> None:
    page_size = 64
    case = index_case(np.random.default_rng(3), lengths, page_size)
    topk = SHAPE.index_topk
    indices, scores = v41._ref_index_topk(
        case.q_codes, case.k_index, case.page_table, topk, weights=case.folded_weights, lengths=case.lengths
    )
    assert indices.shape == scores.shape == (len(lengths), topk)
    keys = v41.fp8_decode(case.k_index[0]).reshape(-1, SHAPE.index_head_dim) * case.k_index[1].reshape(-1, 1)
    for b, length in enumerate(lengths):
        logical = np.arange(length)
        q = v41.fp8_decode(case.q_codes[b]).astype(np.float64)
        dots = q @ keys[case.physical(b, logical)].astype(np.float64).T
        logits = v41.bf16_round((np.maximum(dots, 0) * case.folded_weights[b, :, None]).sum(0).astype(np.float32))
        order = np.lexsort((logical, -logits))[:topk]
        n = min(topk, length)
        assert (indices[b, :n] == case.physical(b, logical[order])).all()
        assert (scores[b, :n] == logits[order]).all()
        assert (indices[b, n:] == -1).all() and np.isneginf(scores[b, n:]).all()
        assert (scores[b, :n] == v41.bf16_round(scores[b, :n])).all()


def test_ref_index_topk_overlap_against_bf16_at_8k() -> None:
    """FP8 Q/K indexer keeps >= 95% of the top-k a BF16 Q/K indexer keeps, per request, at context 8K."""
    page_size = 64
    batch = 4
    case = index_case(np.random.default_rng(4), [INDEX_OVERLAP_CONTEXT] * batch, page_size)
    topk = SHAPE.index_topk
    indices, _ = v41._ref_index_topk(case.q_codes, case.k_index, case.page_table, topk, weights=case.folded_weights, lengths=case.lengths)
    k_bf16 = v41.bf16_round(case.k)
    overlaps = []
    for b in range(batch):
        logical = np.arange(INDEX_OVERLAP_CONTEXT)
        q = v41.bf16_round(case.q[b]).astype(np.float64)
        dots = q @ k_bf16[case.physical(b, logical)].astype(np.float64).T
        logits = v41.bf16_round((np.maximum(dots, 0) * case.weights[b, :, None]).sum(0).astype(np.float32))
        reference = case.physical(b, logical[np.lexsort((logical, -logits))[:topk]])
        overlaps.append(np.intersect1d(reference, indices[b]).size / topk)
    assert min(overlaps) >= INDEX_OVERLAP_MIN, overlaps


@pytest.mark.parametrize("sink", [False, True])
@pytest.mark.parametrize("window", [False, True])
def test_ref_attend_topk_matches_dense_fp32(sink: bool, window: bool) -> None:
    case = attn_case(np.random.default_rng(5), batch=2, slots=4 * SHAPE.index_topk, page_size=64, holes=SHAPE.index_topk // 8)
    out, lse = v41._ref_attend_topk(
        case.q,
        case.cache,
        case.indices,
        softmax_scale=SHAPE.softmax_scale,
        attn_sink=case.sink if sink else None,
        **(dict(extra_cache=case.window_cache, extra_indices=case.window_indices, extra_lengths=case.window_lengths) if window else {}),
    )
    assert out.shape == (2, SHAPE.num_heads, SHAPE.head_dim)
    assert np.isfinite(lse).all()
    dense = dense_fp32_attention(case, sink=sink, window=window)
    assert np.abs(out - dense).max() <= ATTN_MAX_ABS_ERR


def test_ref_attend_topk_without_rows_is_zero() -> None:
    case = attn_case(np.random.default_rng(6), batch=1, slots=SHAPE.index_topk, page_size=64)
    out, lse = v41._ref_attend_topk(
        case.q, case.cache, np.full_like(case.indices, -1), softmax_scale=SHAPE.softmax_scale, attn_sink=case.sink
    )
    assert (out == 0).all() and np.isneginf(lse).all()
