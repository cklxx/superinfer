"""V4.1 attention output and cache-format contracts through public CPU entry points.

Thresholds (docs/brief-v41-index.md): index top-k overlap >= 0.95 against a BF16 reference at context 8K;
attention max_abs_err <= 1e-2 against dense fp32 over the same FP8 KV.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from itertools import product

import numpy as np

from tests.mpk._v41_attention_data import (
    ATTN_MAX_ABS_ERR,
    CONFIG,
    INDEX_OVERLAP_CONTEXT,
    INDEX_OVERLAP_MIN,
    SHAPE,
    AttnCase,
    attn_case,
    dense_fp32_attention,
    index_case,
)
from superinfer.mpk.builders import v41_attention as v41
import pytest

pytestmark = pytest.mark.portable  # CR-MPKRT-2: needs no device runtime adapter


@contextmanager
def _case(name: str):
    try:
        yield
    except Exception as exc:
        exc.add_note(f"attention reference case: {name}")
        raise


def test_checkpoint_and_cache_format_contracts() -> None:
    with _case("checkpoint shape"):
        text = json.loads(CONFIG.read_text())["text_config"]
        assert SHAPE.num_heads == text["num_attention_heads"]
        assert SHAPE.head_dim == text["head_dim"]
        assert SHAPE.index_n_heads == text["index_n_heads"]
        assert SHAPE.index_head_dim == text["index_head_dim"]
        assert SHAPE.index_topk == text["index_topk"]
        assert SHAPE.window == text["sliding_window"]
        assert SHAPE.softmax_scale == text["head_dim"] ** -0.5
        assert [SHAPE.is_sparse(i) for i in range(len(text["compress_ratios"]))] == [r > 0 for r in text["compress_ratios"]]
        # deepinfer/hugging_face/config.py:72-74: each layer maps to the nearest source at or before it; index-K
        # sources default to the KV sources, so an index source without its own KV reads an earlier index-K cache
        def nearest(ids: list[int], layer: int) -> int:
            return max(s for s in ids if s <= layer)

        for layer, ratio in enumerate(text["compress_ratios"][:text["num_hidden_layers"]]):
            if ratio == 0:
                assert SHAPE.index_layer(layer) is None and SHAPE.kv_layer(layer) is None, f"layer={layer}"
                continue
            index, kv = nearest(text["index_source_layer_ids"], layer), nearest(text["kv_source_layer_ids"], layer)
            assert (SHAPE.index_layer(layer), SHAPE.kv_layer(layer)) == (index, kv), f"layer={layer}"
            assert SHAPE.index_k_layer(layer) == nearest(text["kv_source_layer_ids"], index), f"layer={layer}"
            assert SHAPE.is_index_source(layer) == (layer in text["index_source_layer_ids"]), f"layer={layer}"

    with _case("FP8 round trip, nearest rounding and saturation"):
        finite = np.array([c for c in range(256) if c not in (0x7F, 0xFF, 0x80)], dtype=np.uint8)
        assert (v41.fp8_encode(v41.fp8_decode(finite)) == finite).all()
        x = np.random.default_rng(0).standard_normal(10_000).astype(np.float32) * 50
        decoded = v41.fp8_decode(v41.fp8_encode(x))
        positive = np.sort(v41.fp8_decode(np.arange(127, dtype=np.uint8)))
        gaps = np.diff(positive)
        nearest_gap = gaps[np.clip(np.searchsorted(positive, np.abs(x)) - 1, 0, gaps.size - 1)]
        assert (np.abs(decoded - x) <= nearest_gap / 2 + 1e-6).all()
        assert v41.fp8_decode(v41.fp8_encode(np.array([1e6, -1e6]))).tolist() == [v41.FP8_E4M3_MAX, -v41.FP8_E4M3_MAX]

    with _case("BF16 nearest-even rounding"):
        x = np.random.default_rng(1).standard_normal(10_000).astype(np.float32)
        r = v41.bf16_round(x)
        assert (r.view(np.uint32) & 0xFFFF == 0).all()
        assert (np.abs(r - x) <= np.abs(x) * 2.0**-8).all()
        assert v41.bf16_round(np.array([1 + 2.0**-8], dtype=np.float32))[0] == 1.0

    with _case("KV record layout and one-FP8-step dequantization"):
        latent = np.random.default_rng(2).standard_normal((16, SHAPE.head_dim)).astype(np.float32) * 3
        records = v41.quantize_kv_records(latent)
        assert records.shape == (16, SHAPE.kv_record_bytes) and records.dtype == np.uint8
        back = v41.dequantize_kv_records(records, SHAPE.head_dim)
        group_max = np.abs(latent.reshape(16, -1, v41.KV_SCALE_GROUP)).max(-1)
        bound = np.repeat(group_max, v41.KV_SCALE_GROUP, axis=-1) * 2.0**-3
        assert (np.abs(back - latent) <= bound).all()


def _reference_attention(case: AttnCase, *, sink: bool, window: bool) -> np.ndarray:
    """Pass the selected rows through the public reference decoder's window-cache input."""
    cache, indices = case.cache, case.indices
    if window:
        main_slots = cache.shape[0] * cache.shape[1]
        cache = np.concatenate((cache, case.window_cache))
        valid = np.arange(case.window_indices.shape[1])[None, :] < case.window_lengths[:, None]
        extra_indices = np.where(valid, main_slots + case.window_indices, -1)
        indices = np.concatenate((indices, extra_indices), axis=1)
    window_layer = next(i for i, ratio in enumerate(SHAPE.compress_ratios) if ratio == 0)
    return v41.sparse_mla_decode(
        SHAPE, window_layer, case.q, None, None, None,
        window_cache=cache, window_indices=indices,
        attn_sink=case.sink if sink else None, executor="reference",
    )


def test_index_and_reference_attention_outputs() -> None:
    page_size = 64
    topk = SHAPE.index_topk
    for lengths in ([300, 77], [SHAPE.index_topk // 2, 0]):
        with _case(f"brute-force index lengths={lengths}"):
            case = index_case(np.random.default_rng(3), lengths, page_size)
            indices, scores = v41.index_topk(
                case.q_codes, case.k_index, case.page_table, topk, weights=case.folded_weights, lengths=case.lengths
            )
            assert indices.shape == scores.shape == (len(lengths), topk)
            keys = v41.fp8_decode(case.k_index[0]).reshape(-1, SHAPE.index_head_dim) * case.k_index[1].reshape(-1, 1)
            for b, length in enumerate(lengths):
                with _case(f"request={b}, length={length}"):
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

    with _case("index overlap against BF16 at 8K"):
        batch = 4
        case = index_case(np.random.default_rng(4), [INDEX_OVERLAP_CONTEXT] * batch, page_size)
        indices, _ = v41.index_topk(case.q_codes, case.k_index, case.page_table, topk, weights=case.folded_weights, lengths=case.lengths)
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

    for window, sink in product((False, True), repeat=2):
        with _case(f"reference attention window={window}, sink={sink}"):
            case = attn_case(np.random.default_rng(5), batch=2, slots=4 * SHAPE.index_topk, page_size=64, holes=SHAPE.index_topk // 8)
            out = _reference_attention(case, sink=sink, window=window)
            assert out.shape == (2, SHAPE.num_heads, SHAPE.head_dim)
            assert np.isfinite(out).all()
            dense = dense_fp32_attention(case, sink=sink, window=window)
            assert np.abs(out - dense).max() <= ATTN_MAX_ABS_ERR

    with _case("reference attention without rows"):
        case = attn_case(np.random.default_rng(6), batch=1, slots=SHAPE.index_topk, page_size=64)
        case.indices.fill(-1)
        out = _reference_attention(case, sink=True, window=False)
        assert (out == 0).all()
