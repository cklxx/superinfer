"""Public attention stages and decode plans preserve their CPU output and failure contracts."""

from __future__ import annotations

from contextlib import contextmanager
from itertools import product

import numpy as np
import pytest

from tests.mpk._v41_attention_data import ATTN_MAX_ABS_ERR, SHAPE, AttnCase, IndexCase, attn_case, dense_fp32_attention, index_case
from superinfer.mpk.builders import v41_attention as v41

pytestmark = pytest.mark.portable  # CR-MPKRT-2: needs no device runtime adapter

SPARSE_LAYER = next(i for i, r in enumerate(SHAPE.compress_ratios) if r > 0)
WINDOW_LAYER = next(i for i, r in enumerate(SHAPE.compress_ratios) if r == 0)


@contextmanager
def _case(name: str):
    try:
        yield
    except (Exception, pytest.fail.Exception) as exc:
        exc.add_note(f"attention case: {name}")
        raise


def _brute_force_index(case: IndexCase) -> tuple[np.ndarray, np.ndarray]:
    """Compute the public index result from all physical keys, independent of the tiled implementation."""
    topk = SHAPE.index_topk
    indices = np.full((len(case.lengths), topk), -1, dtype=np.int32)
    scores = np.full(indices.shape, -np.inf, dtype=np.float32)
    keys = v41.fp8_decode(case.k_index[0]).reshape(-1, SHAPE.index_head_dim) * case.k_index[1].reshape(-1, 1)
    for batch, length in enumerate(case.lengths):
        logical = np.arange(length)
        q = v41.fp8_decode(case.q_codes[batch]).astype(np.float64)
        dots = q @ keys[case.physical(batch, logical)].astype(np.float64).T
        logits = v41.bf16_round((np.maximum(dots, 0) * case.folded_weights[batch, :, None]).sum(0).astype(np.float32))
        order = np.lexsort((logical, -logits))[:topk]
        count = min(topk, int(length))
        indices[batch, :count] = case.physical(batch, logical[order])
        scores[batch, :count] = logits[order]
    return indices, scores


def test_attention_stages_match_independent_references() -> None:
    lengths_cases = ([1, 5], [SHAPE.index_topk - 1, SHAPE.index_topk + 1], [3 * SHAPE.index_topk + 7, 0], [2 * SHAPE.index_topk, 17])
    for lengths, page_size in product(lengths_cases, (16, 64)):
        with _case(f"index_topk lengths={lengths}, page_size={page_size}"):
            case = index_case(np.random.default_rng(10), lengths, page_size)
            ref_idx, ref_scores = _brute_force_index(case)
            idx, scores = v41.index_topk(
                case.q_codes, case.k_index, case.page_table, SHAPE.index_topk,
                weights=case.folded_weights, lengths=case.lengths,
            )
            assert (idx == ref_idx).all()
            assert np.array_equal(scores, ref_scores)

    for holes, sink, kv_tile in product((0, 37), (False, True), (v41.ATTN_KV_TILE, 48, 1000)):
        with _case(f"attend_topk holes={holes}, sink={sink}, kv_tile={kv_tile}"):
            case = attn_case(np.random.default_rng(11), batch=2, slots=3 * SHAPE.index_topk, page_size=64, holes=holes)
            ref = dense_fp32_attention(case, sink=sink, window=True)
            out = v41.attend_topk(
                case.q, case.cache, case.indices, kv_tile=kv_tile,
                softmax_scale=SHAPE.softmax_scale,
                attn_sink=case.sink if sink else None,
                extra_cache=case.window_cache,
                extra_indices=case.window_indices,
                extra_lengths=case.window_lengths,
            )
            assert out.shape == ref.shape
            assert (out == v41.bf16_round(out)).all()
            assert (np.abs(out - ref) <= np.abs(ref) * 2.0**-8 + 1e-6).all()
            assert np.abs(out - ref).max() <= ATTN_MAX_ABS_ERR

    with _case("attend_topk without rows"):
        case = attn_case(np.random.default_rng(12), batch=1, slots=SHAPE.index_topk, page_size=64)
        out = v41.attend_topk(case.q, case.cache, np.full_like(case.indices, -1), softmax_scale=SHAPE.softmax_scale, attn_sink=case.sink)
        assert (out == 0).all()


def _decode_inputs(rng: np.random.Generator, lengths: list[int], page_size: int) -> tuple[IndexCase, AttnCase]:
    """Index-K and latent KV share the page table, as in production decode (index_attn.py convert_kv_index)."""
    icase = index_case(rng, lengths, page_size)
    acase = attn_case(rng, batch=len(lengths), slots=icase.k_index[0].shape[0] * page_size, page_size=page_size)
    return icase, acase


def test_decode_outputs_plans_and_failures() -> None:
    page_size = 64
    icase, acase = _decode_inputs(np.random.default_rng(13), [3 * SHAPE.index_topk + 5, SHAPE.index_topk // 3], page_size)
    common = dict(
        index_q=icase.q_codes,
        index_weights=icase.folded_weights,
        index_k=icase.k_index,
        window_cache=acase.window_cache,
        window_indices=acase.window_indices,
        window_lengths=acase.window_lengths,
        attn_sink=acase.sink,
    )
    for layer in (SPARSE_LAYER, WINDOW_LAYER):
        with _case(f"decode layer={layer}"):
            args = (SHAPE, layer, acase.q, acase.cache, icase.page_table, icase.lengths)
            ref = v41.sparse_mla_decode(*args, executor="reference", **common)
            out = v41.sparse_mla_decode(*args, executor="cpu", **common)
            assert out.shape == (2, SHAPE.num_heads, SHAPE.head_dim)
            assert (np.abs(out - ref) <= np.abs(ref) * 2.0**-8 + 1e-6).all()

    with _case("sparse layer requires index inputs"), pytest.raises(ValueError, match="sparse"):
        v41.sparse_mla_decode(SHAPE, SPARSE_LAYER, None, None, None, None)

    context, page_size = 8192, 64
    with _case("sparse plan reads config widths"):
        sparse = v41.sparse_mla_decode.plan(SHAPE, layer=SPARSE_LAYER, batch=1, context_len=context, page_size=page_size)
        assert [op["kernel"] for op in sparse] == list(v41.SM90_TASKS)
        compressed = context // SHAPE.compress_ratios[SPARSE_LAYER]
        assert sparse[0]["grid"] == (1, -(-compressed // page_size))
        assert sparse[1]["shapes"]["out"] == (1, SHAPE.index_topk)
        assert sparse[2]["shapes"]["rows"] == (1, SHAPE.index_topk + SHAPE.window, SHAPE.head_dim)
    with _case("window plan reads config widths"):
        window = v41.sparse_mla_decode.plan(SHAPE, layer=WINDOW_LAYER, batch=1, context_len=context, page_size=page_size)
        assert [op["op"] for op in window] == ["attend_split", "attend_merge"]
        assert window[0]["shapes"]["rows"] == (1, SHAPE.window, SHAPE.head_dim)

    # The public device executor currently refuses missing tasks before touching a device.
    with _case("device executor has no compiled tasks"), pytest.raises(NotImplementedError, match="SM90 device tasks not built"):
        v41.sparse_mla_decode(
            SHAPE, SPARSE_LAYER, acase.q, acase.cache, icase.page_table, icase.lengths,
            executor="device", **common,
        )
