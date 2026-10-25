"""The Mirage tile schedule (`index_topk`, `attend_topk`, `sparse_mla_decode`) equals the references on small shapes.

CPU runs the tiles in numpy. The device executor needs SM90 Mirage tasks that do not exist yet; its test is
`@pytest.mark.gpu` and listed in docs/mpk-v41-run.md.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.mpk._v41_attention_data import ATTN_MAX_ABS_ERR, SHAPE, AttnCase, IndexCase, attn_case, dense_fp32_attention, index_case
from third_party.mirage_mpk.builders import v41_attention as v41

SPARSE_LAYER = next(i for i, r in enumerate(SHAPE.compress_ratios) if r > 0)
WINDOW_LAYER = next(i for i, r in enumerate(SHAPE.compress_ratios) if r == 0)


@pytest.mark.parametrize("page_size", [16, 64])
@pytest.mark.parametrize(
    "lengths",
    [[1, 5], [SHAPE.index_topk - 1, SHAPE.index_topk + 1], [3 * SHAPE.index_topk + 7, 0], [2 * SHAPE.index_topk, 17]],
)
def test_index_topk_equals_reference(page_size: int, lengths: list[int]) -> None:
    case = index_case(np.random.default_rng(10), lengths, page_size)
    args = (case.q_codes, case.k_index, case.page_table, SHAPE.index_topk)
    kwargs = dict(weights=case.folded_weights, lengths=case.lengths)
    ref_idx, ref_scores = v41._ref_index_topk(*args, **kwargs)
    idx, scores = v41.index_topk(*args, **kwargs)
    assert (idx == ref_idx).all()
    assert np.array_equal(scores, ref_scores)


@pytest.mark.parametrize("kv_tile", [v41.ATTN_KV_TILE, 48, 1000])
@pytest.mark.parametrize("sink", [False, True])
@pytest.mark.parametrize("holes", [0, 37])
def test_attend_topk_equals_reference(kv_tile: int, sink: bool, holes: int) -> None:
    case = attn_case(np.random.default_rng(11), batch=2, slots=3 * SHAPE.index_topk, page_size=64, holes=holes)
    kwargs = dict(
        softmax_scale=SHAPE.softmax_scale,
        attn_sink=case.sink if sink else None,
        extra_cache=case.window_cache,
        extra_indices=case.window_indices,
        extra_lengths=case.window_lengths,
    )
    ref, _ = v41._ref_attend_topk(case.q, case.cache, case.indices, **kwargs)
    out = v41.attend_topk(case.q, case.cache, case.indices, kv_tile=kv_tile, **kwargs)
    assert out.shape == ref.shape
    assert (out == v41.bf16_round(out)).all()
    # one BF16 rounding of the output separates the two
    assert (np.abs(out - ref) <= np.abs(ref) * 2.0**-8 + 1e-6).all()
    assert np.abs(out - dense_fp32_attention(case, sink=sink, window=True)).max() <= ATTN_MAX_ABS_ERR


def test_attend_topk_without_rows_is_zero() -> None:
    case = attn_case(np.random.default_rng(12), batch=1, slots=SHAPE.index_topk, page_size=64)
    out = v41.attend_topk(case.q, case.cache, np.full_like(case.indices, -1), softmax_scale=SHAPE.softmax_scale, attn_sink=case.sink)
    assert (out == 0).all()


def _decode_inputs(rng: np.random.Generator, lengths: list[int], page_size: int) -> tuple[IndexCase, AttnCase]:
    """Index-K and latent KV share the page table, as in production decode (index_attn.py convert_kv_index)."""
    icase = index_case(rng, lengths, page_size)
    acase = attn_case(rng, batch=len(lengths), slots=icase.k_index[0].shape[0] * page_size, page_size=page_size)
    return icase, acase


@pytest.mark.parametrize("layer", [SPARSE_LAYER, WINDOW_LAYER])
def test_sparse_mla_decode_cpu_equals_reference(layer: int) -> None:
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
    args = (SHAPE, layer, acase.q, acase.cache, icase.page_table, icase.lengths)
    ref = v41.sparse_mla_decode(*args, executor="reference", **common)
    out = v41.sparse_mla_decode(*args, executor="cpu", **common)
    assert out.shape == (2, SHAPE.num_heads, SHAPE.head_dim)
    assert (np.abs(out - ref) <= np.abs(ref) * 2.0**-8 + 1e-6).all()


def test_sparse_layer_requires_index_inputs() -> None:
    with pytest.raises(ValueError, match="sparse"):
        v41.sparse_mla_decode(SHAPE, SPARSE_LAYER, None, None, None, None)


def test_plan_reads_widths_from_config() -> None:
    context, page_size = 8192, 64
    sparse = v41.sparse_mla_decode.plan(SHAPE, layer=SPARSE_LAYER, batch=1, context_len=context, page_size=page_size)
    assert [op["kernel"] for op in sparse] == list(v41.SM90_TASKS)
    compressed = context // SHAPE.compress_ratios[SPARSE_LAYER]
    assert sparse[0]["grid"] == (1, -(-compressed // page_size))
    assert sparse[1]["shapes"]["out"] == (1, SHAPE.index_topk)
    assert sparse[2]["shapes"]["rows"] == (1, SHAPE.index_topk + SHAPE.window, SHAPE.head_dim)
    window = v41.sparse_mla_decode.plan(SHAPE, layer=WINDOW_LAYER, batch=1, context_len=context, page_size=page_size)
    assert [op["op"] for op in window] == ["attend_split", "attend_merge"]
    assert window[0]["shapes"]["rows"] == (1, SHAPE.window, SHAPE.head_dim)


@pytest.mark.gpu
@pytest.mark.xfail(raises=NotImplementedError, strict=True, reason="SM90 Mirage tasks v41_sm90_* are not written yet")
def test_sparse_mla_decode_device_equals_reference() -> None:
    page_size = 64
    icase, acase = _decode_inputs(np.random.default_rng(14), [3 * SHAPE.index_topk + 5, SHAPE.index_topk // 3], page_size)
    common = dict(
        index_q=icase.q_codes,
        index_weights=icase.folded_weights,
        index_k=icase.k_index,
        window_cache=acase.window_cache,
        window_indices=acase.window_indices,
        window_lengths=acase.window_lengths,
        attn_sink=acase.sink,
    )
    args = (SHAPE, SPARSE_LAYER, acase.q, acase.cache, icase.page_table, icase.lengths)
    ref = v41.sparse_mla_decode(*args, executor="reference", **common)
    out = v41.sparse_mla_decode(*args, executor="device", **common)
    assert (np.abs(out - ref) <= np.abs(ref) * 2.0**-8 + 1e-6).all()
