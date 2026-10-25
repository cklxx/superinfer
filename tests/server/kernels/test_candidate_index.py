"""`candidate_index` black box: the public entry point against the float64 numpy reference.

Acceptance (docs/brief-kx-candidate_index.md): scores max_abs_err <= 1e-2 and top-k overlap >= 0.95,
on engine-scaled inputs (FP8 Q with its per-head scale folded into the weights, FP8 keys with one
FP32 scale per token). Device only; the command is in docs/kernel-matrix-v41.md.
"""

import importlib.util

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from superinfer.kernels.indexer import candidate_mqa_logits, numpy_candidate_mqa_logits  # noqa: E402

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available() or importlib.util.find_spec("triton") is None, reason="needs CUDA and Triton"),
]
TOPK = 512


def engine_inputs(*, rows, heads, candidates, block_size, page_size, q_dtype, seed):
    """(call args on CUDA, numpy reference args): per-row unaligned key windows, -1 padded and
    out-of-window candidates, a shuffled page table when `page_size` is set."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, heads, 128, generator=g)
    q_scale = x.abs().amax(-1) / 448 if q_dtype == torch.float8_e4m3fn else torch.ones(rows, heads)
    q = (x / q_scale[..., None]).to(q_dtype)
    weights = torch.randn(rows, heads, generator=g) * heads**-0.5 * q_scale
    span = candidates * block_size + 2 * block_size
    lengths = torch.randint(span // 2, span, (rows,), generator=g, dtype=torch.int32)
    blocks = torch.stack([torch.randperm(span // block_size, generator=g)[:candidates] for _ in range(rows)]).int()
    blocks[:, -3:] = -1
    if page_size is None:
        starts = torch.arange(rows, dtype=torch.int32) * 3
        tokens = int((starts + lengths).max())
        table = None
        shape = (tokens,)
    else:
        starts = torch.zeros(rows, dtype=torch.int32)
        per_row = -(-span // page_size)
        table = torch.randperm(rows * per_row + 1, generator=g)[: rows * per_row].reshape(rows, per_row).int()
        shape = (rows * per_row + 1, page_size)
    k = torch.randn(*shape, 128, generator=g)
    k_scale = k.abs().amax(-1) / 448
    keys = (k / k_scale[..., None]).to(torch.float8_e4m3fn)
    ends = starts + lengths
    cuda = lambda t: None if t is None else t.cuda()  # noqa: E731
    call = (cuda(q), (cuda(keys), cuda(k_scale)), cuda(weights), cuda(blocks), block_size, cuda(starts), cuda(ends))
    ref = numpy_candidate_mqa_logits(q.float(), keys.float(), k_scale, weights, blocks, block_size, starts, ends, block_table=table)
    return call, cuda(table), ref


def assert_accepted(out, ref):
    out = out.cpu().numpy()
    assert out.shape == ref.shape
    valid = np.isfinite(ref)
    assert (np.isfinite(out) == valid).all() and (out[~valid] == -np.inf).all()
    assert np.abs(out[valid] - ref[valid]).max() <= 1e-2
    for got, want, ok in zip(out, ref, valid, strict=True):
        k = min(TOPK, int(ok.sum()))
        overlap = np.intersect1d(np.argsort(-got)[:k], np.argsort(-want)[:k]).size
        assert overlap >= 0.95 * k


@pytest.mark.parametrize(
    ("page_size", "q_dtype"),
    [(None, torch.float8_e4m3fn), (64, torch.float8_e4m3fn), (16, torch.bfloat16)],
    ids=["flat-fp8", "paged-fp8", "paged16-bf16"],
)
def test_candidate_index_triton_matches_numpy_reference(page_size, q_dtype):
    call, table, ref = engine_inputs(rows=48, heads=64, candidates=128, block_size=8, page_size=page_size, q_dtype=q_dtype, seed=11)
    out = candidate_mqa_logits(*call, impl="triton", block_table=table)
    assert out.stride(0) % 256 == 0
    assert_accepted(out, ref)


@pytest.mark.skipif(
    importlib.util.find_spec("deep_gemm") is None or not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="dense_gather needs deep_gemm on SM90",
)
def test_candidate_index_dense_gather_matches_numpy_reference():
    call, _, ref = engine_inputs(rows=48, heads=64, candidates=128, block_size=8, page_size=None, q_dtype=torch.float8_e4m3fn, seed=12)
    assert_accepted(candidate_mqa_logits(*call, impl="dense_gather"), ref)
