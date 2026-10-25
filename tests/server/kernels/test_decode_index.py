"""`decode_index` entry point `triton_paged_mqa_logits`: both upstream ports against the numpy reference.

Device tests; the command is in docs/kernel-matrix-v41.md (decode_index row).
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch", reason="needs a device: torch is not installed")
pytest.importorskip("triton", reason="needs a device: triton is not installed")

from superinfer.kernels.indexer import numpy_paged_mqa_logits, triton_paged_mqa_logits  # noqa: E402
from superinfer.kernels.indexer.paged_decode import VARIANTS  # noqa: E402

needs_device = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a device: no CUDA device visible")

# rows, compressed length, heads, page size, candidates (blocks, block size) or dense
SHAPES = [
    (4, 3000, 32, 64, (256, 8)),
    (3, 1500, 32, 128, None),
    (2, 777, 64, 64, None),
    (5, 2100, 32, 64, (96, 16)),
]
TOPK = 512


def make_inputs(rows, length, heads, page_size, candidates, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    pages_per_row = (length + page_size - 1) // page_size + 1  # one unused page per row: table wider than the context
    num_pages = rows * pages_per_row
    raw = torch.zeros((num_pages, page_size * 132), dtype=torch.uint8, device="cuda")  # the engine's fused page
    data = raw[:, : page_size * 128].view(num_pages, page_size, 128).view(torch.float8_e4m3fn)
    sf = raw[:, page_size * 128 :].view(num_pages, page_size, 4).view(torch.float32)
    data.view(torch.uint8).copy_(torch.randn(data.shape, generator=gen, device="cuda").to(torch.float8_e4m3fn).view(torch.uint8))
    sf.copy_(torch.rand(sf.shape, generator=gen, device="cuda") * 0.02 + 0.005)
    table = torch.randperm(num_pages, generator=gen, device="cuda").int().view(rows, pages_per_row)
    ends = torch.randint(length // 2, length + 1, (rows,), generator=gen, device="cuda", dtype=torch.int32)
    q = torch.randn((rows, heads, 128), generator=gen, device="cuda").to(torch.float8_e4m3fn)
    weights = torch.randn((rows, heads), generator=gen, device="cuda")
    if candidates is None:
        block_size = page_size
        blocks = torch.arange(pages_per_row, device="cuda", dtype=torch.int32)[None, :].expand(rows, -1).contiguous()
    else:
        count, block_size = candidates
        blocks = torch.full((rows, count), -1, dtype=torch.int32, device="cuda")
        for row in range(rows):
            usable = (int(ends[row]) + block_size - 1) // block_size
            take = min(count - 3, usable)  # keep -1 padding at the end of every row, as the caller publishes it
            blocks[row, :take] = torch.randperm(usable, generator=gen, device="cuda")[:take].sort().values.int()
    return q, (data, sf.view(num_pages, page_size, 1)), weights, blocks, block_size, torch.zeros_like(ends), ends, table


def reference(q, kv, weights, blocks, block_size, starts, ends, table):
    data, sf = kv
    return numpy_paged_mqa_logits(
        q.float().cpu().numpy(),
        data.float().cpu().numpy(),
        sf.reshape(sf.shape[:2]).cpu().numpy(),
        weights.cpu().numpy(),
        blocks.cpu().numpy(),
        block_size,
        starts.cpu().numpy(),
        ends.cpu().numpy(),
        table.cpu().numpy(),
    )


@needs_device
@pytest.mark.gpu
@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_decode_index_matches_numpy_reference(variant, shape):
    *inputs, table = make_inputs(*shape, seed=len(variant))
    out = triton_paged_mqa_logits(*inputs, block_table=table, variant=variant)
    torch.cuda.synchronize()
    expected = torch.from_numpy(reference(*inputs, table))

    width = inputs[3].shape[1] * inputs[4]
    assert out.shape == (shape[0], width) and out.stride(0) % 256 == 0
    padded = out.as_strided((shape[0], out.stride(0)), out.stride()).cpu()
    assert torch.all(padded[:, width:] == -torch.inf)
    got = out.cpu().double()
    finite = torch.isfinite(expected)
    assert torch.equal(torch.isfinite(got), finite)
    assert (got[finite] - expected[finite]).abs().max().item() <= 1e-2
    for row in range(shape[0]):
        k = min(TOPK, int(finite[row].sum()))
        mine = set(got[row].topk(k).indices.tolist())
        assert len(mine & set(expected[row].topk(k).indices.tolist())) >= 0.95 * k


@needs_device
@pytest.mark.gpu
@pytest.mark.parametrize("variant", VARIANTS)
def test_decode_index_is_one_launch(variant):
    *inputs, table = make_inputs(*SHAPES[0], seed=7)
    triton_paged_mqa_logits(*inputs, block_table=table, variant=variant)  # compile outside the profile
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        triton_paged_mqa_logits(*inputs, block_table=table, variant=variant)
        torch.cuda.synchronize()
    kernels = [e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    assert len(kernels) == 1, kernels


def test_decode_index_rejects_the_unpaged_call():
    q = torch.zeros((1, 32, 128))
    with pytest.raises(ValueError, match="block_table"):
        triton_paged_mqa_logits(q, (q, q), q[:, :, 0], q[:, :1, 0].int(), 64, q[:, 0, 0].int(), q[:, 0, 0].int())
