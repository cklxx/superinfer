"""`triton_paged_mqa_logits` against the FP32 reference and the engine's torch fallback, on a GPU.

Tolerance: |triton - ref| <= 1e-3 * |ref| + 1e-3 * max|ref row| on valid columns; invalid columns
must be -inf in both. FP8 x FP8 products are exact in FP32, so the only error is summation order
(over 128 dims, then over heads); 1e-3 leaves room for SM90's FP8 MMA accumulator. The top-k
check accepts a different index only where the reference values tie within that tolerance.
"""

from __future__ import annotations

import pytest

RTOL = ATOL_ROW = 1e-3
TOPK = 512


@pytest.fixture(autouse=True)
def runtime_dependencies():
    # Imported per test, not at collection, so CPU-only tests keep a torch-free sys.modules.
    global torch, ROW_ALIGN, triton_paged_mqa_logits, engine_candidate_mqa_logits, reference_candidate_mqa_logits
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    from superinfer.kernels.indexer.paged_decode import ROW_ALIGN, triton_paged_mqa_logits
    from superinfer.kernels.indexer.reference import engine_candidate_mqa_logits, reference_candidate_mqa_logits


def split_index_cache(raw: torch.Tensor):
    """`split_kv_cache` for FP8_FLOAT32_SF_INDEX_KV_FORMAT: block-wide data, then block-wide scales."""
    pages, page_size = raw.shape[:2]
    block = raw.view(pages, page_size * 132)
    data = block[:, : page_size * 128].view(pages, page_size, 128).view(torch.float8_e4m3fn)
    sf = block[:, page_size * 128 :].view(pages, page_size, 4).view(torch.float32)
    return data, sf


def make_case(seqlens, heads, page_size, candidates=None, q_dtype="fp8", seed=0):
    """Inputs as `_compute_decode_p_sum` builds them; `candidates = (blocks per row, block size)` or dense."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    tokens = len(seqlens)
    lens = torch.tensor(seqlens, dtype=torch.int32, device="cuda")
    pages_per_row = [(n + page_size - 1) // page_size for n in seqlens]
    table_cols = max(pages_per_row) + 1
    num_pages = sum(pages_per_row) + 4
    raw = torch.zeros((num_pages, page_size, 1, 132), dtype=torch.uint8, device="cuda")
    data, sf = split_index_cache(raw)
    data.view(torch.uint8).copy_(torch.randn(data.shape, generator=gen, device="cuda").to(torch.float8_e4m3fn).view(torch.uint8))
    sf.copy_(torch.rand(sf.shape, generator=gen, device="cuda") * 0.02 + 0.005)
    # Every row owns distinct pages in shuffled order; columns past its length point anywhere.
    perm = torch.randperm(num_pages, generator=gen, device="cuda").int()
    table = torch.randint(0, num_pages, (tokens, table_cols), generator=gen, device="cuda", dtype=torch.int32)
    offset = 0
    for row, count in enumerate(pages_per_row):
        table[row, :count] = perm[offset : offset + count]
        offset += count
    q = torch.randn((tokens, heads, 128), generator=gen, device="cuda").to({"fp8": torch.float8_e4m3fn, "bf16": torch.bfloat16}[q_dtype])
    # A padded row stride, as `_align_mqa_weights` leaves it.
    storage = torch.zeros((tokens, heads + 4), device="cuda")
    weights = storage[:, :heads].copy_(torch.randn((tokens, heads), generator=gen, device="cuda"))
    if candidates is None:
        block_size = page_size
        blocks = torch.arange(table_cols, device="cuda", dtype=torch.int32)[None, :].expand(tokens, -1)
    else:
        count, block_size = candidates
        blocks = torch.full((tokens, count), -1, dtype=torch.int32, device="cuda")
        for row, n in enumerate(seqlens):
            # Valid blocks, the partial last block, one block past the end, and -1 padding, shuffled.
            usable = (n + block_size - 1) // block_size + 1
            take = min(count - 1, usable)
            picked = torch.randperm(usable, generator=gen, device="cuda")[:take].int()
            row_blocks = torch.cat([picked, blocks.new_full((count - take,), -1)])
            blocks[row] = row_blocks[torch.randperm(count, generator=gen, device="cuda")]
    args = (q, (data, sf), weights, blocks, block_size, torch.zeros_like(lens), lens)
    return args, table


CASES = {
    # small: few heads (padded to the MMA minimum), page 16, dense, BF16 and FP8 Q
    "small-bf16": dict(seqlens=[1, 37, 200], heads=8, page_size=16, q_dtype="bf16"),
    "small-fp8": dict(seqlens=[1, 37, 200], heads=8, page_size=16),
    # real model: V4.1 index heads 32, candidate_topk_blocks 2048 x candidate_block_size 8
    "v41-cand-p64": dict(seqlens=[9, 4100, 16384, 65536, 30001, 1, 777, 65535], heads=32, page_size=64, candidates=(2048, 8)),
    "v41-cand-p128": dict(seqlens=[9, 4100, 16384, 65536, 30001, 1, 777, 65535], heads=32, page_size=128, candidates=(2048, 8)),
    # long context: dense decode over a 4097-page table at the 1M-context index length, 64 heads
    "long-dense-p64": dict(seqlens=[262144, 131105, 5000, 1], heads=64, page_size=64),
}


@pytest.mark.parametrize("name", list(CASES))
def test_triton_matches_reference_and_engine(name):
    args, table = make_case(**CASES[name])
    out = triton_paged_mqa_logits(*args, block_table=table)
    ref = reference_candidate_mqa_logits(*args, block_table=table)
    engine = engine_candidate_mqa_logits()(*args, block_table=table)
    torch.cuda.synchronize()

    width = args[3].shape[1] * args[4]
    assert out.shape == ref.shape == engine.shape == (len(CASES[name]["seqlens"]), width)
    assert out.stride(0) == engine.stride(0) and out.stride(0) % ROW_ALIGN == 0
    invalid = torch.isneginf(ref)
    assert torch.equal(torch.isneginf(out), invalid) and torch.equal(torch.isneginf(engine), invalid)
    # The independent reference restates the engine fallback's semantics.
    torch.testing.assert_close(engine, ref, rtol=1e-5, atol=1e-5)

    finite_ref = ref.masked_fill(invalid, 0)
    finite_out = out.masked_fill(invalid, 0)
    scale = finite_ref.abs().amax(dim=1, keepdim=True).clamp_min(1e-6)
    error = (finite_out - finite_ref).abs()
    bound = RTOL * finite_ref.abs() + ATOL_ROW * scale
    assert bool((error <= bound).all()), f"{name}: max error / bound = {float((error / bound).max()):.3f}"
    # Padding past the width is -inf, like the reference's torch.full.
    padded = out.as_strided((out.shape[0], out.stride(0)), (out.stride(0), 1))
    assert bool(torch.isneginf(padded[:, width:]).all())

    # The caller's top-k: every selected column's reference value reaches the k-th reference value.
    k = min(TOPK, width)
    kth = ref.topk(k, dim=1).values[:, -1:]
    chosen = ref.gather(1, out.topk(k, dim=1).indices)
    assert bool((chosen >= kth - (ATOL_ROW * scale + RTOL * kth.abs())).all())
