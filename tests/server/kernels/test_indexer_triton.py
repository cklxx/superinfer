"""`triton_candidate_mqa_logits` against the fp32 torch reference, and its place in the kernel table.

Device cases need torch, Triton and CUDA (`.venv-gpu`, see docs/reports/index-idxc.md); the table
cases run anywhere. Metric is the numerics suite's: max |kernel - reference| / max |reference| over
valid columns, plus exact -inf placement on invalid ones.

Tolerance 1e-5: the kernel's dot takes FP8 upcast to FP16 (exact) or BF16, whose products are exact
in the MMA's fp32 accumulator, so kernel and reference differ only in fp32 summation order over 128
dims and the heads, and in applying the key scale after the dot instead of before it. (The opt-in
FP8 x FP8 MMA, `fp8_mma=True`, accumulates at reduced precision: ~2e-4 on SM89, not tested here.)
"""

from __future__ import annotations

import pytest

TOLERANCE = 1e-5
KERNEL = "triton_candidate_mqa_logits"


def test_sm90_selects_triton_only_with_the_capability():
    from deepinfer.platform import build_profile, platform_facts  # not at import: see test_conversions

    caps = platform_facts("sm90").capabilities
    present = build_profile("sm90", capabilities=caps | {"triton_indexer"})
    absent = build_profile("sm90", capabilities=caps)
    assert present.kernels["candidate_index"] == KERNEL
    assert absent.kernels["candidate_index"] == "torch_candidate_mqa_logits"
    assert [o.kernel for o in present.kernels.options("candidate_index")] == [KERNEL, "torch_candidate_mqa_logits"]
    assert "triton_indexer" not in caps
    for architecture in ("sm100", "ascend"):
        facts = platform_facts(architecture)
        profile = build_profile(architecture, capabilities=facts.capabilities | {"triton_indexer"})
        assert profile.kernels["candidate_index"] != KERNEL


def test_detection_needs_both_kernel_symbols_and_cuda_runtime(monkeypatch):
    import sys
    import types

    from deepinfer.platform import detect_capabilities, platform_facts

    sm90, ascend = platform_facts("sm90"), platform_facts("ascend")
    monkeypatch.setitem(sys.modules, "flashinfer.mla", None)
    # One capability gates both in-tree kernels (candidate_index and decode_index), so the package
    # must export both: Triton missing exports neither, and a half-built package does not count.
    name = "superinfer.kernels.indexer"
    monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    assert detect_capabilities(sm90) == sm90.capabilities
    monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(triton_candidate_mqa_logits=object()))
    assert detect_capabilities(sm90) == sm90.capabilities
    monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(triton_paged_mqa_logits=object()))
    assert detect_capabilities(sm90) == sm90.capabilities
    both = types.SimpleNamespace(triton_candidate_mqa_logits=object(), triton_paged_mqa_logits=object())
    monkeypatch.setitem(sys.modules, name, both)
    assert detect_capabilities(sm90) == sm90.capabilities | {"triton_indexer"}
    assert detect_capabilities(ascend) == ascend.capabilities


# (name, queries, heads, candidate blocks, block size, paged page size or None, q dtype)
CASES = [
    ("small", 3, 16, 4, 4, None, "fp8"),
    ("model-heads", 64, 32, 256, 8, None, "fp8"),
    ("model-heads-64-bf16q", 16, 64, 128, 8, None, "bf16"),
    ("long-context-paged", 4, 32, 2048, 8, 64, "fp8"),
]


@pytest.mark.parametrize("name,queries,heads,count,block,page,q_dtype", CASES, ids=[c[0] for c in CASES])
def test_matches_reference(name, queries, heads, count, block, page, q_dtype):
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    from superinfer.kernels.indexer.reference import reference_candidate_mqa_logits
    from superinfer.kernels.indexer.triton_mqa import triton_candidate_mqa_logits

    args = make_inputs(torch, queries, heads, count, block, page, q_dtype, seed=len(name))
    out = triton_candidate_mqa_logits(*args[:7], block_table=args[7])
    ref = reference_candidate_mqa_logits(*args[:7], block_table=args[7])
    assert out.shape == ref.shape and out.stride(0) % 256 == 0
    valid = torch.isfinite(ref)
    assert torch.equal(torch.isneginf(out), ~valid), f"{name}: -inf placement differs"
    error = ((out - ref)[valid].abs().max() / ref[valid].abs().max()).item()
    print(f"[indexer] {name}: scaled max error {error:.3e} (tolerance {TOLERANCE:.0e})")
    assert error <= TOLERANCE, f"{name}: scaled max error {error:.3e} > {TOLERANCE:.0e}"


def make_inputs(torch, queries, heads, count, block, page, q_dtype, *, seed, dim=128, device="cuda"):
    """Engine-shaped inputs: FP8 Q (scales folded into the row-aligned weights) or BF16 Q, FP8 keys
    with one fp32 scale per token, -1 padded candidate blocks, unaligned prefill starts or a paged
    table. Returns (q, kv, weights, blocks, block_size, starts, ends, block_table)."""
    g = torch.Generator().manual_seed(20261025 + seed)
    q = torch.randn(queries, heads, dim, generator=g)
    if q_dtype == "fp8":
        q = (q / (q.abs().amax(-1, keepdim=True) / 448)).to(torch.float8_e4m3fn)
    else:
        q = q.to(torch.bfloat16)
    storage = torch.zeros(queries, (heads + 3) // 4 * 4)
    weights = storage[:, :heads]
    weights.copy_(torch.randn(queries, heads, generator=g) * heads**-0.5)
    span = count * block  # every row sees at least its candidates' worth of keys
    lengths = torch.tensor([span - 3 * (i % 64) for i in range(queries)], dtype=torch.int32).clamp(min=block)
    blocks = torch.stack([torch.randperm(count + 2, generator=g)[:count] for _ in range(queries)]).int()
    blocks[:, -2:] = -1
    if page is None:
        starts = torch.tensor([5 * i for i in range(queries)], dtype=torch.int32)
        tokens = int((starts + lengths).max()) + 7
        keys = (torch.randn(tokens, dim, generator=g) * 4).to(torch.float8_e4m3fn)
        sf = torch.rand(tokens, generator=g) + 0.5
        table = None
    else:
        width = (span + page - 1) // page
        pool = queries * width + 3
        starts = torch.zeros(queries, dtype=torch.int32)
        keys = (torch.randn(pool, page, dim, generator=g) * 4).to(torch.float8_e4m3fn)
        sf = (torch.rand(pool, page, 1, generator=g) + 0.5)
        table = torch.randperm(pool, generator=g)[: queries * width].reshape(queries, width).int()
    to = lambda t: None if t is None else t.to(device)  # noqa: E731
    return (to(q), (to(keys), to(sf)), to(weights), to(blocks), block, to(starts), to(starts + lengths), to(table))
