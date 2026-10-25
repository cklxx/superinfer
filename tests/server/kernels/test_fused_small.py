"""The fused small kernels (`superinfer/kernels/fused`) against their torch chains, and their table rows.

Table cases run anywhere. Device cases need torch, Triton and CUDA (`.venv-gpu`, see
docs/reports/opt-fuse.md) and skip on the shared CPU venv. Tolerances:

- `norm_quant`: the residual sum is bitwise; the `return_bf16` value is within `BF16_OUT` below; FP8 bytes may differ on at most 1e-4 of the elements,
  and the dequantized output's scaled max error is at most 2^-3. The fused kernel stores what the
  unfused chain stores (bf16 normalized value, then the cast of that value), so the only source of
  a difference is the fp32 reduction order of the mean square and `rsqrt`, which can move a bf16
  value by one ulp; one e4m3 step is at most 2^-3 of the group's amax. Observed: 0 bytes differ.
- `norm_rope_cast`, bf16 output: scaled max error at most 2 x 2^-8 (`BF16_OUT` of the numerics
  suite: one bf16 rounding plus fp32 order / FMA contraction in the rotation). FP8 output: as
  `norm_quant`.
- `index_topk`: exact. Scores are distinct, so the selected set is unique; order is ascending.
"""

from __future__ import annotations

import sys
import types

import pytest

BF16_OUT = 2 * 2.0**-8
FP8_STEP = 2.0**-3
BYTE_FRACTION = 1e-4
FUSED = {"norm_quant": "triton_rmsnorm_fp8_quant", "norm_rope_cast": "triton_norm_rope_cast"}
UNFUSED = {"norm_quant": "norm+per_token_cast", "norm_rope_cast": "rotary+per_token_cast", "index_topk": "topk+convert_kv_index"}


def test_sm90_selects_the_fusions_only_with_the_capability():
    from deepinfer.platform import build_profile, platform_facts

    caps = platform_facts("sm90").capabilities
    assert "triton_fused_small" not in caps
    present = build_profile("sm90", capabilities=caps | {"triton_fused_small"}).kernels
    absent = build_profile("sm90", capabilities=caps).kernels
    for role, kernel in FUSED.items():
        assert present[role] == kernel
        assert absent[role] == UNFUSED[role]
        assert [option.kernel for option in present.options(role)] == [kernel, UNFUSED[role]]
    assert present.select("index_topk", candidates=False) == "triton_topk_remap"
    assert present.select("index_topk", candidates=True) == UNFUSED["index_topk"]
    assert absent.select("index_topk", candidates=False) == UNFUSED["index_topk"]
    assert "triton_fused_small" in absent.reason("norm_quant")
    for architecture in ("sm100", "ascend"):
        facts = platform_facts(architecture)
        kernels = build_profile(architecture, capabilities=facts.capabilities | {"triton_fused_small"}).kernels
        assert {role: kernels[role] for role in FUSED} == {role: UNFUSED[role] for role in FUSED}
        assert kernels.select("index_topk", candidates=False) == UNFUSED["index_topk"]


def test_detection_needs_every_kernel_symbol_and_cuda_runtime(monkeypatch):
    from deepinfer.platform import detect_capabilities, platform_facts

    sm90, ascend = platform_facts("sm90"), platform_facts("ascend")
    monkeypatch.setitem(sys.modules, "flashinfer.mla", None)
    name = "superinfer.kernels.fused"
    monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(rmsnorm_fp8_quant=object(), norm_rope_cast=object()))
    assert detect_capabilities(sm90) == sm90.capabilities  # one symbol missing: Triton absent or partial
    monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(
        rmsnorm_fp8_quant=object(), norm_rope_cast=object(), topk_remap=object()))
    assert detect_capabilities(sm90) == sm90.capabilities | {"triton_fused_small"}
    assert detect_capabilities(ascend) == ascend.capabilities


def test_package_exports_kernels_only_with_triton():
    import importlib.util

    import superinfer.kernels.fused as fused

    has_triton = importlib.util.find_spec("triton") is not None
    assert all(hasattr(fused, name) == has_triton for name in ("rmsnorm_fp8_quant", "norm_rope_cast", "topk_remap"))


@pytest.fixture
def cuda():
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    torch.manual_seed(20261025)
    return torch


def _dequant(q, sf, group):
    rows, n = q.shape
    return (q.float().view(rows, n // group, group) * sf.float().unsqueeze(-1)).view(rows, n)


def _check_fp8(torch, name, q, sf, q_ref, sf_ref, group):
    fraction = (q.view(torch.uint8) != q_ref.view(torch.uint8)).float().mean().item()
    ref = _dequant(q_ref, sf_ref, group)
    error = ((_dequant(q, sf, group) - ref).abs().max() / ref.abs().max()).item()
    print(f"[fused] {name}: fp8 bytes differ {fraction:.1e} (bound {BYTE_FRACTION:.0e}), dequant error {error:.2e} (bound {FP8_STEP:.0e})")
    assert fraction <= BYTE_FRACTION and error <= FP8_STEP, name


@pytest.mark.gpu
@pytest.mark.parametrize("hidden", [1280, 4096, 5120, 7168])
@pytest.mark.parametrize("tokens", [1, 8, 33])
@pytest.mark.parametrize("round_sf", [True, False])
def test_norm_quant_matches_the_chain(cuda, hidden, tokens, round_sf):
    torch = cuda
    from superinfer.kernels.fused.norm_quant import alloc_sf, rmsnorm_fp8_quant
    from superinfer.kernels.fused.reference import per_token_cast_ref, rmsnorm_fp8_quant_ref, rmsnorm_ref

    x = (torch.randn(tokens, hidden, device="cuda") * 3).bfloat16()
    residual = torch.randn(tokens, hidden, device="cuda").bfloat16()
    weight = (torch.randn(hidden, device="cuda") * 0.1 + 1).bfloat16()
    for res, out_scale in ((residual, 1.0), (None, 1.5)):
        result = rmsnorm_fp8_quant(x, weight, 1e-6, res, out_scale, round_sf=round_sf)
        (q, sf), res_out = result if res is not None else (result, None)
        q_ref, sf_ref, res_ref = rmsnorm_fp8_quant_ref(x, weight, 1e-6, res, out_scale, round_sf=round_sf)
        assert sf.stride() == alloc_sf(tokens, hidden // 128, True, "cuda").stride()  # TMA-aligned column-major
        _check_fp8(torch, f"norm_quant h{hidden} t{tokens} round={round_sf} res={res is not None}", q, sf, q_ref, sf_ref, 128)
        if res is not None:
            assert torch.equal(res_out, res_ref)
    (q, sf) = rmsnorm_fp8_quant(x, weight, 1e-6, col_major_sf=False)
    assert sf.is_contiguous()
    ((q, sf), y), res_out = rmsnorm_fp8_quant(x, weight, 1e-6, residual, return_bf16=True)  # `_hc_pre`'s call
    y_ref, res_ref = rmsnorm_ref(x, weight, 1e-6, residual)
    assert torch.equal(res_out, res_ref)
    assert ((y.float() - y_ref.float()).abs().max() / y_ref.float().abs().max()).item() <= BF16_OUT
    _check_fp8(torch, f"norm_quant h{hidden} t{tokens} return_bf16", q, sf, *per_token_cast_ref(y, 128, True), 128)


def _cos_sin(torch, max_position, rotary_dim):
    inv = 1.0 / (10000 ** (torch.arange(0, rotary_dim, 2, device="cuda").float() / rotary_dim))
    freqs = torch.outer(torch.arange(max_position, device="cuda").float(), inv)
    return torch.cat([freqs.cos(), freqs.sin()], dim=-1).contiguous()


@pytest.mark.gpu
@pytest.mark.parametrize("tokens,heads,head_dim", [(1, 64, 512), (32, 64, 512), (5, 16, 128), (3, 4, 192), (4, 8, 64)])
@pytest.mark.parametrize("neox", [True, False])
def test_norm_rope_cast_matches_the_chain(cuda, tokens, heads, head_dim, neox):
    torch = cuda
    from superinfer.kernels.fused.reference import norm_rope_cast_ref
    from superinfer.kernels.fused.rope_cast import norm_rope_cast

    cache = _cos_sin(torch, 4096, 64)
    positions = torch.randint(0, 4096, (tokens,), device="cuda", dtype=torch.int32)
    # a strided view, as `q_b.split(...)` hands the Q side its heads
    x = torch.randn(tokens, heads * head_dim + 64, device="cuda").bfloat16()[:, : heads * head_dim].unflatten(-1, (heads, head_dim))
    weight = (torch.randn(head_dim, device="cuda") * 0.1 + 1).bfloat16()
    group = 128 if head_dim % 128 == 0 else 64
    for norm in (weight, None):
        for conjugate in (False, True):
            kw = dict(norm_weight=norm, eps=1e-6, neox=neox, conjugate=conjugate)
            y, y_ref = norm_rope_cast(x, positions, cache, **kw), norm_rope_cast_ref(x, positions, cache, **kw)
            error = ((y.float() - y_ref.float()).abs().max() / y_ref.float().abs().max()).item()
            name = f"norm_rope_cast t{tokens} {heads}x{head_dim} neox={neox} norm={norm is not None} conj={conjugate}"
            print(f"[fused] {name}: bf16 scaled error {error:.2e} (bound {BF16_OUT:.1e})")
            assert error <= BF16_OUT, name
            (q, sf), (q_ref, sf_ref) = (norm_rope_cast(x, positions, cache, group=group, **kw),
                                        norm_rope_cast_ref(x, positions, cache, group=group, **kw))
            _check_fp8(torch, name, q, sf, q_ref, sf_ref, group)
    y, y_ref = norm_rope_cast(x, norm_weight=weight), norm_rope_cast_ref(x, positions, cache[:, :0], norm_weight=weight)
    assert ((y.float() - y_ref.float()).abs().max() / y_ref.float().abs().max()).item() <= BF16_OUT  # norm alone


@pytest.mark.gpu
@pytest.mark.parametrize("rows,width,k", [(1, 512, 128), (8, 2048, 512), (32, 8192, 512), (4, 40000, 512), (3, 100, 512),
                                          (5, 4096, 2048), (2, 131072, 512)])
def test_topk_remap_matches_the_chain(cuda, rows, width, k):
    torch = cuda
    from superinfer.kernels.fused.reference import topk_ref, topk_remap_ref
    from superinfer.kernels.fused.topk import remap, topk_remap

    scores = ((torch.randperm(rows * width, device="cuda").float() - rows * width / 2) * 1e-3).view(rows, width)
    ends = torch.randint(width // 3, width + 1, (rows,), device="cuda", dtype=torch.int32)
    ends[0] = width
    if rows > 2:
        ends[1], ends[2] = 0, min(k // 2, width)  # an empty row and a row shorter than k
    page = 64
    tables = torch.stack([torch.randperm(4 * (width // page + 1), device="cuda")[: width // page + 1] for _ in range(rows)]).int()
    ids = topk_ref(scores, k, ends)
    assert torch.equal(topk_remap(scores, k, ends), ids)
    assert torch.equal(topk_remap(scores, k, ends, tables, page), topk_remap_ref(scores, k, ends, tables, page))
    assert torch.equal(remap(ids, tables, page), topk_remap_ref(scores, k, ends, tables, page))
    for segment in (2048, 8192):  # the split path, whatever the heuristic picks for this shape
        assert torch.equal(topk_remap(scores, k, ends, segment=segment), ids)


@pytest.mark.gpu
def test_topk_ties_take_the_lowest_columns_and_split_rows_replay_in_a_graph(cuda):
    torch = cuda
    from superinfer.kernels.fused.topk import topk_remap

    scores = torch.zeros(2, 10000, device="cuda")
    scores[1, 7000:] = 1.0  # 3000 tied winners for k=512: the first 512 of them
    ends = torch.full((2,), 10000, dtype=torch.int32, device="cuda")
    out = topk_remap(scores, 512, ends, segment=2048)
    assert torch.equal(out[0].long(), torch.arange(512, device="cuda"))
    assert torch.equal(out[1].long(), torch.arange(7000, 7512, device="cuda"))

    live = torch.rand(4, 32768, device="cuda")
    ends = torch.full((4,), 32768, dtype=torch.int32, device="cuda")
    expected = torch.topk(live, 512, dim=1).indices.sort(dim=1).values.int()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        topk_remap(live, 512, ends, segment=2048)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = topk_remap(live, 512, ends, segment=2048)
    for _ in range(3):  # the ticket counter must be back at zero after every replay
        captured.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(captured, expected)
