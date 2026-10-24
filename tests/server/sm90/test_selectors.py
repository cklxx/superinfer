from __future__ import annotations

import ast
import json
import types
from pathlib import Path

import pytest

from ._support import ROOT, definitions


@pytest.fixture(autouse=True)
def runtime_dependencies():
    global torch, AttrDict, PlatformGPU, build_profile
    torch = pytest.importorskip("torch")
    from deepinfer.attrdict import AttrDict
    from deepinfer.platform import PlatformGPU, build_profile


V4 = "deepinfer/model_executor/models/v4_modules/"


def expression(path, target, namespace):
    tree = ast.parse((ROOT / path).read_text())
    nodes = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Attribute) and t.attr == target for t in node.targets)
    ]
    assert nodes
    return eval(compile(ast.Expression(max(nodes, key=lambda node: node.lineno)), path, "eval"), namespace)


@pytest.mark.parametrize("architecture", ["sm100", "sm90", "ascend"])
@pytest.mark.parametrize("mma", ["fp8xfp4", "fp8xfp8", "bf16xbf16"])
def test_runtime_selector_expressions_pin_sm100_and_ascend(monkeypatch, architecture, mma):
    p = build_profile(architecture)
    platform = types.SimpleNamespace(profile=p)
    self = types.SimpleNamespace(
        mma_type=mma,
        hc_mult=4,
        hc_attn_fn=torch.empty((4, 4096), device="meta"),
        num_heads=64,
        is_sparse=True,
        has_packed_kv=True,
        einsum_out_clamp_value=None,
    )
    pg = types.SimpleNamespace(is_within_nvl_domain=lambda group: True, expert_parallel_group=lambda: object())
    values = dict(
        PLATFORM=platform,
        self=self,
        PG=pg,
        _MEGA_MHC_SPLITK_BLOCK_K=1024,
        cfg=types.SimpleNamespace(engine_type="prompt"),
        EngineType=types.SimpleNamespace(PROMPT="prompt"),
        envs=types.SimpleNamespace(DEEPINFER_BATCH_INVARIANT=False),
        gran=32,
    )
    mega = expression(V4 + "mlp.py", "use_mega_moe", values)
    gate = expression(V4 + "mlp.py", "use_mega_gate", values)
    mhc = expression(V4 + "hc.py", "use_mega_mhc", values)
    attn = expression(V4 + "attn.py", "use_fused_norm_rope_attn_rope_cast", values)
    einsum = expression(V4 + "attn.py", "use_fp8_einsum_output", values)
    assert mega == (architecture == "sm100" or (architecture == "ascend" and mma == "fp8xfp4"))
    assert gate == mhc == attn == einsum == (architecture == "sm100")
    if architecture == "sm100":
        self.hc_mult = 2
        self.num_heads = 32
        assert not expression(V4 + "hc.py", "use_mega_mhc", values)
        assert not expression(V4 + "attn.py", "use_fused_norm_rope_attn_rope_cast", values)


@pytest.mark.parametrize("architecture", ["sm100", "sm90"])
def test_linear_cast_and_native_gemm_recipe(monkeypatch, architecture):
    p = PlatformGPU()
    p.profile = build_profile(architecture)
    calls = []
    dg = types.SimpleNamespace(fp8_fp4_gemm_nt=lambda *a, **k: calls.append((a, k)))
    module = definitions(
        monkeypatch,
        "deepinfer/model_executor/layers/linear.py",
        {"get_fp8_casting_granularity", "get_fp8_cast_params", "bf16_gemm_nt", "ReplicatedLinear", "_OUTPUT_ALIGNMENT_BYTES"},
        torch=torch,
        PLATFORM=p,
        deep_gemm=dg,
        reconstruct_param=lambda value: value,
    )
    params = module.get_fp8_cast_params()
    assert params == dict(
        fmt="e4m3",
        num_per_channels=32 if architecture == "sm100" else 128,
        round_sf=True,
        use_packed_ue8m0=architecture == "sm100",
        use_tma_aligned_col_major_sf=True,
    )
    weight = torch.nn.Parameter(torch.zeros((128, 128), dtype=torch.float8_e4m3fn), requires_grad=False)
    weight.sf = torch.ones((128, 1), dtype=torch.int32) if architecture == "sm100" else torch.ones((1, 1))
    layer = module.ReplicatedLinear(128, 128, weight=weight)
    x = (torch.zeros((2, 128), dtype=torch.float8_e4m3fn), torch.ones((2, 1), dtype=p.gemm_sf_type))
    result = layer(x)
    assert result.shape == (2, 128) and calls[-1][0][0] is x
    assert calls[-1][1]["recipe"] == ((1, 1, 32) if architecture == "sm100" else (1, 128, 128))
    assert p.fp8_sf_type == torch.int32  # UE8M0 cache packing remains independent.


@pytest.mark.parametrize("architecture", ["sm100", "sm90"])
@pytest.mark.parametrize("fp8", [False, True])
def test_grouped_gemm_preserves_psum_and_uses_profile_recipe(monkeypatch, architecture, fp8):
    p = types.SimpleNamespace(profile=build_profile(architecture))
    calls = []
    dg = types.SimpleNamespace(
        m_grouped_fp8_fp4_gemm_nt_contiguous=lambda *a, **k: calls.append(("m_grouped_fp8_fp4_gemm_nt_contiguous", k)),
        m_grouped_bf16_gemm_nt_contiguous=lambda *a, **k: calls.append(("m_grouped_bf16_gemm_nt_contiguous", k)),
    )
    module = definitions(
        monkeypatch,
        V4 + "mlp.py",
        {"_grouped_gemm"},
        deep_gemm=dg,
        PLATFORM=p,
        get_fp8_casting_granularity=lambda: p.profile.precision.granularity,
    )
    module._grouped_gemm(object(), object(), object(), object(), None, fp8, False)
    name, kwargs = calls[-1]
    assert name == ("m_grouped_fp8_fp4_gemm_nt_contiguous" if fp8 else "m_grouped_bf16_gemm_nt_contiguous")
    assert kwargs["use_psum_layout"] is True and kwargs["expected_m_for_psum_layout"] is None
    if fp8:
        assert kwargs["recipe_a"] == (1, p.profile.precision.granularity)
        assert kwargs["recipe_b"] == ((1, 32) if architecture == "sm100" else (128, 128))


@pytest.mark.parametrize("architecture", ["sm100", "sm90"])
def test_moe_container_scale_adoption(monkeypatch, architecture):
    p = types.SimpleNamespace(profile=build_profile(architecture))
    calls = []

    def transform(sf, *a, **kw):
        calls.append(kw)
        return sf

    m = definitions(
        monkeypatch,
        V4 + "mlp.py",
        {"process_moe_weight"},
        torch=torch,
        nn=torch.nn,
        PLATFORM=p,
        get_fp8_casting_granularity=lambda: p.profile.precision.granularity,
        deep_gemm=types.SimpleNamespace(transform_sf_into_required_layout=transform),
    )
    original = torch.arange(2 * 128 * 128).reshape(256, 128).remainder(8).to(torch.float8_e4m3fn)
    expected = original.reshape(2, 128, 128).transpose(1, 2).float().clone()
    gran = p.profile.precision.granularity
    original.sf = torch.ones((256 // gran, 128 // gran))
    result = m.process_moe_weight(original, 2)
    assert result.shape == (2, 128, 128)
    torch.testing.assert_close(result.float(), expected, rtol=0, atol=0)
    assert calls[-1]["disable_ue8m0_cast"] == (architecture == "sm90")
    assert calls[-1]["recipe"] == (1, gran, gran)


@pytest.mark.parametrize("architecture", ["sm100", "sm90"])
def test_cache_allocation_and_metadata_share_profile(monkeypatch, architecture):
    platform = types.SimpleNamespace(profile=build_profile(architecture))
    module = definitions(
        monkeypatch, "deepinfer/worker/cache_engine.py", {"_get_qk_topk_bytes", "_get_from_attn_index_configs"}, PLATFORM=platform
    )
    cfg = AttrDict(attn_module_list=[AttrDict(cfg=AttrDict(attn_index=AttrDict(index_head_dim=128)))])
    assert module._get_qk_topk_bytes(cfg) == (68 if architecture == "sm100" else 132)
    actual = expression("deepinfer/model_executor/model_metadata_utils.py", "indexer_use_fp4", dict(PLATFORM=platform))
    assert actual == (architecture == "sm100")


@pytest.mark.parametrize("capability,architecture", [((9, 0), "sm90"), ((10, 0), "sm100"), ((10, 3), "sm100")])
def test_gpu_detection_resolves_profile_without_explicit_override(monkeypatch, capability, architecture):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: capability)
    monkeypatch.delenv("DEEPINFER_SM90_EXPERT_DTYPE", raising=False)
    p = PlatformGPU()
    assert p.profile.platform.name == architecture
    assert p.gemm_sf_type == (torch.float32 if architecture == "sm90" else torch.int32)


def test_engram_host_view_default_guard_and_precision_log():
    tree = ast.parse((ROOT / (V4 + "engram.py")).read_text())
    guard = next(
        node.test
        for node in ast.walk(tree)
        if isinstance(node, ast.If) and isinstance(node.test, ast.BoolOp) and "cuda_runtime" in ast.unparse(node.test)
    )
    for architecture in ("sm100", "sm90", "ascend"):
        for device in ("cpu", "cuda"):
            result = eval(
                compile(ast.Expression(guard), "engram.py", "eval"),
                dict(
                    PLATFORM=types.SimpleNamespace(profile=build_profile(architecture)),
                    p=types.SimpleNamespace(device=types.SimpleNamespace(type=device)),
                ),
            )
            assert result == (not (architecture != "ascend" and device == "cpu"))
    source = (ROOT / "deepinfer/model_executor/models/deepseek.py").read_text()
    assert "Precision: {PLATFORM.profile.precision}; Kernels: {PLATFORM.profile.kernels.names()}; Cache: {PLATFORM.profile.cache}; Main KV: {main_kv_dtype}" in source


def test_no_bare_gpu_architecture_decisions():
    assert all("PLATFORM.is_gpu" not in p.read_text() for p in (ROOT / V4).glob("*.py"))


def test_sm90_absorb_projection_is_deep_gemm_fp8_einsum_with_block_scales(monkeypatch):
    # DeepGEMM 1fc9c66 csrc/apis/einsum.hpp:243-247 and csrc/apis/layout.hpp:36-42: on SM90 the
    # weight SFs stay FP32 128x128 blocks, so the recipe must be (1, 128, 128), not (1, 1, 128).
    profile = build_profile("sm90")
    assert profile.kernels["absorb_einsum"] == "fp8_einsum_bf16_out"
    calls = []

    def transform_sf_into_required_layout(sf, mn, k, *, num_groups, recipe, is_sfa):
        calls.append(("transform", recipe, is_sfa))
        return sf

    def fp8_einsum(expr, a, b, d, *, recipe):
        (a_fp8, a_sf), (b_fp8, b_sf) = a, b
        _, gran_n, gran_k = recipe
        groups, rows, depth = b_fp8.shape
        assert a_sf.shape == (*a_fp8.shape[:2], depth // gran_k)
        assert b_sf.dtype == torch.float32 and b_sf.shape == (groups, rows // gran_n, depth // gran_k)
        a_value = a_fp8.float() * a_sf.repeat_interleave(gran_k, -1)
        b_value = b_fp8.float() * b_sf.repeat_interleave(gran_n, 1).repeat_interleave(gran_k, 2)
        d.copy_(torch.einsum(expr, a_value, b_value))
        calls.append(("einsum", expr, recipe, d.dtype))

    def per_token_cast(x, *, num_per_channels, use_packed_ue8m0, **_):
        assert not use_packed_ue8m0
        blocks = x.float().view(x.shape[0], -1, num_per_channels)
        sf = torch.exp2(torch.ceil(torch.log2(blocks.abs().amax(-1).clamp_min(1e-30) / 448.0)))
        return (blocks / sf.unsqueeze(-1)).to(torch.float8_e4m3fn).view_as(x), sf

    m = definitions(
        monkeypatch,
        V4 + "attn.py",
        {"V4AttentionBase"},
        torch=torch,
        nn=torch.nn,
        PLATFORM=types.SimpleNamespace(profile=profile),
        get_fp8_casting_granularity=lambda: 128,
        get_fp8_cast_params=lambda: {"num_per_channels": 128, "use_packed_ue8m0": profile.precision.packed_scales},
        deep_gemm=types.SimpleNamespace(transform_sf_into_required_layout=transform_sf_into_required_layout, fp8_einsum=fp8_einsum),
        tile_kernels=types.SimpleNamespace(quant=types.SimpleNamespace(per_token_cast=per_token_cast)),
        ReplicatedLinear=lambda *a, **kw: lambda value: value,
    )
    obj = m.V4AttentionBase.__new__(m.V4AttentionBase)
    torch.nn.Module.__init__(obj)
    obj.n_wv_group = 2
    obj.o_head_dim = 128
    obj.wv_group_dim = 128
    obj.qk_rope_head_dim = 32
    obj.use_fused_norm_rope_attn_rope_cast = False
    rotations = []
    obj.rotary_emb = lambda *a, **kw: rotations.append(kw)
    weight = torch.ones((256, 128), dtype=torch.float8_e4m3fn)
    weight.sf = torch.tensor([[2.0], [4.0]])
    source = types.SimpleNamespace(
        Wv=types.SimpleNamespace(weight=weight), out_proj=types.SimpleNamespace(weight=object()), einsum_out_clamp_value=None
    )
    obj._init_wv_o_proj(source, types.SimpleNamespace(hidden_size=128))
    assert obj.wv_weight.dtype == torch.float8_e4m3fn and not obj.use_fp8_einsum_output
    context = torch.ones((2, 2, 128), dtype=torch.bfloat16)
    result = obj._wv_and_o_proj(context, torch.arange(2))
    expected = torch.cat((torch.full((2, 128), 256.0), torch.full((2, 128), 512.0)), dim=1).bfloat16()
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    assert rotations == [{"conjugate": True}]
    assert calls == [("transform", (1, 128, 128), False), ("einsum", "bhr,hdr->bhd", (1, 128, 128), torch.bfloat16)]
