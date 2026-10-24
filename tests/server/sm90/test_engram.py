"""SM90 Engram: FP8 tables requantized from HF UE8M0/32 to FP32 1x128 scales; SM100 stays packed."""

from __future__ import annotations

import ast
import json
import types
from pathlib import Path

import pytest

from ._support import ROOT, definitions, native_module

REAL = ROOT / "tests/server/models/checkpoints/deepseek_v4_1/config.json"
V4 = "deepinfer/model_executor/models/v4_modules/"
# Largest error of one requantized element, in units of its new FP32 block scale: half the E4M3 subnormal step.
HALF_SUBNORMAL_STEP = 2.0**-10


def test_real_checkpoint_resolves_on_sm90_and_sm100_is_unchanged():
    from deepinfer.platform import build_profile

    hf = json.loads(REAL.read_text())
    assert hf["text_config"]["engram_layer_ids"] == [1, 14]
    sm90 = build_profile("sm90", checkpoint=hf).precision
    assert (sm90.expert_dtype, sm90.packed_scales, sm90.granularity, sm90.dequant_on_load) == ("fp8", False, 128, True)
    sm100 = build_profile("sm100", checkpoint=hf)
    assert (sm100.precision.packed_scales, sm100.precision.granularity, sm100.precision.dequant_on_load) == (True, 32, False)
    assert sm100.kernels == build_profile("sm100").kernels


def _function(path, name):
    tree = ast.parse((ROOT / path).read_text())
    return next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == name)


def test_sm100_engram_branches_are_untouched():
    allocate = _function(V4 + "engram.py", "allocate")
    branch = next(node for node in ast.walk(allocate) if isinstance(node, ast.If) and ast.unparse(node.test) == "reference_embedding.fp8_embed")
    assert [ast.unparse(statement) for statement in branch.body] == [
        "assert reference_embedding.n_embed_per_head % 32 == 0",
        "groups = reference_embedding.n_embed_per_head // 32",
        "assert groups % PLATFORM.fp8_sf_type.itemsize == 0",
        "num_sf_packs = groups // PLATFORM.fp8_sf_type.itemsize",
    ]
    gather = ast.unparse(_function(V4 + "engram.py", "gather_sf"))
    assert "_pack_ue8m0_to_int(self.sf) if PLATFORM.profile.precision.packed_scales else self.sf" in gather
    loader = _function("deepinfer/hugging_face/weights.py", "_load_engram_tables")
    chunk = next(node for node in ast.walk(loader) if isinstance(node, ast.For) and ast.unparse(node.target) == "start")
    native = [ast.unparse(statement) for statement in chunk.body if not isinstance(statement, ast.If)]
    assert native == [
        "stop = min(start + rows_per_chunk, valid_rows)",
        "source = row_start + start",
        "weight = weight_view[source:source + (stop - start)]",
        "param.data[start:stop].copy_(weight)",
        "sf = _ue8m0_to_fp32(scale_view[source:source + (stop - start)].to(device=param.sf.device))",
        "param.sf.data[start:stop].copy_(sf)",
    ]
    assert "row_bytes = int(table_shape[1]) * (1 if precision.packed_scales else 4)" in ast.unparse(loader)


@pytest.fixture
def torch():
    return pytest.importorskip("torch")


def _weights(monkeypatch, architecture):
    from deepinfer.platform import build_profile

    return native_module(monkeypatch, "deepinfer.hugging_face.weights", build_profile(architecture))


def _scales(torch, exponents):
    return (torch.as_tensor(exponents, dtype=torch.int32) + 127).to(torch.uint8).view(torch.float8_e8m0fnu)


def _codes(torch, rows, width, generator):
    """Every finite E4M3 byte value, shuffled into rows."""
    finite = torch.tensor([b for b in range(256) if b & 0x7F != 0x7F], dtype=torch.uint8)
    picks = torch.randint(0, len(finite), (rows, width), generator=generator)
    return finite[picks].view(torch.float8_e4m3fn)


def _dequant(torch, weight, sf, block):
    return weight.float() * sf.float().repeat_interleave(block, 1)


def test_requant_is_exact_when_groups_share_an_exponent(monkeypatch, torch):
    m = _weights(monkeypatch, "sm90")
    g = torch.Generator().manual_seed(0)
    weight = _codes(torch, 64, 256, g)
    # Small codes force the new block scale below the shared one; doubling stays exact in E4M3.
    weight[:16] = (weight[:16].float() / 8).to(torch.float8_e4m3fn)
    exponents = torch.randint(-20, 20, (64, 1), generator=g).expand(64, 8)
    scale = _scales(torch, exponents)
    q, sf = m.requantize_engram_rows(weight, scale, 128)
    assert q.dtype == torch.float8_e4m3fn and sf.dtype == torch.float32 and sf.shape == (64, 2)
    assert torch.all(sf.log2() == sf.log2().round())
    torch.testing.assert_close(_dequant(torch, q, sf, 128), _dequant(torch, weight, m.decode_weight_scales(scale), 32), rtol=0, atol=0)


def test_requant_error_is_bounded_by_half_a_subnormal_step(monkeypatch, torch):
    m = _weights(monkeypatch, "sm90")
    g = torch.Generator().manual_seed(1)
    weight = _codes(torch, 4096, 256, g)
    scale = _scales(torch, torch.randint(-12, 12, (4096, 8), generator=g))
    q, sf = m.requantize_engram_rows(weight, scale, 128)
    source = _dequant(torch, weight, m.decode_weight_scales(scale), 32)
    error = (_dequant(torch, q, sf, 128) - source).abs()
    block_sf = sf.repeat_interleave(128, 1)
    assert torch.all(error <= HALF_SUBNORMAL_STEP * block_sf)
    # Elements that stay in the E4M3 normal range of the new block scale are exact.
    normal = source.abs() >= 2.0**-6 * block_sf
    assert not torch.count_nonzero(error[normal])
    # Relative to the 128-block absolute maximum (> 224 block scales): < 2**-10 / 224 ~= 4.36e-6.
    amax = source.abs().reshape(4096, 2, 128).amax(-1).repeat_interleave(128, 1)
    relative = (error / amax).max().item()
    assert 0 < relative < HALF_SUBNORMAL_STEP / 224
    print(f"engram requant max error / block amax: {relative:.3e}")


def test_requant_zero_rows_and_finite_checks(monkeypatch, torch):
    m = _weights(monkeypatch, "sm90")
    zero = torch.zeros((3, 256), dtype=torch.float8_e4m3fn)
    q, sf = m.requantize_engram_rows(zero, _scales(torch, torch.zeros((3, 8))), 128)
    assert not torch.count_nonzero(q.float()) and torch.isfinite(sf).all() and (sf > 0).all()
    with pytest.raises(ValueError, match="NaN UE8M0"):
        m.requantize_engram_rows(zero, torch.full((3, 8), 255, dtype=torch.uint8).view(torch.float8_e8m0fnu), 128)
    nan = torch.full((3, 256), 0x7F, dtype=torch.uint8).view(torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="non-finite"):
        m.requantize_engram_rows(nan, _scales(torch, torch.zeros((3, 8))), 128)
    with pytest.raises(ValueError, match="scale shape"):
        m.requantize_engram_rows(zero, _scales(torch, torch.zeros((3, 2))), 128)


@pytest.mark.parametrize("architecture", ["sm100", "sm90"])
def test_table_loader_converts_on_sm90_and_keeps_sm100_bytes(monkeypatch, tmp_path, torch, architecture):
    from safetensors.torch import save_file

    m = _weights(monkeypatch, architecture)
    g = torch.Generator().manual_seed(2)
    name = "layers.1.engram.embed.weight"
    table = _codes(torch, 40, 256, g)
    scale = _scales(torch, torch.randint(-8, 8, (40, 8), generator=g))
    save_file({name: table, m.scale_name(name): scale}, tmp_path / "engram.safetensors")
    gran = 128 if architecture == "sm90" else 32
    # Rows 24..39 of the table, plus 8 alignment rows past its end.
    param = torch.nn.Parameter(torch.full((24, 256), 0x55, dtype=torch.uint8).view(torch.float8_e4m3fn), requires_grad=False)
    param.sf = torch.full((24, 256 // gran), 7.0)
    param.is_engram, param.row_start = True, 24
    coverage = m.HFCoverage(weight_map={name: "engram.safetensors", m.scale_name(name): "engram.safetensors"}, engram_tables={"t": name})
    assert m._load_engram_tables({"t": param}, coverage, tmp_path) == {"engram_tables": 1, "engram_rows": 16}
    if architecture == "sm100":
        assert torch.equal(param.data[:16].view(torch.uint8), table[24:].view(torch.uint8))
        assert torch.equal(param.sf[:16], m.decode_weight_scales(scale[24:]))
    else:
        q, sf = m.requantize_engram_rows(table[24:], scale[24:], 128)
        assert torch.equal(param.data[:16].view(torch.uint8), q.view(torch.uint8)) and torch.equal(param.sf[:16], sf)
    assert not torch.count_nonzero(param.data[16:].float()) and torch.equal(param.sf[16:], torch.ones((8, 256 // gran)))


def _engram_module(monkeypatch, torch, architecture):
    from deepinfer.platform import build_profile

    platform = types.SimpleNamespace(profile=build_profile(architecture), fp8_sf_type=torch.int32)
    allocated = []
    userbuffer = types.SimpleNamespace(allocate_engram=lambda **kw: allocated.append(kw) or kw)
    dist = types.SimpleNamespace(all_gather_into_tensor=lambda out, local, group: out.copy_(local))
    module = definitions(
        monkeypatch,
        V4 + "engram.py",
        {"_pack_ue8m0_to_int", "NgramEmbedding", "EngramRuntime"},
        torch=torch,
        nn=torch.nn,
        dist=dist,
        PLATFORM=platform,
        userbuffer=userbuffer,
    )
    return module, allocated


@pytest.mark.parametrize("architecture,dtype,packs", [("sm100", "int32", 2), ("sm90", "float32", 2)])
def test_gather_sf_and_allocate_follow_precision(monkeypatch, torch, architecture, dtype, packs):
    m, allocated = _engram_module(monkeypatch, torch, architecture)
    gran = 128 if architecture == "sm90" else 32
    sf = torch.exp2(torch.randint(-10, 10, (4, 256 // gran)).float())
    embedding = types.SimpleNamespace(
        sf=sf,
        engram_group=types.SimpleNamespace(size=lambda: 1),
        num_local_embeddings=4,
        n_embed_per_head=256,
        fp8_embed=True,
        max_num_tokens=8,
        num_entries_per_token=24,
    )
    gathered = m.NgramEmbedding.gather_sf(embedding)
    assert gathered.dtype == getattr(torch, dtype) and gathered.shape == (4, packs)
    if architecture == "sm90":
        assert torch.equal(gathered, sf)
    else:
        exponents = (sf.log2().int() + 127).reshape(4, 2, 4)
        expected = sum(exponents[..., i] << (8 * i) for i in range(4)).int()
        assert torch.equal(gathered, expected)
    m.EngramRuntime.allocate([embedding])
    assert allocated[-1]["num_sf_packs"] == packs and allocated[-1]["dtype"] == torch.float8_e4m3fn


@pytest.mark.parametrize("architecture,sf_shape", [("sm100", (16, 8)), ("sm90", (16, 2))])
def test_prepare_meta_fp8_sizes_engram_scales_from_precision(monkeypatch, torch, architecture, sf_shape):
    from deepinfer.platform import build_profile

    platform = types.SimpleNamespace(profile=build_profile(architecture))
    m = definitions(
        monkeypatch,
        V4 + "containers.py",
        {"prepare_meta_fp8"},
        torch=torch,
        nn=torch.nn,
        PLATFORM=platform,
        get_fp8_casting_granularity=lambda: platform.profile.precision.granularity,
    )
    model = torch.nn.Module()
    model.engram = torch.nn.Module()
    model.engram.use_fp8_embedding = True
    model.engram.embedding = torch.nn.Parameter(torch.empty((16, 256), device="meta", dtype=torch.bfloat16))
    m.prepare_meta_fp8(model)
    assert model.engram.embedding.dtype == torch.float8_e4m3fn
    assert model.engram.embedding.sf.shape == sf_shape and model.engram.embedding.sf.dtype == torch.float32
