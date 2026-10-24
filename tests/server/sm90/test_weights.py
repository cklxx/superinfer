from __future__ import annotations

import json
from pathlib import Path

import pytest

from ._support import native_module


@pytest.fixture(autouse=True)
def runtime_dependencies():
    global torch, save_file, resolve_precision_profile
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file
    from deepinfer.platform import resolve_precision_profile


def weights(monkeypatch, target=None):
    return native_module(monkeypatch, "deepinfer.hugging_face.weights", resolve_precision_profile("sm90", expert_dtype=target))


def exponent_scales(shape, exponent=127):
    return torch.full(shape, exponent, dtype=torch.uint8).view(torch.float8_e8m0fnu)


def test_fp4_all_codes_signs_and_low_nibble_order(monkeypatch):
    m = weights(monkeypatch)
    raw = torch.tensor([[i | ((15 - i) << 4) for i in range(16)]], dtype=torch.uint8)
    value = m.dequantize_checkpoint_weight(raw, exponent_scales((1, 1), 128), fp4=True)
    lut = [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6]
    expected = torch.tensor([[2 * lut[j] for i in range(16) for j in (i, 15 - i)]])
    torch.testing.assert_close(value, expected, rtol=0, atol=0)
    assert torch.signbit(value[0, 15])  # E2M1 negative zero survives decoding


@pytest.mark.parametrize("block", [(32, 32), (128, 128)])
@pytest.mark.parametrize("encoded", [True, False])
def test_dense_scale_decode_and_requant_shape(monkeypatch, block, encoded):
    m = weights(monkeypatch)
    source = torch.arange(256 * 128).reshape(256, 128).remainder(8).to(torch.float8_e4m3fn)
    sf = exponent_scales((256 // block[0], 128 // block[1]), 128) if encoded else torch.full((256 // block[0], 128 // block[1]), 2.0)
    value = m.dequantize_checkpoint_weight(source, sf, fp4=False, block=block)
    converted, scales = m.quantize_sm90_weight(value)
    assert converted.shape == (256, 128) and scales.shape == (2, 1) and scales.dtype == torch.float32
    assert torch.all(scales.log2() == scales.log2().round())
    restored = converted.float() * scales.repeat_interleave(128, 0).repeat_interleave(128, 1)
    torch.testing.assert_close(restored, value, rtol=0, atol=0)


@pytest.mark.parametrize("bad", ["shape", "nan", "negative", "wrong_dtype", "ue_nan"])
def test_invalid_scales_fail_before_copy(monkeypatch, bad):
    m = weights(monkeypatch)
    scale = torch.ones((1, 1))
    if bad == "shape":
        scale = torch.ones((2, 2))
    if bad == "nan":
        scale.fill_(float("nan"))
    if bad == "negative":
        scale.neg_()
    if bad == "wrong_dtype":
        scale = scale.to(torch.int8)
    if bad == "ue_nan":
        scale = exponent_scales((1, 1), 255)
    with pytest.raises(ValueError, match="scale"):
        m.dequantize_checkpoint_weight(torch.zeros((32, 32), dtype=torch.float8_e4m3fn), scale, fp4=False)


@pytest.mark.parametrize("shape", [(1, 1), (129, 257), (128, 128)])
def test_requant_ragged_zero_and_finite_scales(monkeypatch, shape):
    m = weights(monkeypatch)
    q, sf = m.quantize_sm90_weight(torch.zeros(shape))
    assert q.shape == shape
    assert sf.shape == tuple((d + 127) // 128 for d in shape)
    assert torch.isfinite(sf).all() and (sf > 0).all()
    assert not torch.count_nonzero(q.float())


@pytest.mark.parametrize("target", ["fp8", "bf16"])
def test_real_shard_expert_conversion_and_replica_order(monkeypatch, tmp_path, target):
    m = weights(monkeypatch, target)
    data, index, per_expert = {}, {}, []
    for expert in range(2):
        names = []
        for which in ("w1", "w3"):
            name = f"layers.0.ffn.experts.{expert}.{which}.weight"
            names.append(name)
            # Expert 0 = +1, expert 1 = +2 in each nibble.
            data[name] = torch.full((128, 64), 0x22 if expert == 0 else 0x44, dtype=torch.uint8)
            data[m.scale_name(name)] = exponent_scales((128, 4))
        per_expert.append(tuple(names))
    # Separate shards ensure aggregation does not assume w1/w3 co-residency.
    for part, (name, tensor) in enumerate(data.items()):
        shard = f"part-{part}.safetensors"
        save_file({name: tensor}, tmp_path / shard)
        index[name] = shard
    (tmp_path / m.INDEX_FILE).write_text(json.dumps({"weight_map": index}))
    p = torch.nn.Parameter(
        torch.empty((3 * 128, 256), dtype=torch.bfloat16 if target == "bf16" else torch.float8_e4m3fn), requires_grad=False
    )
    m._load_converted_experts(p, per_expert, (1, 0, 1), tmp_path, index)
    logical = p.reshape(3, 128, 256).transpose(-1, -2).float()
    if target == "fp8":
        assert p.sf.shape == (3, 2)
        sf = p.sf.reshape(3, 1, 2).transpose(-1, -2)
        logical *= sf.repeat_interleave(128, 1).repeat_interleave(128, 2)
    torch.testing.assert_close(logical, torch.tensor([2.0, 1.0, 2.0])[:, None, None].expand(3, 256, 128), rtol=0, atol=0)


@pytest.mark.parametrize("architecture", ["sm100", "sm90"])
def test_ordinary_loading_preserves_sm100_bytes(monkeypatch, tmp_path, architecture):
    profile = resolve_precision_profile(architecture)
    m = native_module(monkeypatch, "deepinfer.hugging_face.weights", profile)
    model = torch.nn.Linear(128, 128, bias=False)
    model.weight = torch.nn.Parameter(torch.empty((128, 128), dtype=torch.float8_e4m3fn), requires_grad=False)
    name = "layers.0.weight"
    raw = torch.arange(128 * 128).reshape(128, 128).remainder(8).to(torch.float8_e4m3fn)
    data = {name: raw, m.scale_name(name): exponent_scales((4, 4))}
    save_file(data, tmp_path / "weights.safetensors")
    coverage = m.HFCoverage(weight_map={key: "weights.safetensors" for key in data}, tensors={"weight": (name,)})
    packed = []
    monkeypatch.setattr(m, "set_ue8m0_sf", lambda params: packed.extend(params))
    stats = m.load_covered_params(model, coverage, hf_dir=tmp_path)
    assert stats["params"] == 1
    if architecture == "sm100":
        assert torch.equal(model.weight.view(torch.uint8), raw.view(torch.uint8))
        assert model.weight.sf.shape == (4, 4) and packed == [model.weight]
    else:
        assert model.weight.sf.shape == (1, 1) and not packed
        restored = model.weight.float() * model.weight.sf.item()
        torch.testing.assert_close(restored, raw.float(), rtol=0, atol=0)


@pytest.mark.parametrize("architecture,accepted", [("sm100", False), ("sm90", True)])
def test_shape_validator_permits_only_profile_conversion(monkeypatch, tmp_path, architecture, accepted):
    profile = resolve_precision_profile(architecture)
    m = native_module(monkeypatch, "deepinfer.hugging_face.loading", profile)
    from deepinfer.hugging_face.weights import HFCoverage

    save_file({"weight": torch.zeros((128, 128), dtype=torch.float8_e4m3fn)}, tmp_path / "shard.safetensors")
    coverage = HFCoverage(weight_map={"weight": "shard.safetensors"}, tensors={"weight": ("weight",)})
    params = {"weight": torch.nn.Parameter(torch.zeros((128, 128), dtype=torch.bfloat16))}
    if accepted:
        m.validate_hf_shapes(params, coverage, hf_dir=tmp_path)
    else:
        with pytest.raises(ValueError, match="HF dtypes"):
            m.validate_hf_shapes(params, coverage, hf_dir=tmp_path)


def test_sm100_fp4_expert_loading_is_byte_exact(monkeypatch, tmp_path):
    m = native_module(monkeypatch, "deepinfer.hugging_face.weights", resolve_precision_profile("sm100"))
    data, groups = {}, []
    for expert in range(2):
        names = []
        for which in ("w1", "w3"):
            name = f"layers.0.ffn.experts.{expert}.{which}.weight"
            names.append(name)
            data[name] = torch.full((128, 64), 0x22 if expert == 0 else 0x44, dtype=torch.int8)
            data[m.scale_name(name)] = exponent_scales((128, 4))
        groups.append(tuple(names))
    save_file(data, tmp_path / "experts.safetensors")
    key = "experts.linear1.weight"
    coverage = m.HFCoverage(weight_map={name: "experts.safetensors" for name in data}, expert_tensors={key: tuple(groups)})
    param = torch.nn.Parameter(torch.empty((2, 256, 64), dtype=torch.int8), requires_grad=False)
    param.sf = torch.empty((2, 256, 1), dtype=torch.int32)
    monkeypatch.setattr(m, "_local_expert_ids", lambda *args: {key: (1, 0)})
    stats = m._load_expert_params(object(), {key: param}, coverage, tmp_path)
    assert stats == {"expert_params": 1, "experts": 2, "expert_skipped": 0}
    assert torch.equal(param[0], torch.full((256, 64), 0x44, dtype=torch.int8))
    assert torch.equal(param[1], torch.full((256, 64), 0x22, dtype=torch.int8))
    assert torch.equal(param.sf, torch.full((2, 256, 1), 0x7F7F7F7F, dtype=torch.int32))
    assert param.mxfp4 is True
