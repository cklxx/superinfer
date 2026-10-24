from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def runtime_dependencies():
    global MissingCapability, build_profile, resolve_precision_profile
    from deepinfer.platform import MissingCapability, build_profile, resolve_precision_profile


FIXTURE = Path(__file__).parents[1] / "sm90/fixtures/checkpoint.json"
DEPLOYMENTS = [("sm100", None), ("sm90", None), ("sm90", "bf16"), ("ascend", None)]


def checkpoint():
    return json.loads(FIXTURE.read_text())


def inventories():
    yield pytest.param(False, None, None, None, id="no-checkpoint")
    for flag in (None, True, False):
        yield pytest.param(True, None, None, flag, id=f"fixture-kv-{flag}")
        for block, scale in product(((32, 32), (128, 128)), ("ue8m0", "float32", "fp32")):
            yield pytest.param(True, block, scale, flag, id=f"{block[0]}-{scale}-kv-{flag}")


@pytest.mark.parametrize("architecture,target", DEPLOYMENTS)
@pytest.mark.parametrize("has_checkpoint,block,scale,flag", inventories())
def test_old_and_new_on_checkpoint_inventory(architecture, target, has_checkpoint, block, scale, flag):
    hf = checkpoint() if has_checkpoint else None
    if hf is not None:
        if block is not None:
            hf["quantization_config"].update(weight_block_size=list(block), scale_fmt=scale)
        if flag is not None:
            hf["text_config"]["use_fp4_sparse_kv"] = flag
    try:
        old = resolve_precision_profile(architecture, hf, expert_dtype=target)
    except ValueError as error:
        with pytest.raises(ValueError) as new_error:
            build_profile(architecture, checkpoint=hf, expert_dtype=target)
        assert str(error) in str(new_error.value)
        assert type(new_error.value) is ValueError
        return
    profile = build_profile(architecture, checkpoint=hf, expert_dtype=target)
    precision, kernels, cache = profile.precision, profile.kernels, profile.cache
    assert precision.granularity == old.granularity
    assert precision.weight_block == ((1, 32) if old.granularity == 32 else (128, 128))
    assert precision.packed_scales == old.packed_gemm_scales
    assert precision.dequant_on_load == old.convert_weights
    assert profile.platform.has("cuda_runtime") == old.cuda_runtime
    assert (precision.index_dtype == "fp4") == old.index_fp4
    assert (precision.expert_dtype, precision.source_expert_dtype, precision.source_block, precision.source_scale) == (
        old.expert_dtype, old.source_expert_dtype, old.source_block, old.source_scale,
    )
    for role, name in old.kernel_names().items():
        actual = kernels.select("moe", mma=precision.mma, within_nvl=True) if role == "moe" else kernels[role]
        assert actual == name
    for mma, within_nvl in product(("fp8xfp4", "fp8xfp8", "bf16xbf16"), (False, True)):
        assert kernels.select("moe", mma=mma, within_nvl=within_nvl) == old.moe_kernel(mma, within_nvl)
    for page, candidates in product((16, 32, 64, 128), (False, True)):
        assert kernels.select("decode_index", page_size=page, candidates=candidates) == old.decode_index_kernel(page, candidates)
    for dim in (64, 128, 256):
        assert cache.index_cache_bytes(dim) == old.index_cache_bytes(dim)
    text = hf.get("text_config", {}) if hf is not None else {}
    assert (cache.main_kv == "fp4") == (False if old.convert_weights else text.get("use_fp4_sparse_kv", True))
    assert (kernels["absorb_einsum"] == "fp8_einsum_fp8_out") == (old.fused_attention and old.granularity == 32)
    assert (kernels["absorb_einsum"] == "torch_bf16_einsum") == old.convert_weights
    assert (kernels["absorb_einsum"] == "fp8_einsum_bf16_out") == (
        not old.convert_weights and not (old.fused_attention and old.granularity == 32)
    )


def assert_refusal(architecture, hf=None, target=None, *, missing=False):
    with pytest.raises(ValueError) as old_error:
        resolve_precision_profile(architecture, hf, expert_dtype=target)
    with pytest.raises(ValueError) as new_error:
        build_profile(architecture, checkpoint=hf, expert_dtype=target)
    assert str(old_error.value) in str(new_error.value)
    assert type(new_error.value) is (MissingCapability if missing else ValueError)
    if missing:
        assert str(new_error.value).startswith(f"{architecture} lacks capability 'fp4_mma': ")


@pytest.mark.parametrize("architecture,target", DEPLOYMENTS)
@pytest.mark.parametrize("key,value", [
    ("expert_dtype", "fp8"), ("quant_method", "awq"), ("weight_block_size", [64, 64]),
    ("scale_fmt", "e4m3"), ("activation_scheme", "static"),
])
def test_checkpoint_refusal_messages(architecture, target, key, value):
    hf = checkpoint()
    hf["quantization_config"][key] = value
    assert_refusal(architecture, hf, target)


@pytest.mark.parametrize("target", [None, "bf16"])
@pytest.mark.parametrize("key,value", [
    ("engram_layer_ids", [0]), ("index_head_dim", 64), ("index_n_heads", 16),
    ("hidden_size", 96), ("moe_intermediate_size", 96), ("o_lora_rank", 96),
])
def test_layout_refusal_messages(target, key, value):
    hf = checkpoint()
    hf["text_config"][key] = value
    assert_refusal("sm90", hf, target, missing=True)


@pytest.mark.parametrize("architecture,target", [
    ("sm80", None), ("sm90", "fp4"), ("sm100", "bf16"), ("ascend", "fp8"), ("sm90", "invalid"),
])
def test_platform_and_flag_refusal_messages(architecture, target):
    assert_refusal(architecture, target=target, missing=architecture == "sm90" and target == "fp4")


@pytest.mark.parametrize("key", ["quant_method", "expert_dtype", "activation_scheme", "weight_block_size", "scale_fmt"])
def test_missing_quantization_fields(key):
    hf = checkpoint()
    del hf["quantization_config"][key]
    assert_refusal("sm90", hf)


def test_missing_quantization_config():
    assert_refusal("sm90", {})
