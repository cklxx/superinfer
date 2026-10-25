from __future__ import annotations

import json
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def runtime_dependencies():
    global NATIVE_FAMILY, CacheFormat, KernelOption, MissingCapability, Platform, PlatformEnum, PlatformFacts
    global build_profile, load_kernel_table, platform_facts, resolve_cache, resolve_kernels, resolve_precision
    from deepinfer.platform import (
        NATIVE_FAMILY,
        CacheFormat,
        KernelOption,
        MissingCapability,
        Platform,
        PlatformEnum,
        PlatformFacts,
        build_profile,
        load_kernel_table,
        platform_facts,
        resolve_cache,
        resolve_kernels,
        resolve_precision,
    )


ROOT = Path(__file__).parents[3]
TABLE_PATH = ROOT / "deepinfer/kernels.toml"
MINIMAL = '''schema = 1
[capabilities]
cuda_runtime = "CUDA"
fp4_mma = "FP4"
packed_ue8m0_scales = "packed scales"
fp8_block32 = "32-wide scales"
[platforms.sm90]
capabilities = ["cuda_runtime"]
[platforms.sm100]
capabilities = ["cuda_runtime", "fp4_mma", "packed_ue8m0_scales", "fp8_block32"]
[families.deepseek_v4_1]
utilities = ["helper"]
[families.deepseek_v4_1.roles.attention]
facts = []
[[families.deepseek_v4_1.roles.attention.options]]
kernel = "first"
probe = "package.first"
platforms = ["sm90", "sm100"]
'''


def checkpoint():
    return json.loads((ROOT / "tests/server/sm90/fixtures/checkpoint.json").read_text())


def table_at(tmp_path, text):
    path = tmp_path / "kernels.toml"
    path.write_text(text)
    return load_kernel_table(path)


def test_precision_expert_flag_does_not_change_kernels_or_cache():
    fp8 = build_profile("sm90", expert_dtype="fp8")
    bf16 = build_profile("sm90", expert_dtype="bf16")
    assert fp8.precision != bf16.precision
    assert (fp8.precision.mma, bf16.precision.mma) == ("fp8xfp8", "bf16xbf16")
    assert fp8.kernels == bf16.kernels
    assert fp8.cache == bf16.cache


def test_precision_source_scales_do_not_change_kernels_or_cache():
    hf = checkpoint()
    original = build_profile("sm90", checkpoint=hf)
    hf["quantization_config"].update(weight_block_size=[128, 128], scale_fmt="fp32")
    changed = build_profile("sm90", checkpoint=hf)
    assert original.precision != changed.precision
    assert original.kernels == changed.kernels
    assert original.cache == changed.cache


def test_kernel_table_does_not_change_precision_or_cache(tmp_path):
    original = build_profile("sm100")
    text = TABLE_PATH.read_text().replace(
        'probe = "flash_mla.fused_norm_rope_attn_rope_cast"\nplatforms = ["sm100"]',
        'probe = "flash_mla.fused_norm_rope_attn_rope_cast"\nplatforms = []',
        1,
    )
    changed = build_profile("sm100", table=table_at(tmp_path, text))
    assert original.kernels != changed.kernels
    assert changed.kernels["attention"] == "flash_mla"
    assert original.precision == changed.precision
    assert original.cache == changed.cache


def test_cache_flag_does_not_change_precision_or_kernels():
    hf = checkpoint()
    hf["text_config"]["use_fp4_sparse_kv"] = True
    original = build_profile("sm100", checkpoint=hf)
    hf["text_config"]["use_fp4_sparse_kv"] = False
    changed = build_profile("sm100", checkpoint=hf)
    assert original.cache != changed.cache
    assert (original.cache.main_kv, changed.cache.main_kv) == ("fp4", "fp8")
    assert original.precision == changed.precision
    assert original.kernels == changed.kernels


def test_no_platform_option_fails_at_construction(tmp_path):
    table = table_at(tmp_path, MINIMAL.replace('platforms = ["sm90", "sm100"]', 'platforms = ["sm100"]'))
    with pytest.raises(MissingCapability, match="sm90.*deepseek_v4_1.*attention"):
        build_profile("sm90", table=table)


def test_no_precision_option_fails_at_construction(tmp_path):
    table = table_at(tmp_path, MINIMAL + 'when = {index_dtype = ["fp4"]}\n')
    with pytest.raises(MissingCapability, match="sm90.*deepseek_v4_1.*attention"):
        build_profile("sm90", table=table)


@pytest.mark.parametrize("engram", [True, False])
def test_missing_fp4_capability_is_named(engram):
    hf = checkpoint()
    if engram:
        hf["text_config"]["engram_layer_ids"] = [0]
    with pytest.raises(MissingCapability, match="^sm90 lacks capability 'fp4_mma': "):
        build_profile("sm90", checkpoint=hf, expert_dtype="fp4")


def test_sm90_engram_is_a_precision_conversion_not_a_refusal():
    hf = checkpoint()
    hf["text_config"]["engram_layer_ids"] = [0]
    precision = build_profile("sm90", checkpoint=hf).precision
    assert (precision.packed_scales, precision.granularity) == (False, 128)


def test_capabilities_are_closed_and_named():
    facts = platform_facts("sm90")
    assert facts.has("cuda_runtime")
    assert not facts.has("fp4_mma")
    with pytest.raises(ValueError, match="Unknown capability.*fp4_typo"):
        facts.has("fp4_typo")
    with pytest.raises(ValueError, match="Unsupported platform.*sm80"):
        platform_facts("sm80")


def test_alternate_table_capabilities_are_checked_against_that_table(tmp_path):
    text = MINIMAL.replace('[capabilities]\n', '[capabilities]\nverify_extra = "alternate"\n', 1)
    text = text.replace('[platforms.sm90]\ncapabilities = ["cuda_runtime"]', '[platforms.sm90]\ncapabilities = ["cuda_runtime", "verify_extra"]', 1)
    table = table_at(tmp_path, text)
    facts = platform_facts("sm90", table)
    assert facts.has("verify_extra")
    assert not facts.has("fp4_mma")
    with pytest.raises(ValueError, match="Unknown capability 'not_in_table'"):
        facts.has("not_in_table")
    assert not platform_facts("sm100", table).has("verify_extra")
    with pytest.raises(ValueError, match="Unknown capability 'verify_extra'"):
        platform_facts("sm90").has("verify_extra")


@pytest.mark.parametrize("method", ["options", "select", "getitem"])
def test_unknown_role_is_key_error(method):
    kernels = build_profile("sm100").kernels
    with pytest.raises(KeyError, match="unknown"):
        if method == "getitem":
            kernels["unknown"]
        else:
            getattr(kernels, method)("unknown")


@pytest.mark.parametrize("method", ["options", "select"])
@pytest.mark.parametrize("role,facts", [
    ("attention", {"mma": "fp8xfp4"}),
    ("moe", {"mma": "fp8xfp4"}),
    ("moe", {"within_nvl": True}),
    ("moe", {}),
    ("decode_index", {"page_size": 64}),
    ("decode_index", {"page_size": 64, "candidates": False, "extra": True}),
])
def test_role_requires_exact_declared_facts(method, role, facts):
    with pytest.raises(TypeError, match=role):
        getattr(build_profile("sm100").kernels, method)(role, **facts)


def test_getitem_and_names_are_for_fact_free_roles():
    kernels = build_profile("sm100").kernels
    names = kernels.names()
    assert set(names) == {"attention", "gate", "mhc", "index", "candidate_index", "absorb_einsum", "norm_quant", "norm_rope_cast"}
    for role, kernel in names.items():
        assert kernels[role] == kernels.select(role) == kernel
    with pytest.raises(TypeError, match="moe"):
        kernels["moe"]


def test_ordered_options_availability_and_missing_match():
    kernels = build_profile("sm100").kernels
    options = kernels.options("attention")
    assert tuple(option.kernel for option in options) == (
        "fused_norm_rope_attn_rope_cast", "flash_mla", "torch_sparse_attention",
    )
    assert options[0].probe == "flash_mla.fused_norm_rope_attn_rope_cast"
    assert kernels.select("attention") == options[0].kernel
    assert kernels.select("attention", available=["torch_sparse_attention", "flash_mla"]) == "flash_mla"
    assert kernels.select("attention", available={"torch_sparse_attention"}) == "torch_sparse_attention"
    for available in ([], {"unavailable"}):
        with pytest.raises(MissingCapability, match="attention.*facts.*\\{\\}"):
            kernels.select("attention", available=available)
    assert kernels.options("moe", mma="unknown", within_nvl=False) == ()
    with pytest.raises(MissingCapability, match="moe.*mma.*unknown.*within_nvl.*False"):
        kernels.select("moe", mma="unknown", within_nvl=False)


def test_static_precision_conditions_are_stripped():
    kernels = build_profile("sm100").kernels
    assert all(option.when == () for option in kernels.options("index"))
    assert all(key not in {"index_dtype", "granularity"}
               for _, _, options in kernels.roles for option in options for key, _ in option.when)
    assert dict(kernels.options("decode_index", page_size=64, candidates=True)[0].when) == {"candidates": (True,)}


def test_precision_none_for_port_roles_and_fact_filtered_fallback(tmp_path):
    text = MINIMAL.replace("deepseek_v4_1", "port").replace("facts = []", 'facts = ["expert_parallel"]')
    text += '''when = {expert_parallel = [false]}
[[families.port.roles.attention.options]]
kernel = "fallback"
platforms = ["sm90"]
'''
    table = table_at(tmp_path, text)
    kernels = resolve_kernels(platform_facts("sm90", table), "port", None, table)
    assert kernels.select("attention", expert_parallel=False) == "first"
    assert kernels.select("attention", expert_parallel=True) == "fallback"
    assert kernels.select("attention", available={"fallback"}, expert_parallel=False) == "fallback"
    assert tuple(option.kernel for option in kernels.options("attention", expert_parallel=False)) == ("first", "fallback")
    assert table.families["port"].utilities == ("helper",)


def test_precision_none_rejected_if_family_uses_precision_even_on_other_platform(tmp_path):
    text = MINIMAL.replace('platforms = ["sm90", "sm100"]', 'platforms = ["sm100"]')
    table = table_at(tmp_path, text + 'when = {index_dtype = ["fp4"]}\n')
    with pytest.raises(ValueError, match="attention.*requires Precision"):
        resolve_kernels(platform_facts("sm90", table), NATIVE_FAMILY, None, table)


def test_tuple_precision_conditions(tmp_path):
    table = table_at(tmp_path, MINIMAL + 'when = {weight_block = [[128, 128]], source_block = [[32, 32]]}\n')
    assert build_profile("sm90", table=table).kernels["attention"] == "first"


@pytest.mark.parametrize("family", ["glm_5_3", "kimi_k3", "unknown"])
def test_port_precision_and_cache_are_owned_by_port(family):
    platform = platform_facts("sm90")
    precision = build_profile("sm90").precision
    with pytest.raises(ValueError, match="precision is owned by its port"):
        resolve_precision(platform, family)
    with pytest.raises(ValueError, match="precision is owned by its port"):
        resolve_cache(platform, family, None, precision)


def test_unknown_kernel_family(tmp_path):
    table = table_at(tmp_path, MINIMAL)
    with pytest.raises(ValueError, match="Unsupported kernel family.*unknown"):
        resolve_kernels(platform_facts("sm90", table), "unknown", None, table)


def test_derivation_uses_capabilities():
    synthetic = PlatformFacts("synthetic", platform_facts("sm100").capabilities)
    precision = resolve_precision(synthetic, NATIVE_FAMILY)
    assert precision == build_profile("sm100").precision
    assert resolve_cache(synthetic, NATIVE_FAMILY, None, precision) == CacheFormat("fp4", "fp4")
    fp8 = replace(precision, index_dtype="fp8")
    assert resolve_cache(synthetic, NATIVE_FAMILY, None, fp8) == CacheFormat("fp4", "fp8")


def test_profile_parts_are_frozen_hashable_values():
    first = build_profile("sm100", checkpoint=checkpoint())
    second = build_profile("sm100", checkpoint=checkpoint())
    first_parts = (first, first.platform, first.precision, first.kernels, first.cache,
                   first.kernels.options("attention")[0])
    second_parts = (second, second.platform, second.precision, second.kernels, second.cache,
                    second.kernels.options("attention")[0])
    for left, right in zip(first_parts, second_parts, strict=True):
        assert left is not right or isinstance(left, PlatformFacts)
        assert left == right
        assert hash(left) == hash(right)
        assert {left: "value"}[right] == "value"
        field = next(iter(left.__dataclass_fields__))
        with pytest.raises(FrozenInstanceError):
            setattr(left, field, getattr(left, field))
        assert not hasattr(left, "__dict__")
    assert KernelOption("kernel", None, ()) == KernelOption("kernel", None, ())


@pytest.mark.parametrize("enum,architecture", [("GPU", "sm100"), ("NPU", "ascend")])
def test_base_platform_profile_is_cached(enum, architecture):
    platform = Platform()
    platform.enum = PlatformEnum[enum]
    assert platform.profile == build_profile(architecture)
    assert platform.profile is platform.profile


@pytest.mark.parametrize("architecture,target", [("sm100", None), ("sm90", None), ("sm90", "bf16"), ("ascend", None)])
def test_checkpoint_rebuilds_profile_on_the_same_platform(monkeypatch, architecture, target):
    platform = Platform()
    platform.enum = PlatformEnum.NPU if architecture == "ascend" else PlatformEnum.GPU
    platform.profile = build_profile(architecture, expert_dtype=target)
    if target:
        monkeypatch.setenv("DEEPINFER_SM90_EXPERT_DTYPE", target)
    else:
        monkeypatch.delenv("DEEPINFER_SM90_EXPERT_DTYPE", raising=False)
    hf = checkpoint()
    hf["text_config"]["use_fp4_sparse_kv"] = False
    if architecture == "sm90":
        hf["quantization_config"].update(weight_block_size=[128, 128], scale_fmt="fp32")
    resolved = platform.resolve_checkpoint(hf)
    assert resolved is platform.profile
    assert resolved == build_profile(architecture, checkpoint=hf, expert_dtype=target)


@pytest.mark.parametrize("old,new,path", [
    ("schema = 1", "schema = 2", "schema"),
    ("schema = 1", "schema = true", "schema"),
    ("schema = 1", "", "schema"),
    ('capabilities = ["cuda_runtime"]', 'capabilities = ["typo"]', "platforms.sm90.capabilities"),
    ('capabilities = ["cuda_runtime"]', 'capabilities = "cuda_runtime"', "platforms.sm90.capabilities"),
    ('kernel = "first"', "", "families.deepseek_v4_1.roles.attention.options[0].kernel"),
    ('kernel = "first"', "kernel = 1", "families.deepseek_v4_1.roles.attention.options[0].kernel"),
    ('platforms = ["sm90", "sm100"]', "", "families.deepseek_v4_1.roles.attention.options[0].platforms"),
    ('platforms = ["sm90", "sm100"]', 'platforms = ["sm80"]', "families.deepseek_v4_1.roles.attention.options[0].platforms"),
    ("facts = []", "facts = []\ntyop = true", "families.deepseek_v4_1.roles.attention.tyop"),
    ('kernel = "first"', 'kernel = "first"\ntyop = true', "families.deepseek_v4_1.roles.attention.options[0].tyop"),
    ('probe = "package.first"', "probe = 1", "families.deepseek_v4_1.roles.attention.options[0].probe"),
    ('probe = "package.first"', 'probe = "package.first"\nrequires = ["typo"]', "families.deepseek_v4_1.roles.attention.options[0].requires"),
    ('probe = "package.first"', 'probe = "package.first"\nrequires = "fp4_mma"', "families.deepseek_v4_1.roles.attention.options[0].requires"),
    ("facts = []", "facts = 1", "families.deepseek_v4_1.roles.attention.facts"),
    ('utilities = ["helper"]', "utilities = [1]", "families.deepseek_v4_1.utilities"),
])
def test_loader_validation_replacement(tmp_path, old, new, path):
    with pytest.raises(ValueError) as error:
        table_at(tmp_path, MINIMAL.replace(old, new, 1))
    assert path in str(error.value)


@pytest.mark.parametrize("condition,key", [
    ('when = {typo = [true]}', "when.typo"),
    ('when = {expert_parallel = [true]}', "when.expert_parallel"),
    ('when = {granularity = 32}', "when.granularity"),
    ('when = {granularity = [{bad = 32}]}', "when.granularity"),
    ('when = "bad"', "when"),
])
def test_loader_validation_conditions(tmp_path, condition, key):
    with pytest.raises(ValueError) as error:
        table_at(tmp_path, MINIMAL + condition + "\n")
    assert f"families.deepseek_v4_1.roles.attention.options[0].{key}" in str(error.value)


def test_loader_ignores_probe_docs_and_default_is_cached(tmp_path):
    text = MINIMAL + '''
[docs.deepseek_v4_1]
heading = "metadata"
[[probe]]
family = "deepseek_v4_1"
key = "package.first"
'''
    table = table_at(tmp_path, text)
    assert table == table_at(tmp_path, MINIMAL)
    assert load_kernel_table() is load_kernel_table()
    with pytest.raises(TypeError):
        table.platforms["new"] = platform_facts("sm90")
    with pytest.raises(TypeError):
        table.families[NATIVE_FAMILY].roles["new"] = table.families[NATIVE_FAMILY].roles["attention"]
