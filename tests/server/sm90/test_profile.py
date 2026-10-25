from __future__ import annotations

import json
from pathlib import Path

import pytest

from ._support import native_module


@pytest.fixture(autouse=True)
def runtime_dependencies():
    global build_profile
    from deepinfer.platform import build_profile


FIXTURE = Path(__file__).parent / "fixtures/checkpoint.json"


@pytest.mark.parametrize(
    "architecture,target,gran,attention,moe,gate,mhc,index_bytes",
    [
        ("sm100", None, 32, "fused_norm_rope_attn_rope_cast", "fp8_fp4_mega_moe", "bf16_mega_gate", "mega_mhc", 68),
        (
            "sm90",
            None,
            128,
            "torch_sparse_attention",
            "m_grouped_fp8_fp4_gemm_nt_contiguous",
            "bf16_gemm_nt+moe_topk_gate",
            "tile_kernels.mhc",
            132,
        ),
        (
            "sm90",
            "bf16",
            128,
            "torch_sparse_attention",
            "m_grouped_bf16_gemm_nt_contiguous",
            "bf16_gemm_nt+moe_topk_gate",
            "tile_kernels.mhc",
            132,
        ),
        ("ascend", None, 32, "flash_mla", "fp8_fp4_mega_moe", "bf16_gemm_nt+moe_topk_gate", "tile_kernels.mhc", 68),
    ],
)
def test_resolution_and_exact_kernel_names(architecture, target, gran, attention, moe, gate, mhc, index_bytes):
    profile = build_profile(architecture, checkpoint=json.loads(FIXTURE.read_text()), expert_dtype=target)
    kernels = profile.kernels
    assert (profile.precision.granularity, kernels["attention"], kernels.select("moe", mma=profile.precision.mma, within_nvl=True), kernels["gate"], kernels["mhc"]) == (gran, attention, moe, gate, mhc)
    assert profile.cache.index_cache_bytes(128) == index_bytes
    assert profile.kernels.select("moe", mma="bf16xbf16", within_nvl=False) == "m_grouped_bf16_gemm_nt_contiguous"
    assert profile.kernels.select("moe", mma="fp8xfp8", within_nvl=False) == "m_grouped_fp8_fp4_gemm_nt_contiguous"


@pytest.mark.parametrize("block", [[32, 32], [128, 128]])
@pytest.mark.parametrize("scale", ["ue8m0", "float32", "fp32"])
def test_sm90_accepts_scale_inventory(block, scale):
    hf = json.loads(FIXTURE.read_text())
    hf["quantization_config"].update(weight_block_size=block, scale_fmt=scale)
    p = build_profile("sm90", checkpoint=hf)
    assert p.precision.source_block == tuple(block) and p.precision.source_scale == scale and p.precision.expert_dtype == "fp8"
    if block != [32, 32] or scale != "ue8m0":
        with pytest.raises(ValueError, match="unsupported checkpoint"):
            build_profile("sm100", checkpoint=hf)


@pytest.mark.parametrize(
    "key,value",
    [
        ("expert_dtype", "fp8"),
        ("quant_method", "awq"),
        ("weight_block_size", [64, 64]),
        ("scale_fmt", "e4m3"),
        ("activation_scheme", "static"),
    ],
)
def test_checkpoint_refusal_is_actionable(key, value):
    hf = json.loads(FIXTURE.read_text())
    hf["quantization_config"][key] = value
    with pytest.raises(ValueError, match="Export FP4"):
        build_profile("sm90", checkpoint=hf)


@pytest.mark.parametrize(
    "key,value,message",
    [
        ("engram_head_dim", 96, "engram_head_dim divisible by 128"),
        ("index_head_dim", 64, "index_head_dim=128"),
        ("index_n_heads", 16, "index_n_heads=32 or 64"),
        ("hidden_size", 96, "divisible by 128"),
    ],
)
def test_layout_refusal(key, value, message):
    hf = json.loads(FIXTURE.read_text())
    hf["text_config"][key] = value
    with pytest.raises(ValueError, match=message):
        build_profile("sm90", checkpoint=hf)


@pytest.mark.parametrize("architecture,target", [("sm80", None), ("sm90", "fp4"), ("sm100", "bf16")])
def test_bad_platform_or_flag(architecture, target):
    with pytest.raises(ValueError):
        build_profile(architecture, expert_dtype=target)


@pytest.mark.parametrize("architecture,target", [("sm100", None), ("sm90", None), ("sm90", "bf16")])
def test_hf_json_resolves_one_shared_profile(monkeypatch, architecture, target):
    pytest.importorskip("torch")
    p = build_profile(architecture, expert_dtype=target)
    module = native_module(monkeypatch, "deepinfer.hugging_face.config", p)
    if target:
        monkeypatch.setenv("DEEPINFER_SM90_EXPERT_DTYPE", target)
    else:
        monkeypatch.delenv("DEEPINFER_SM90_EXPERT_DTYPE", raising=False)
    cfg = module.load_hf_model_config(FIXTURE)
    assert cfg.gpt.profile is module.PLATFORM.profile
    assert cfg.gpt.mxfp4 == (architecture == "sm100")
    assert cfg.gpt.fp8_mlp == (target != "bf16")
    assert cfg.gpt.use_fp4_sparse_kv == (architecture == "sm100")
    assert cfg.gpt.fp8_attn and cfg.gpt.mxfp8
    assert cfg.gpt.attn_module_list[1].cfg.attn_index.index_head_dim == 128


@pytest.mark.parametrize("page", [32, 64, 128])
@pytest.mark.parametrize("candidates", [False, True])
def test_decode_kernel_selector(page, candidates):
    sm100 = build_profile("sm100")
    sm90 = build_profile("sm90")
    assert sm100.kernels.select("decode_index", page_size=page, candidates=candidates) == ("fp8_fp4_paged_sparse_mqa_logits" if candidates else "fp8_fp4_paged_mqa_logits")
    assert sm90.kernels.select("decode_index", page_size=page, candidates=candidates) == (
        "fp8_fp4_paged_mqa_logits" if page == 64 and not candidates
        else "fp8_paged_mqa_logits+candidate_gather" if page == 64
        else "torch_candidate_mqa_logits"
    )
    # With the Triton build capability every page size and candidate shape leaves torch; DeepGEMM
    # keeps the dense page-64 case.
    triton = build_profile("sm90", capabilities=sm90.platform.capabilities | {"triton_indexer"})
    assert triton.kernels.select("decode_index", page_size=page, candidates=candidates) == (
        "fp8_fp4_paged_mqa_logits" if page == 64 and not candidates else "triton_paged_mqa_logits"
    )
    assert triton.kernels.options("decode_index", page_size=page, candidates=candidates)[-1].kernel == "torch_candidate_mqa_logits"
