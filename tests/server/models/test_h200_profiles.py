from __future__ import annotations

from pathlib import Path

import pytest

from superinfer.models.ports.h200 import profile_for
from superinfer.models.registry import ModelFamily


@pytest.mark.parametrize("family", [ModelFamily.GLM_5_3, ModelFamily.KIMI_K3])
def test_profile_kernels_have_matrix_sources_and_fail_without_a_build(family):
    profile = profile_for(family)
    matrix = (Path(__file__).parents[3] / "docs" / "kernels.md").read_text()
    assert len({choice.probe_key for choice in profile.kernels}) == len(profile.kernels)
    assert profile.kv_dtype == "bfloat16"
    assert not profile.prefix_reuse
    for choice in profile.kernels:
        assert f"`{choice.probe_key}`" in matrix
        with pytest.raises(RuntimeError, match=choice.probe_key.replace(".", r"\.")):
            choice.select(set())
        assert choice.select({choice.implementation}) == choice.implementation
        if choice.fallback:
            assert choice.select({choice.fallback}) == choice.fallback
            assert choice.select({choice.fallback, choice.implementation}) == choice.implementation


def test_kimi_h200_selects_documented_portable_paths_and_capacity():
    profile = profile_for(ModelFamily.KIMI_K3)
    assert (profile.max_context, profile.min_gpus) == (32768, 16)
    available = {choice.implementation for choice in profile.kernels}
    selected = profile.select(available)
    assert selected["moe.marlin_mxfp4"] == "marlin_mxfp4_w4a16"
    assert selected["kimi_k3.attn_res"] == "attn_res_triton"
    assert selected["kimi_k3.latent_moe"] == "latent_moe_allreduce_overlap"
    assert selected["flash_mla.dense_nope_576"] == "flashmla_dense_nope_576"
    assert not any("sm100" in name or "tail_fusion" in name for name in selected.values())


@pytest.mark.parametrize("ep,expected", [(False, "moe.triton_cutlass_fp8"), (True, "moe.flashinfer_cutlass_fp8")])
def test_glm_h200_moe_selection_respects_parallel_layout(ep, expected):
    profile = profile_for(ModelFamily.GLM_5_3, expert_parallel=ep)
    assert (profile.max_context, profile.min_gpus) == (1048576, 8)
    assert expected in {choice.probe_key for choice in profile.kernels}
    dispatch = next(choice for choice in profile.kernels if choice.probe_key == "moe.ep_dispatch")
    assert dispatch.fallback == (None if ep else "tp_no_dp_ep")
    attention = next(choice for choice in profile.kernels if choice.probe_key == "flashinfer.mla_sparse_sm90")
    assert attention.fallback is None  # no invented FlashMLA NoPE support


def test_profile_rejects_a_family_not_owned_by_these_ports():
    with pytest.raises(ValueError, match="No group-E H200 profile"):
        profile_for(ModelFamily.DEEPSEEK_V4_1)
