# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Superinfer paths that would act inside a latency-specialized decode step, or
on a deployment that requests it, take the stock call unless their switch is
explicitly 1. Runs on CPU: only the hooks' decisions are exercised."""

import importlib
import importlib.util
from types import SimpleNamespace

import pytest
import torch

from vllm import superinfer_flags
from vllm.model_executor.kernels.attention.dsa import candidate_blocks
from vllm.model_executor.layers import sparse_attn_indexer
from vllm.superinfer_flags import specialized_decode_step
from vllm.v1.attention.backends.mla import sparse_swa

N6 = "SUPERINFER_INDEX_LOGITS_NEXT_N6"
TOPK = "SUPERINFER_CANDIDATE_DECODE_TOPK"
SHARE = "SUPERINFER_SHARE_MLA_PLAN"

STOCK = SimpleNamespace(additional_config={})
SPECIALIZED = SimpleNamespace(
    additional_config={"decode_backend": "latency_specialized"}
)


@pytest.fixture
def paths_on(monkeypatch):
    """The three paths on, as on SM90 by default, with no explicit switch."""
    for name in (N6, TOPK, SHARE):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(candidate_blocks, "_DECODE_TOPK", True)
    monkeypatch.setattr(candidate_blocks.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(sparse_swa, "_SHARE_MLA_PLAN", True)
    return monkeypatch


def _hooks(config) -> dict[str, bool]:
    q = torch.empty(6, 1, 32, 128)
    return {
        N6: sparse_attn_indexer.use_next_n6(torch.empty(1), None, q),
        TOPK: candidate_blocks.use_decode_topk(None, use_deep_select=False),
        SHARE: sparse_swa.share_mla_plan(config),
    }


def test_paths_act_outside_specialized_decode(paths_on):
    assert _hooks(STOCK) == {N6: True, TOPK: True, SHARE: True}


def test_paths_stand_down_for_specialized_decode(paths_on):
    # The step-time hooks take the stock call inside an executor step; the
    # metadata-time hook (built before any step) for a specialized deployment.
    assert _hooks(SPECIALIZED) == {N6: True, TOPK: True, SHARE: False}
    with specialized_decode_step():
        assert _hooks(SPECIALIZED) == {N6: False, TOPK: False, SHARE: False}


def test_explicit_switch_keeps_paths_on(paths_on):
    for name in (N6, TOPK, SHARE):
        paths_on.setenv(name, "1")
    with specialized_decode_step():
        assert _hooks(SPECIALIZED) == {N6: True, TOPK: True, SHARE: True}


@pytest.mark.parametrize("value", [None, "1"])
def test_attention_layer_paths_are_opt_in(monkeypatch, value):
    """The attention layer launch and its mHC stats act only outside executor
    steps, so on SM90 they are off unless explicitly 1."""
    from vllm.models.deepseek_v41.nvidia import flashmla

    for name in ("SUPERINFER_ATTN_LAYER", "SUPERINFER_ATTN_MHC_STATS"):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    platform = superinfer_flags.current_platform
    monkeypatch.setattr(platform, "is_device_capability", lambda cap: cap == 90)
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a: object() if name == "superinfer" else find_spec(name, *a),
    )
    try:
        importlib.reload(flashmla)
        assert flashmla._LAYER is flashmla._MHC_STATS is (value == "1")
    finally:
        monkeypatch.undo()
        importlib.reload(flashmla)
