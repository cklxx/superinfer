# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused DeepSeek-V4 router (router.cu) behind SUPERINFER_MOE_LAYER=1.

vLLM's MoE runner calls ``route`` in place of ``GateLinear`` + the
``FusedTopKBiasRouter`` top-6. It returns ``(topk_weights fp32 [M, 6],
topk_ids int32 [M, 6])`` with the routed scale applied, as
``select_experts`` would, or None to keep vLLM's path: layers other than the
plain 384-expert sqrtsoftplus top-6 (EPLB, routing capture, hash or fused
shared slots, naive dispatch), and batches outside 1..8 BF16 rows.
"""

import os
import tempfile
from functools import cache
from pathlib import Path

import torch

_DIR = Path(__file__).resolve().parent
MAX_TOKENS, EXPERTS, HIDDEN, TOPK = 8, 384, 5120, 6
PDL = os.environ.get("SUPERINFER_MOE_ROUTER_PDL", "1") == "1"


@cache
def _ext():
    from torch.utils.cpp_extension import load

    build = Path(
        os.environ.get("SUPERINFER_MOE_BUILD")
        or Path(tempfile.gettempdir()) / "superinfer-moe-build"
    )
    build.mkdir(parents=True, exist_ok=True)
    return load(
        name="moe_layer_router",
        sources=[str(_DIR / "router.cu"), str(_DIR / "router_bind.cpp")],
        build_directory=str(build),
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++17",
            "-gencode=arch=compute_90a,code=sm_90a",
            "-gencode=arch=compute_89,code=sm_89",
        ],
    )


@cache
def _scratch(device: torch.device) -> torch.Tensor:
    # Logits plus an arrival counter that the kernel resets; layers share it
    # because they run in order on one stream.
    return torch.zeros(_ext().scratch_bytes() // 4, device=device)


def _eligible(runner) -> bool:
    from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
        FusedTopKBiasRouter,
    )

    router, gate = runner.router, runner.gate
    bias = getattr(router, "e_score_correction_bias", None)
    return (
        type(router) is FusedTopKBiasRouter
        and router.scoring_func == "sqrtsoftplus"
        and router.top_k == TOPK
        and router.renormalize
        and router._hash_indices_table is None
        and router.num_fused_shared_experts == 0
        and router.eplb_state is None
        and bias is not None
        and bias.dtype == torch.float32
        and gate is not None
        and gate.weight.dtype == torch.bfloat16
        and tuple(gate.weight.shape) == (EXPERTS, HIDDEN)
        and not runner._fse_fuse_gate
        and not runner.routed_experts.quant_method.is_monolithic
        and runner._quant_method.topk_indices_dtype in (None, torch.int32)
        and not runner.do_naive_dispatch_combine
        and runner.moe_config.pcp_size == 1
    )


def route(
    runner, hidden_states: torch.Tensor, input_ids: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor] | None:
    ok = getattr(runner, "_superinfer_router_ok", None)
    if ok is None:
        ok = runner._superinfer_router_ok = _eligible(runner)
    rows = hidden_states.shape[0]
    router = runner.router
    if (
        not ok
        or router.capture_fn is not None
        or router._routing_replay_out is not None
        or not 1 <= rows <= MAX_TOKENS
        or hidden_states.dtype != torch.bfloat16
        or not hidden_states.is_contiguous()
    ):
        return None
    bias_vl = router.bias_vl if router.image_sentinel_lo > 0 else None
    if bias_vl is not None:
        if (
            input_ids is None
            or input_ids.dtype not in (torch.int32, torch.int64)
            or input_ids.shape[0] < rows
        ):
            return None
        input_ids = input_ids.contiguous()
    else:
        input_ids = None
    weights = torch.empty(rows, TOPK, device=hidden_states.device)
    ids = torch.empty(rows, TOPK, device=hidden_states.device, dtype=torch.int32)
    _ext().fused_router(
        hidden_states, runner.gate.weight, router.e_score_correction_bias.data,
        None if bias_vl is None else bias_vl.data, input_ids,
        router.image_sentinel_lo, router.routed_scaling_factor,
        _scratch(hidden_states.device), weights, ids, PDL,
    )  # fmt: skip
    return weights, ids


def candidate(reference, vllm_config, max_rows):
    """``moe_layer_check.py --candidate`` factory: the stock layer with the
    flag on for the duration of each call (text ids, as the reference)."""
    from vllm.model_executor.layers.fused_moe.runner import moe_runner

    device = next(reference.moe.parameters()).device
    ids = torch.zeros(max_rows, dtype=torch.int64, device=device)

    def call(x):
        moe_runner._SUPERINFER_ROUTER = True
        try:
            return reference.moe(x, ids[: x.shape[0]])
        finally:
            moe_runner._SUPERINFER_ROUTER = False

    return call
