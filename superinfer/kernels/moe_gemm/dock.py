# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""With SUPERINFER_MOE_GEMM on, vLLM's Humming routed experts run our kernels
for decode-sized calls, reading Humming's own packed weights (no second
copy): stream.cu (the ring) for calls of SUPERINFER_MOE_GEMM_RING_TOKENS (6)
or more tokens where its kernels fit an SM, moe_gemm.cu otherwise. Set it to
9 for moe_gemm.cu only.

``HummingIndexedExperts`` builds a ``Dock`` at construction, which happens
before the profile run, so the extension build and the scratch shared by
every layer of the device are counted there. ``apply`` asks ``Dock.apply``
first; on False nothing was written and stock Humming runs. ``routed_fn``
offers the same path to a caller that owns the MoE forward. Each process
logs its first taken call per token count; under CUDA graphs that is the
capture, so the graphs replay the docked kernel.
"""

import os
from functools import cache

import torch

from superinfer.kernels.moe_gemm import moe_gemm
from vllm.logger import init_logger

logger = init_logger("vllm.superinfer.moe_gemm.dock")  # under vLLM's handler

RING_TOKENS = int(os.environ.get("SUPERINFER_MOE_GEMM_RING_TOKENS", "6"))


@cache
def _scratch(hidden, intermediate, device):
    return moe_gemm.make_scratch(hidden, intermediate, device)


@cache
def _ring_scratch(hidden, intermediate, num_experts, device):
    """stream.cu's scratch, or None if it is off or its kernels do not fit."""
    if RING_TOKENS > moe_gemm.MAX_TOKENS or hidden != moe_gemm.STREAM_HIDDEN:
        return None
    if min(moe_gemm.load_stream_extension().occupancy()) < 1:
        return None
    return moe_gemm.make_stream_scratch(hidden, intermediate, num_experts, device)


def _layout_ok(configs):
    """Humming's MXFP4 x 16-bit-activation layout, the one the kernel reads."""
    if set(configs) != {"w13", "w2"}:
        return False
    return all(
        c.a_dtype.num_bits == 16
        and str(c.b_dtype) == "float4e2m1"
        and str(c.bs_dtype) == "float8e8m0"
        and c.weight_scale_group_size == 32
        and not c.weight_scale_group_size_n
        and c.weight_scale_2_type.value == "none"
        and not c.use_fused_e8m0_scale
        and not c.has_zero_point
        and not c.has_bias
        and not c.use_packed_k_layout
        and not c.use_raw_weight
        and not c.use_flat_weight
        and not c.use_ldmatrix_dequant
        and not c.use_native_dequant
        for c in configs.values()
    )


class Dock:
    def __init__(self, moe_config, humming_configs, swiglu_limit):
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation
        from vllm.platforms import current_platform

        self.hidden = moe_config.hidden_dim
        self.intermediate = moe_config.intermediate_size_per_partition
        self.num_experts = moe_config.num_experts
        self.limit = swiglu_limit
        self.ok = (
            swiglu_limit is not None
            and _layout_ok(humming_configs)
            and current_platform.get_device_capability().to_int() in (89, 90)
            and moe_config.activation == MoEActivation.SILU
            and moe_config.in_dtype == torch.bfloat16
            and moe_config.num_local_experts == self.num_experts
            and self.intermediate == moe_gemm.INTERMEDIATE
            and self.hidden % moe_gemm.CHUNK13 == 0
            and self.hidden % moe_gemm.ROWS2 == 0
        )
        self.taken = 0
        self.last = None  # kernel of the last taken call
        self.w13_recorded = False  # whether the last apply recorded w13_done
        if self.ok:
            device = torch.device("cuda", torch.accelerator.current_device_index())
            self.scratch = _scratch(self.hidden, self.intermediate, device)
            self.forward = moe_gemm.load_extension().forward
            self.ring = _ring_scratch(
                self.hidden, self.intermediate, self.num_experts, device
            )
            if self.ring is not None:
                self.ring_forward = moe_gemm.load_stream_extension().forward

    def takes(self, hidden_states, topk_weights, topk_ids, output):
        tokens = hidden_states.size(0)
        return (
            self.ok
            and 1 <= tokens <= moe_gemm.MAX_TOKENS
            and topk_ids.numel() <= moe_gemm.MAX_SLOTS
            and topk_ids.size(-1) <= moe_gemm.MAX_TOKENS
            and hidden_states.dtype == torch.bfloat16
            and topk_ids.dtype in (torch.int32, torch.int64)
            and topk_weights.dtype == torch.float32
            and output.shape == hidden_states.shape
            and output.dtype == torch.bfloat16
            and hidden_states.is_contiguous()
            and output.is_contiguous()
            and topk_ids.is_contiguous()
            and topk_weights.is_contiguous()
        )

    def apply(
        self,
        output,
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        topk_weights,
        topk_ids,
        expert_map,
        a1q_scale,
        w13_done=None,
    ):
        """Runs the routed experts if the call fits; w13_done (torch.cuda.Event)
        is then recorded right after the W13 kernel, and ``w13_recorded`` says
        whether this call recorded it."""
        self.w13_recorded = False
        if expert_map is not None or a1q_scale is not None:
            return False
        if not self.takes(hidden_states, topk_weights, topk_ids, output):
            return False
        self.taken += 1
        tokens = hidden_states.size(0)
        ring = self.ring is not None and tokens >= RING_TOKENS
        self.last = "stream.cu" if ring else "moe_gemm.cu"
        logger.info_once(
            "SUPERINFER_MOE_GEMM dock took a call: %s, %d tokens, device %s",
            self.last,
            tokens,
            hidden_states.device,
        )
        args = (hidden_states, topk_weights, topk_ids, w1, w1_scale, w2, w2_scale)
        sizes = (self.num_experts, self.intermediate, self.limit)
        event = moe_gemm.event_handle(w13_done)
        if ring:
            *buffers, grid13, grid2 = self.ring
            self.ring_forward(
                *args,
                *buffers,
                output,
                *sizes,
                grid13,
                grid2,
                moe_gemm.PDL,
                event,
                [],
            )
        else:
            self.forward(*args, *self.scratch, output, *sizes, moe_gemm.PDL, event)
        self.w13_recorded = w13_done is not None
        return True


def routed_fn(layer):
    """fn(hidden_states, topk_weights, topk_ids, out, w13_done=None) -> bool
    for a FusedMoE layer whose weights Humming converted; False means not
    taken, untouched (and w13_done not recorded).
    """
    if getattr(layer, "humming_configs", None) is None:
        return None
    dock = Dock(layer.moe_config, layer.humming_configs, layer.moe_config.swiglu_limit)
    if not dock.ok:
        return None

    def fn(hidden_states, topk_weights, topk_ids, out, w13_done=None):
        return dock.apply(
            out,
            hidden_states,
            layer.w13_weight,
            layer.w2_weight,
            layer.w13_weight_scale,
            layer.w2_weight_scale,
            topk_weights,
            topk_ids,
            None,
            None,
            w13_done,
        )

    fn.dock = dock
    return fn


def layer_check_candidate(reference, vllm_config, max_rows):
    """superinfer/bench/moe_layer_check.py factory: the stock MoE module with
    the dock switched on for the candidate's calls only.
    """
    experts = reference.routed.quant_method.moe_kernel.fused_experts
    if not hasattr(experts, "superinfer_dock"):
        raise RuntimeError(f"{type(experts).__name__} has no superinfer dock hook")
    dock = Dock(
        experts.moe_config,
        experts.humming_configs,
        experts.activation_config.clamp_limit,
    )
    if not dock.ok:
        raise RuntimeError("the dock does not take this layer")
    text_ids = torch.zeros(
        max_rows, dtype=torch.int64, device=reference.routed.w13_weight.device
    )

    def call(x):
        taken = dock.taken
        experts.superinfer_dock = dock
        try:
            out = reference.moe(x, text_ids[: x.shape[0]])
        finally:
            experts.superinfer_dock = None
        if x.shape[0] <= moe_gemm.MAX_TOKENS and dock.taken == taken:
            raise RuntimeError(f"the dock did not take M={x.shape[0]}")
        return out

    return call
