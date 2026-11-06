# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dispatch DSV4.1 mHC operations and overlap coefficient generation."""

import os
from collections.abc import Callable
from functools import cache, partial
from typing import TYPE_CHECKING, NamedTuple, cast

import torch

from vllm.config import VllmConfig
from vllm.distributed import get_tp_group
from vllm.logger import init_logger
from vllm.model_executor.kernels.mhc.tilelang import (
    mhc_fused_post_pre_delayed_tilelang,
    mhc_post_tilelang,
)
from vllm.model_executor.layers.fused_moe.moe_output import (
    MoEOutput,
    UnfinalizedMoEOutput,
)
from vllm.platforms import current_platform
from vllm.superinfer_flags import flag
from vllm.utils.deep_gemm import is_deep_gemm_supported

from .mega_mhc import (
    can_use_mega_mhc,
    mhc_shifted_post_pre_deep_gemm,
)

if TYPE_CHECKING:
    from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator

    from .cute_dsl import AllReduceMHC

logger = init_logger(__name__)


@cache
def mhc_overlap_max_tokens() -> int:
    """Largest batch of the overlap path and its fused all-reduce + mHC."""
    # GB200 TP4/FlashInfer improves through 16 tokens; larger screens tie or
    # regress. H200 TP4 improves through 144 tokens; at 192 the one-shot fused
    # all-reduce falls behind FlashInfer's two-shot one.
    return 144 if current_platform.is_device_capability(90) else 16


# The overlap path, and with it the fused all-reduce + mHC, on SM90 too,
# with DeepGEMM's SM90 TF32 prenorm.
_MHC_SM90 = flag("SUPERINFER_MHC_SM90")
# Opt-in: K splits (CTAs) of the side-stream coefficient GEMM, for a shorter
# side pair on more SMs; unset keeps compute_mhc_pre_num_splits.
_SIDE_SPLITS = int(os.environ.get("SUPERINFER_MHC_SIDE_SPLITS", "0"))
# Opt-in: the side-stream coefficient GEMM as an FP32 Triton GEMV
# (``mhc_gemv``) whose CTAs share SMs, instead of DeepGEMM's TF32 kernel,
# which holds each SM's whole smem beside the attention chain.
_SIDE_GEMV = flag("SUPERINFER_MHC_SIDE_GEMV", default_on=False)

# The fused all-reduce + mHC kernel of the overlap path, built once by
# init_mhc_all_reduce.
_all_reduce_mhc: "AllReduceMHC | None" = None


def supports_mhc_overlap(vllm_config: VllmConfig) -> bool:
    """Check kernel requirements and safety of sharing the coefficient stream."""
    config = vllm_config.model_config.hf_config
    # DeepGEMM's prenorm kernel requires K % 64 == 0, N % 8 == 0, and N <= 32.
    mix_size = config.hc_mult * (config.hc_mult + 2)
    return (
        is_deep_gemm_supported()
        and config.hidden_size % 64 == 0
        and 0 < mix_size <= 32
        and mix_size % 8 == 0
        and not vllm_config.parallel_config.use_ubatching
        and (
            current_platform.is_device_capability_family(100)
            # Hopper overlaps only behind the fused all-reduce + mHC.
            or (
                current_platform.is_device_capability(90)
                and _MHC_SM90
                and supports_mhc_all_reduce(vllm_config)
            )
        )
    )


def supports_mhc_all_reduce(vllm_config: VllmConfig) -> bool:
    parallel = vllm_config.parallel_config
    config = vllm_config.model_config.hf_config
    if (
        parallel.tensor_parallel_size != 4
        or parallel.enable_expert_parallel
        or config.hidden_size != 5120
        or config.hc_mult != 4
    ):
        return False
    # The custom all-reduce's MNNVL buffers succeed exactly when NVLink
    # multicast does, which the fused kernel's own mailbox needs too.
    comm = cast("CudaCommunicator", get_tp_group().device_communicator).ca_comm
    return comm is not None and bool(comm.mnnvl_lamport_ag_multicast_ptr)


def init_mhc_all_reduce(vllm_config: VllmConfig) -> None:
    """Build the fused all-reduce + mHC kernel the overlap path reduces with.

    Collective over the TP group, so every rank must call it, and only when
    ``supports_mhc_all_reduce`` holds.
    """
    global _all_reduce_mhc
    from .cute_dsl import AllReduceMHC

    config = vllm_config.model_config.hf_config
    _all_reduce_mhc = AllReduceMHC(
        hidden_size=config.hidden_size,
        hc_mult=config.hc_mult,
        max_num_tokens=mhc_overlap_max_tokens(),
        top_k=config.num_experts_per_tok,
        device=current_platform.current_device(),
    )
    logger.info_once(
        "DSV4.1 mHC: CuTe DSL Lamport all-reduce fused with mHC for up to %d tokens.",
        mhc_overlap_max_tokens(),
    )


class MHCStats(NamedTuple):
    """The coefficient half of ``mhc_pre_delayed_overlap`` deferred to the next
    sublayer's kernel, which must fill post, comb and next_pre on its stream
    (else ``mhc_stats_inline``) before the next boundary reads them."""

    residual: torch.Tensor  # [n, hc, hidden] bf16
    fn: torch.Tensor  # [hc * (hc + 2), hc * hidden] fp32
    hc_scale: torch.Tensor
    hc_base: torch.Tensor
    post: torch.Tensor  # [n, hc] fp32
    comb: torch.Tensor  # [n, hc * hc] fp32
    next_pre: torch.Tensor  # [n, hc] fp32
    rms_eps: float
    hc_pre_eps: float
    hc_sinkhorn_eps: float
    hc_post_mult_value: float
    sinkhorn_repeat: int
    # Compile-key fields of the stats epilogue (unused by its math).
    norm_eps: float
    use_pre_mix_in: bool


def mhc_stats_inline(req: MHCStats) -> None:
    """Fill a deferred request on the current stream with the stock kernels
    (the same compiled stats epilogue as ``mhc_pre_delayed_overlap``)."""
    from vllm.model_executor.kernels.mhc.warmup import (
        MHC_PRE_NORM_KERNEL,
        compute_mhc_pre_num_splits,
    )
    from vllm.utils.deep_gemm import tf32_hc_prenorm_gemm

    n, hc, hidden = req.residual.shape
    x = req.residual.view(n, hc * hidden)
    splits = compute_mhc_pre_num_splits(x.shape[1], n)
    mix = torch.empty((splits, n, hc * (hc + 2)), device=x.device, dtype=torch.float32)
    sqr = torch.empty((splits, n), device=x.device, dtype=torch.float32)
    tf32_hc_prenorm_gemm(x, req.fn, mix, sqr, splits)
    unused = req.residual.new_empty(n, hidden)
    MHC_PRE_NORM_KERNEL(
        mix, sqr, req.hc_scale, req.hc_base, req.residual, req.post, req.comb,
        unused, unused[0], req.post, req.next_pre, unused,
        hidden_size=hidden, rms_eps=req.rms_eps, hc_pre_eps=req.hc_pre_eps,
        hc_sinkhorn_eps=req.hc_sinkhorn_eps,
        hc_post_mult_value=req.hc_post_mult_value,
        sinkhorn_repeat=req.sinkhorn_repeat, norm_eps=req.norm_eps, hc_mult=hc,
        use_pre_mix_in=req.use_pre_mix_in, save_pre_mix=True,
        rms_numel=x.shape[1], split_mode="stats",
    )  # fmt: skip


def mhc_pre_delayed_overlap(
    residual: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    pre_mix: torch.Tensor | None = None,
    x: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    *,
    stream: torch.cuda.Stream,
    layer_input: torch.Tensor | None = None,
    defer_stats: bool = False,
    forks: list[Callable[[], None]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prepare the input on the caller stream and coefficients on another stream.

    Returns post mix, residual mix, normalized input, and next pre-mix. Only the
    input is ready on the caller stream; join stream before using coefficients.
    The caller must retain the weights and coefficient outputs until the join.
    With ``defer_stats`` the coefficients are left unwritten for an
    ``MHCStats`` request over these outputs. With ``forks`` the side-stream
    launch is appended there instead, for the caller to run later on the same
    stream; it then forks from the caller stream at that point.
    """
    from vllm.model_executor.kernels.mhc.warmup import (
        MHC_PRE_NORM_KERNEL,
        compute_mhc_pre_num_splits,
    )
    from vllm.utils.deep_gemm import tf32_hc_prenorm_gemm

    n, hc, hidden = residual.shape
    assert residual.is_contiguous() and residual.dtype == torch.bfloat16
    assert norm_weight is not None
    if x is None:
        x = residual.view(n, hc * hidden)
    assert x.is_contiguous()
    post = torch.empty((n, hc), device=residual.device, dtype=torch.float32)
    comb = torch.empty((n, hc * hc), device=residual.device, dtype=torch.float32)
    next_pre = torch.empty_like(post)
    compute_input = layer_input is None
    if layer_input is None:
        layer_input = torch.empty(
            (n, hidden), device=residual.device, dtype=torch.bfloat16
        )
    outputs = post.unsqueeze(-1), comb.view(n, hc, hc), layer_input, next_pre
    if n == 0:
        return outputs
    splits = compute_mhc_pre_num_splits(x.shape[1], n)
    side = stream != torch.cuda.current_stream() and not defer_stats
    if _SIDE_SPLITS > 0 and splits > 1 and side:
        logger.info_once(
            "SUPERINFER_MHC_SIDE_SPLITS live: side-stream mHC GEMM on %d splits.",
            _SIDE_SPLITS,
        )
        splits = _SIDE_SPLITS
    mix = torch.empty(
        (splits, n, hc * (hc + 2)), device=residual.device, dtype=torch.float32
    )
    sqr = torch.empty((splits, n), device=residual.device, dtype=torch.float32)
    epilogue = partial(
        MHC_PRE_NORM_KERNEL,
        mix,
        sqr,
        hc_scale,
        hc_base,
        residual,
        post,
        comb,
        layer_input,
        norm_weight,
        pre_mix if pre_mix is not None else post,
        next_pre,
        layer_input,  # Unused aux output in split modes.
        hidden_size=hidden,
        rms_eps=rms_eps,
        hc_pre_eps=hc_pre_eps,
        hc_sinkhorn_eps=hc_sinkhorn_eps,
        hc_post_mult_value=hc_post_mult_value,
        sinkhorn_repeat=sinkhorn_repeat,
        norm_eps=norm_eps,
        hc_mult=hc,
        use_pre_mix_in=pre_mix is not None,
        save_pre_mix=True,
        rms_numel=x.shape[1],
    )
    # Prioritize input readiness for small batches before releasing statistics.
    if compute_input and (n <= 8 or defer_stats):
        epilogue(split_mode="input")
    if defer_stats:
        logger.info_once("DSV4.1 mHC: coefficients deferred to the next sublayer.")
        return outputs

    gemm = tf32_hc_prenorm_gemm
    if _SIDE_GEMV and side:
        from .mhc_gemv import hc_prenorm_gemv

        logger.info_once(
            "SUPERINFER_MHC_SIDE_GEMV live: side mHC GEMM is the FP32 GEMV."
        )
        gemm = hc_prenorm_gemv

    def fork() -> None:
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            gemm(x, fn, mix, sqr, splits)
            epilogue(split_mode="stats")
        for tensor in (x, mix, sqr):
            tensor.record_stream(stream)

    if forks is None:
        fork()
    else:
        forks.append(fork)
    if compute_input and n > 8:
        epilogue(split_mode="input")
    return outputs


def mhc_shifted_post_pre(
    x: torch.Tensor | MoEOutput,
    residual: torch.Tensor,
    post_layer_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_pre_eps: float,
    hc_sinkhorn_eps: float,
    hc_post_mult_value: float,
    sinkhorn_repeat: int,
    pre_mix: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    capture_aux: bool = False,
    *,
    stream: torch.cuda.Stream | None = None,
    reduce_results: bool = False,
    defer_stats: bool = False,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    """Dispatch shifted post/pre to overlap, Mega-mHC, or fused TileLang.

    A MoE output left unfinalized is finalized inside the fused all-reduce.
    When stream is supplied, join it before consuming the returned coefficients.
    ``defer_stats`` (with a stream) leaves the coefficients to an ``MHCStats``
    request, as in ``mhc_pre_delayed_overlap``.
    """
    assert stream is not None or not defer_stats
    layer_input = None
    if isinstance(x, MoEOutput):
        assert _all_reduce_mhc is not None, "init_mhc_all_reduce was not called"
        assert pre_mix is not None and norm_weight is not None
        routed = x.routed
        assert isinstance(routed, UnfinalizedMoEOutput)
        assert x.shared_output is not None
        residual, layer_input = _all_reduce_mhc.finalize(
            routed.gemm2_permuted,
            routed.expert_weights,
            routed.expanded_idx_to_permuted_idx,
            x.shared_output,
            residual,
            post_layer_mix,
            comb_res_mix,
            pre_mix,
            norm_weight,
            norm_eps,
        )
        if stream is None:
            # Outside FULL graphs, compute the next mixes inline.
            stream = torch.cuda.current_stream()
    elif reduce_results:
        if stream is not None and 0 < x.shape[0] <= mhc_overlap_max_tokens():
            assert _all_reduce_mhc is not None, "init_mhc_all_reduce was not called"
            assert pre_mix is not None and norm_weight is not None
            residual, layer_input = _all_reduce_mhc(
                x,
                residual,
                post_layer_mix,
                comb_res_mix,
                pre_mix,
                norm_weight,
                norm_eps,
            )
        else:
            x = get_tp_group().all_reduce(x)
    if stream is not None:
        if layer_input is None:
            assert isinstance(x, torch.Tensor)
            residual = mhc_post_tilelang(x, residual, post_layer_mix, comb_res_mix)
        aux = (
            residual.mean(dim=1)
            if capture_aux
            else residual.new_empty(0, residual.shape[-1])
        )
        pre_outputs = mhc_pre_delayed_overlap(
            residual,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_sinkhorn_eps,
            hc_post_mult_value,
            sinkhorn_repeat,
            pre_mix=pre_mix,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            stream=stream,
            layer_input=layer_input,
            defer_stats=defer_stats,
        )
        return residual, *pre_outputs, aux

    assert isinstance(x, torch.Tensor)
    if can_use_mega_mhc(x, residual, pre_mix, norm_weight, capture_aux):
        assert pre_mix is not None and norm_weight is not None
        outputs = mhc_shifted_post_pre_deep_gemm(
            x,
            residual,
            pre_mix,
            post_layer_mix,
            comb_res_mix,
            fn,
            hc_scale,
            hc_base,
            rms_eps,
            hc_pre_eps,
            hc_post_mult_value,
            hc_sinkhorn_eps,
            sinkhorn_repeat,
            norm_weight,
            norm_eps,
        )
        return *outputs, x.new_empty(0, x.shape[1])

    return mhc_fused_post_pre_delayed_tilelang(
        x,
        residual,
        post_layer_mix,
        comb_res_mix,
        fn,
        hc_scale,
        hc_base,
        rms_eps,
        hc_pre_eps,
        hc_sinkhorn_eps,
        hc_post_mult_value,
        sinkhorn_repeat,
        pre_mix=pre_mix,
        norm_weight=norm_weight,
        norm_eps=norm_eps,
        capture_aux=capture_aux,
    )
