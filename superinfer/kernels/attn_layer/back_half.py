# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Back half of a DeepSeek V4.1 attention layer at decode in one launch
(DESIGN.md §4.5 step 1): sparse MLA + combine + inverse RoPE + ``wo_a`` (FP8
weights, not vLLM's load-time bf16) + ``wo_b``, both W8A16 as Humming runs
``wo_b`` on SM90 (``back_half.cu``); then vLLM's own TP all-reduce.

With SUPERINFER_ATTN_BACK_HALF=1, vLLM's FlashMLA layer calls
``forward_mqa`` and ``o_proj`` here: its front half (projections, Q RoPE + KV
insert, compressor, indexer) runs unchanged and the kernel replaces FlashMLA,
``wo_a`` and ``wo_b``. ``forward`` is the same path as a
``superinfer/bench/attn_layer_check.py`` candidate
(``superinfer.kernels.attn_layer.back_half:forward``). Weights are repacked
once a layer; both repacks are exact (checked), so only accumulation order
differs from vLLM.

With SUPERINFER_ATTN_LAYER=1 the launch also runs the front half on the
layers without a compressor or indexer (DESIGN.md §4.5 step 2):
``fused_wqa_wkv``, the q / kv RMSNorm, ``wq_b`` and the SWA insert, so the
whole layer is one launch plus the all-reduce (``layer_forward``; harness
candidate ``forward_layer``). With SUPERINFER_ATTN_INDEXER=1 as well, so do
the candidate-consuming indexer layers (24, 28, 32, 36): the launch also runs
their indexer (``takes_layer``; harness candidate ``forward_layer_index``).
"""

import os
import tempfile
from contextlib import contextmanager
from functools import cache
from pathlib import Path

import torch

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.logger import init_logger

logger = init_logger("vllm.superinfer.attn_layer.back_half")  # under vLLM's handler

_DIR = Path(__file__).resolve().parent
MAX_TOKENS = 8
PROF_POINTS = 17
# Rows above which a decode batch takes the fallback (0 forces it).
kernel_max_tokens = MAX_TOKENS
HEADS, HEAD_DIM, NOPE = 16, 512, 448
MAX_CHUNKS = 16
Z, HIDDEN = 2048, 5120
Q_LORA = 1280
QKV = Q_LORA + HEAD_DIM
# The kernel's mHC coefficient task: column splits, mixes (hc 4), and the
# DSV4.1 constants it bakes in (MHCStats' rms_eps, hc_pre_eps,
# hc_sinkhorn_eps, hc_post_mult_value, sinkhorn_repeat).
MHC_SPLITS, MHC_MIX = 16, 24
MHC_CONSTANTS = (1e-20, 1e-6, 1e-6, 2.0, 20)
# The in-launch indexer: 32 x 128 index heads, 2048 candidate blocks of 8.
I_HEADS, I_DIM, I_SLOTS = 32, 128, 2048 * 8
# Candidate consumers take the launch on rows longer than this many tokens,
# else the back-half fallback: the shortest context where the launch measured
# faster (H200 run 12, layers 24 and 28: about 151 against 157 us at 131K
# tokens). Eager steps read the host metadata; a CUDA graph captures the
# launch and the fallback under IF nodes and the longest row picks one on the
# device at replay. SUPERINFER_ATTN_LAYER_INDEX_MIN_LEN (tokens) overrides.
LAYER_INDEX_MIN_TOKENS = int(
    os.environ.get("SUPERINFER_ATTN_LAYER_INDEX_MIN_LEN", 131_072)
)


@cache
def _ext():
    from torch.utils.cpp_extension import load

    build = Path(
        os.environ.get("SUPERINFER_ATTN_BUILD")
        or Path(tempfile.gettempdir()) / "superinfer-attn-build"
    )
    build.mkdir(parents=True, exist_ok=True)
    return load(
        name="attn_back_half",
        sources=[str(_DIR / "back_half.cu")],
        build_directory=str(build),
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++17",
            "-gencode=arch=compute_90a,code=sm_90a",
            "-gencode=arch=compute_89,code=sm_89",
        ],
        verbose=os.environ.get("SUPERINFER_ATTN_VERBOSE") == "1",
    )


def requant_exact(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """bf16 [N, K] holding e4m3 * 2^e per 32 columns (an MXFP8 weight
    dequantized) -> e4m3 bytes [N, K] and e8m0 bytes [N, K / 32].

    The smallest power of two that keeps a group within 448 only shifts each
    value's exponent up, so the round trip is exact; it is checked anyway.
    """
    n, k = w.shape
    g = w.float().view(n, k // 32, 32)
    amax = g.abs().amax(-1, keepdim=True)
    e = torch.where(
        amax > 0, torch.ceil(torch.log2(amax / 448)), torch.zeros_like(amax)
    )
    e = e.clamp(-127, 127)
    q = (g / torch.exp2(e)).to(torch.float8_e4m3fn)
    back = (q.float() * torch.exp2(e)).view(n, k)
    if not torch.equal(back.to(torch.bfloat16), w) or not torch.equal(back, w.float()):
        raise ValueError("weight is not exactly MXFP8 representable")
    return q.view(n, k).view(torch.uint8), (e + 127).to(torch.uint8).view(n, k // 32)


def _fragment_bytes(device) -> tuple[torch.Tensor, torch.Tensor]:
    """(row, col) inside a 16 x 32 block of the 16 bytes each lane of a warp
    holds for one 32-column group: the e4m3 of its two m16n8k16 A fragments
    (bf16 after the in-register dequant)."""
    lane = torch.arange(32, device=device)[:, None]
    byte = torch.arange(16, device=device)[None, :]
    g, c = lane // 4, lane % 4
    step, i = byte // 8, byte % 8
    row = g + 8 * ((i >> 1) & 1)
    col = 16 * step + 2 * c + (i & 1) + 8 * (i >> 2)
    return row, col


def pack_tiles(q: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
    """Per 16-row tile: [K / 32 groups][32 lanes][16 B] fragment bytes, then
    [K / 32][16 rows] e8m0 scales, tile after tile."""
    n, k = q.shape
    row, col = _fragment_bytes(q.device)
    t = q.view(n // 16, 16, k // 32, 32).permute(0, 2, 1, 3)  # [tile, grp, 16, 32]
    vals = t[:, :, row, col]  # [tile, grp, 32 lanes, 16 B]
    scales = e.view(n // 16, 16, k // 32).permute(0, 2, 1)  # [tile, grp, 16]
    return (
        torch.cat([vals.reshape(n // 16, -1), scales.reshape(n // 16, -1)], dim=1)
        .contiguous()
        .view(-1)
    )


def dense_weight(apply, k: int, device) -> torch.Tensor:
    """A linear's weight as bf16 [N, k], read back through its own kernel
    ``apply`` (Humming repacks wo_b at load): a one-hot input row makes each
    output row one weight column, exact in bf16."""
    eye = torch.eye(k, dtype=torch.bfloat16, device=device)
    return apply(eye).t().contiguous()


class _Workspace:
    def __init__(self, device):
        self.f32 = torch.empty(
            MAX_TOKENS * MAX_CHUNKS * HEADS * (HEAD_DIM + 2)
            + MHC_SPLITS * MAX_TOKENS * (MHC_MIX + 1),
            dtype=torch.float32,
            device=device,
        )
        # orot, z, then the front half's qkv and q, the indexer's q and weights
        self.bf16 = torch.empty(
            MAX_TOKENS * (2 * HEADS * HEAD_DIM + Z + QKV + I_HEADS * I_DIM + I_HEADS),
            dtype=torch.bfloat16,
            device=device,
        )
        # the indexer's row logits and folded head weights, its e4m3 q
        self.idx_f32 = torch.empty(
            MAX_TOKENS * (I_SLOTS + I_HEADS), dtype=torch.float32, device=device
        )
        self.idx_u8 = torch.empty(
            MAX_TOKENS * I_HEADS * I_DIM, dtype=torch.uint8, device=device
        )
        self.counters = torch.zeros(64, dtype=torch.int32, device=device)


@cache
def _workspace(device: torch.device) -> _Workspace:
    return _Workspace(device)


def install(attn) -> None:
    """Repack this layer's wo_a / wo_b and build the kernel and workspace
    once (idempotent), before any graph capture."""
    if getattr(attn, "_bh_wa", None) is not None:
        return
    assert attn.n_local_heads == HEADS and attn.head_dim == HEAD_DIM
    assert attn.n_local_groups * attn.o_lora_rank == Z
    assert attn.gemm_rs is None and attn.wo_b.bias is None
    wa = attn.wo_a.weight.data
    assert wa.dtype == torch.bfloat16 and wa.shape == (
        Z,
        HEADS // attn.n_local_groups * HEAD_DIM,
    )

    _ext()
    _workspace(wa.device)
    attn._bh_wa = pack_tiles(*requant_exact(wa))
    attn._bh_wb = _packed_readback(attn.wo_b, Z, wa.device)


def _packed_readback(layer, k: int, device) -> torch.Tensor:
    """A Humming MXFP8 linear's weight, read back and checked against its own
    kernel on a random input, as packed tiles."""

    def apply(x):
        return layer.quant_method.apply(layer, x, None)

    w = dense_weight(apply, k, device)
    x = torch.randn(MAX_TOKENS, k, dtype=torch.bfloat16, device=w.device)
    want = apply(x).float()
    err = ((x.float() @ w.float().t() - want).norm() / want.norm()).item()
    if not err < 1e-2:
        raise ValueError(f"readback disagrees with vLLM's kernel: rel {err:.3g}")
    return pack_tiles(*requant_exact(w))


def takes_layer(attn) -> bool:
    """Whether the front half runs in the launch: no compressor, and no
    indexer or one the in-launch indexer takes (a candidate consumer)."""
    if attn.compressor is not None:
        return False
    if attn.indexer is None:
        return True
    from superinfer.kernels.attn_layer import indexer

    ix = attn.indexer
    return (
        indexer.takes(ix.indexer_op)
        and ix.indexer_weights_dtype == torch.float32
        and ix.n_head == I_HEADS
        and ix.indexer_op.topk_indices_buffer.data_ptr()
        == attn.topk_indices_buffer.data_ptr()
    )


def install_front(attn) -> None:
    """``install`` plus fused_wqa_wkv and wq_b, for the front half, and the
    indexer's wq_b where there is one."""
    install(attn)
    if getattr(attn, "_bh_wqkv", None) is not None:
        return
    assert attn.q_lora_rank == Q_LORA and takes_layer(attn)
    device = attn._bh_wa.device
    if attn.indexer is not None:
        wproj = attn.indexer.weights_proj
        assert wproj.weight.dtype == torch.bfloat16 and wproj.bias is None
        attn._bh_widx = _packed_readback(attn.indexer.wq_b, Q_LORA, device)
    attn._bh_wqkv = _packed_readback(attn.fused_wqa_wkv, HIDDEN, device)
    attn._bh_wqb = _packed_readback(attn.wq_b, Q_LORA, device)


def launch(
    q: torch.Tensor | None,
    swa_cache: torch.Tensor,
    swa_indices: torch.Tensor,
    swa_lens: torch.Tensor,
    compressed: tuple | None,
    sink: torch.Tensor,
    scale: float,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    wa: torch.Tensor,
    wb: torch.Tensor,
    out: torch.Tensor,
    prof: torch.Tensor | None = None,
    early_weights: bool = False,
    front: tuple | None = None,
    mhc_stats: tuple | None = None,
    index: tuple | None = None,
) -> torch.Tensor:
    """Run the kernel; ``compressed`` = (cache, local top-k, token_to_req,
    block_table, is_valid_token) or None on window-only layers. Writes and
    returns the unreduced bf16 [T, 5120]. ``prof``, int64 [num_SMs, 17, 2],
    receives each CTA's (globaltimer ns, clock64) at the stage marks;
    ``early_weights`` (experiment) issues the SM90 weight copies at kernel
    start instead of after the CTA's MLA tasks.

    ``front`` = (hidden_states, packed fused_wqa_wkv, packed wq_b, q_norm
    weight, kv_norm weight, eps, slot_mapping) runs the front half too, with
    ``q`` None: it writes this step's SWA records and computes Q.

    ``mhc_stats`` = (residual bf16 [T, 4, 5120], fn fp32 [24, 20480],
    hc_scale [3], hc_base [24], post [T, 4], comb [T, 16], next_pre [T, 4],
    ...) as ops/mhc.MHCStats, with ``front`` only: the launch also computes
    the next sublayer's mHC coefficients (vLLM's ``mhc_pre_delayed_overlap``
    side work, FP32, MHC_CONSTANTS) into post / comb / next_pre.

    ``index`` = (packed indexer wq_b, weights_proj, indexer cos_sin_cache,
    weight scale, indexer K cache, its block table, rows per block-table
    row, row lengths, candidate blocks) also runs a candidate-consuming
    indexer (with ``front``): it writes ``compressed``'s top-k rows itself."""
    t = (q if front is None else front[0]).shape[0]
    assert 1 <= t <= MAX_TOKENS
    ws = _workspace(swa_cache.device)
    cmp = compressed if compressed is not None else (None,) * 5
    fr: tuple = (None,) * 6 + (0.0,)
    if front is not None:
        x, wqkv, wqb, q_norm_w, kv_norm_w, eps, slot_mapping = front
        fr = (x, wqkv, wqb, q_norm_w, kv_norm_w, slot_mapping, eps)
    ms = (None,) * 7 if mhc_stats is None else tuple(mhc_stats)[:7]
    ix: tuple = (None,) * 3 + (0.0, None, None, 1, None, None, None, None)
    if index is not None:
        assert front is not None and compressed is not None
        ix = (*index, ws.idx_f32, ws.idx_u8)
    _ext().run(
        q,
        swa_cache,
        swa_indices.view(t, -1),
        swa_lens,
        *cmp,
        sink,
        scale,
        positions,
        cos_sin_cache,
        wa,
        wb,
        ws.f32,
        ws.bf16,
        ws.counters,
        out,
        t,
        prof,
        early_weights,
        *fr,
        *ix,
        *ms,
    )
    return out


def _run_layer(attn, q, positions, md, out) -> bool:
    """Run the kernel if this is a pure-decode batch it takes; else False."""
    swa = md[attn.swa_cache_layer.prefix]
    t = swa.num_decode_tokens
    if swa.num_prefills or not 1 <= q.shape[0] == t <= kernel_max_tokens:
        return False
    compressed = None
    if attn.compress_ratio != 0:
        cmd = md[attn.compressed_cache_prefix]
        cache_ = attn._compressed_kv_cache()
        assert cmd.block_size // attn.compress_ratio == cache_.shape[1]
        compressed = (
            cache_,
            attn.topk_indices_buffer[:t],
            swa.token_to_req_indices,
            cmd.block_table[: swa.num_decodes],
            swa.is_valid_token[:t],
        )
    launch(
        q,
        attn.swa_cache_layer.kv_cache,
        swa.decode_swa_indices[:t],
        swa.decode_swa_lens[:t],
        compressed,
        attn.attn_sink,
        attn.scale,
        positions[:t],
        attn.rotary_emb.cos_sin_cache,
        attn._bh_wa,
        attn._bh_wb,
        out,
    )
    return True


def _partial(attn_out: torch.Tensor) -> torch.Tensor:
    """The unreduced [T, 5120] wo_b output, kept in the front of the attention
    output buffer between ``forward_mqa`` and ``o_proj``."""
    t = attn_out.shape[0]
    return attn_out.view(-1)[: t * HIDDEN].view(t, HIDDEN)


def forward_mqa(attn, q, kv, positions, output) -> None:
    """``forward_mqa`` of a FlashMLA layer with ``use_back_half``: the
    kernel on pure-decode batches of at most ``kernel_max_tokens`` rows, else
    vLLM's attention and o_proj without the reduce. Either way the next
    ``o_proj`` reads the result, so a captured graph never mixes the two."""
    from vllm.forward_context import get_forward_context
    from vllm.models.deepseek_v4.nvidia.ops.o_proj import deep_gemm_fp8_o_proj

    install(attn)
    md = get_forward_context().attn_metadata
    if md is not None and _run_layer(attn, q, positions, md, _partial(output)):
        return
    attn._forward_mqa(q, kv, positions, output)
    _partial(output).copy_(
        deep_gemm_fp8_o_proj(
            output[:, : attn.n_local_heads],
            positions,
            attn.rotary_emb.cos_sin_cache,
            attn.wo_a,
            lambda z: attn.wo_b.quant_method.apply(attn.wo_b, z, None),
            n_groups=attn.n_local_groups,
            heads_per_group=attn.n_local_heads // attn.n_local_groups,
            nope_dim=attn.nope_head_dim,
            rope_dim=attn.rope_head_dim,
            o_lora_rank=attn.o_lora_rank,
            einsum_recipe=attn._einsum_recipe,
            tma_aligned_scales=attn._tma_aligned_scales,
        )
    )


def o_proj(attn, attn_out: torch.Tensor) -> torch.Tensor:
    """``_o_proj`` with ``use_back_half``: the TP all-reduce wo_b would do."""
    from vllm.distributed import tensor_model_parallel_all_reduce

    partial = _partial(attn_out)
    if attn.wo_b.reduce_results and attn.wo_b.tp_size > 1:
        return tensor_model_parallel_all_reduce(partial)
    return partial


def forward(attn, positions: torch.Tensor, hidden_states: torch.Tensor):
    """Harness candidate: vLLM's ``forward`` as SUPERINFER_ATTN_BACK_HALF=1
    runs it."""
    install(attn)
    before, attn.use_back_half = attn.use_back_half, True
    try:
        return type(attn).forward(attn, positions, hidden_states)
    finally:
        attn.use_back_half = before


def forward_fallback(attn, positions: torch.Tensor, hidden_states: torch.Tensor):
    """Harness candidate: ``forward`` with the batch on the fallback, as
    prefill and mixed batches run."""
    global kernel_max_tokens
    kernel_max_tokens = 0
    try:
        return forward(attn, positions, hidden_states)
    finally:
        kernel_max_tokens = MAX_TOKENS


def _index_args(attn, t: int, md) -> tuple | None:
    """``launch``'s ``index`` from the indexer's decode metadata, or None: a
    batch the kernel does not take, or rows too short to pay (``indexer.
    long_rows`` at ``LAYER_INDEX_MIN_TOKENS``, which also covers vLLM's
    short-context fill, where no candidates are written)."""
    from superinfer.kernels.attn_layer import indexer

    ix = attn.indexer
    im = md[ix.k_cache.prefix]
    d = im.decode
    if (
        im.num_prefills
        or d is None
        or d.requires_padding
        or im.num_decode_tokens != t
        or not indexer.long_rows(im, ix.compress_ratio, LAYER_INDEX_MIN_TOKENS)
    ):
        return None
    lens = d.seq_lens
    rows_per_req = 1 if lens.dim() == 1 else lens.shape[1]
    lens = lens.reshape(-1)
    if lens.numel() != t:
        return None
    op = ix.indexer_op
    return (
        attn._bh_widx,
        ix.weights_proj.weight.data,
        attn.indexer_rotary_emb.cos_sin_cache,
        ix.softmax_scale * ix.n_head**-0.5,
        op.k_cache.kv_cache,
        d.block_table,
        rows_per_req,
        lens,
        op.candidate_blocks[:t],
    )


def _takes_batch(swa, t: int) -> bool:
    return not swa.num_prefills and 1 <= t == swa.num_decode_tokens <= kernel_max_tokens


def _run_front_layer(attn, positions, hidden_states, md, out, mhc_stats) -> bool:
    """Run the whole layer as one launch if this is a pure-decode batch it
    takes; else False."""
    swa = md[attn.swa_cache_layer.prefix]
    t = hidden_states.shape[0]
    if not _takes_batch(swa, t):
        return False
    index = None
    if attn.indexer is not None:
        index = _index_args(attn, t, md)
        if index is None:
            return False
    compressed = None
    if attn.compress_ratio != 0:
        cmd = md[attn.compressed_cache_prefix]
        compressed = (
            attn._compressed_kv_cache(),
            attn.topk_indices_buffer[:t],
            swa.token_to_req_indices,
            cmd.block_table[: swa.num_decodes],
            swa.is_valid_token[:t],
        )
    launch(
        None,
        attn.swa_cache_layer.kv_cache,
        swa.decode_swa_indices[:t],
        swa.decode_swa_lens[:t],
        compressed,
        attn.attn_sink,
        attn.scale,
        positions[:t],
        attn.rotary_emb.cos_sin_cache,
        attn._bh_wa,
        attn._bh_wb,
        out,
        front=(
            hidden_states,
            attn._bh_wqkv,
            attn._bh_wqb,
            attn.q_norm.weight.data,
            attn.kv_norm.weight.data,
            attn.eps,
            swa.slot_mapping[:t],
        ),
        index=index,
        mhc_stats=mhc_stats,
    )
    if index is not None:
        logger.info_once("SUPERINFER_ATTN_INDEXER: the layer launch runs the indexer")
    return True


def _device_branch(attn, t: int, md) -> tuple | None:
    """Under graph capture, for an indexer layer's batch the launch takes:
    the (long, short) device flags that pick the launch or the fallback at
    replay (``indexer.long_rows_on_device``); else None."""
    from superinfer.kernels.attn_layer import indexer

    if attn.indexer is None or not torch.cuda.is_current_stream_capturing():
        return None
    if not _takes_batch(md[attn.swa_cache_layer.prefix], t):
        return None
    index = _index_args(attn, t, md)
    if index is None:
        return None
    logger.info_once(
        "SUPERINFER_ATTN_INDEXER: the graph picks the layer launch past %d tokens "
        "on the device",
        LAYER_INDEX_MIN_TOKENS,
    )
    lens = index[7]
    return indexer.long_rows_on_device(
        lens, attn.indexer.compress_ratio, LAYER_INDEX_MIN_TOKENS
    )


@eager_break_during_capture
def _layer_partial(attn, positions, hidden_states, out, mhc_stats=None) -> None:
    """The unreduced layer output into ``out``: the one launch on a
    pure-decode batch it takes, else vLLM's own layer with the back-half
    path for its attention. A captured graph sees one or the other, except
    on the indexer layers, where it holds both under IF nodes and the
    longest row picks (``_device_branch``). ``mhc_stats`` (see ``launch``)
    is filled either way: by the launch, else by vLLM's own kernels on this
    stream."""
    from superinfer.kernels.attn_layer import indexer
    from vllm.forward_context import get_forward_context

    install_front(attn)
    md = get_forward_context().attn_metadata
    branch = md is not None and _device_branch(attn, hidden_states.shape[0], md)
    if not branch:
        _layer_body(attn, positions, hidden_states, out, mhc_stats, md)
        return
    long, short = branch
    count = indexer.pick_counter(f"layer:{attn.layer_id}")
    before = attn.use_indexer_kernel
    with body_streams(attn):
        with indexer.graph_branch(long):
            _layer_body(attn, positions, hidden_states, out, mhc_stats, md)
            if count is not None:
                count[0] += 1
        # vLLM's own indexer, as on an eager step below the threshold
        attn.use_indexer_kernel = False
        try:
            with indexer.graph_branch(short):
                _layer_body(attn, positions, hidden_states, out, mhc_stats, None)
                if count is not None:
                    count[1] += 1
        finally:
            attn.use_indexer_kernel = before


@cache
def _branch_streams(device: int, n: int) -> list[torch.cuda.Stream]:
    return [torch.cuda.Stream(device) for _ in range(n)]


@contextmanager
def body_streams(attn):
    """VLLM's multi-stream GEMMs in the IF-node bodies on aux streams of
    their own: the layers' shared ``aux_stream_list`` already joined the
    outer capture, and a fork to it from a body merges two capture
    sequences."""
    streams = attn.aux_stream_list
    if streams is not None:
        attn.aux_stream_list = _branch_streams(
            torch.accelerator.current_device_index(), len(streams)
        )
    try:
        yield
    finally:
        attn.aux_stream_list = streams


def _layer_body(attn, positions, hidden_states, out, mhc_stats, md) -> None:
    """``_layer_partial`` without the device branch; ``md`` None takes the
    fallback."""
    from vllm.models.deepseek_v41.nvidia.ops.mhc import mhc_stats_inline

    stats = mhc_stats
    if stats is not None and tuple(stats[7:12]) != MHC_CONSTANTS:
        stats = None
    took = md is not None and _run_front_layer(
        attn, positions, hidden_states, md, out, stats
    )
    if mhc_stats is not None and took and stats is not None:
        logger.info_once(
            "SUPERINFER_ATTN_MHC_STATS: the layer launch computes the mHC coefficients"
        )
    elif mhc_stats is not None:
        logger.info_once(
            "SUPERINFER_ATTN_MHC_STATS: mHC coefficients inline (%s)",
            "constants differ" if took else "fallback batch",
        )
        mhc_stats_inline(mhc_stats)
    if took:
        return
    attn_out = attn._alloc_attn_out(hidden_states.shape[0], hidden_states)
    qr_kv, kv_score, index_w = attn._run_parallel_input_projections(hidden_states)
    qr, qr_scale, kv = attn._split_qkv_and_norm(qr_kv)
    before, attn.use_back_half = attn.use_back_half, True
    try:
        attn._prepare_and_attn_fn(
            hidden_states, qr, kv, qr_scale, kv_score, index_w, positions, attn_out
        )
    finally:
        attn.use_back_half = before
    out.copy_(_partial(attn_out))


def layer_forward(
    attn, positions: torch.Tensor, hidden_states: torch.Tensor, mhc_stats=None
):
    """``forward`` of a FlashMLA layer with ``use_layer_kernel``
    (``takes_layer``): the layer in one launch, then the TP all-reduce;
    ``mhc_stats`` as in ``_layer_partial``."""
    out = torch.empty(
        hidden_states.shape[0],
        HIDDEN,
        dtype=torch.bfloat16,
        device=hidden_states.device,
    )
    _layer_partial(attn, positions, hidden_states, out, mhc_stats)
    return o_proj(attn, out)


def forward_layer(attn, positions: torch.Tensor, hidden_states: torch.Tensor):
    """Harness candidate: ``layer_forward`` on layers without a compressor
    or indexer (SUPERINFER_ATTN_LAYER=1), ``forward`` elsewhere."""
    if attn.compressor is not None or attn.indexer is not None:
        return forward(attn, positions, hidden_states)
    return layer_forward(attn, positions, hidden_states)


def forward_layer_index(attn, positions, hidden_states):
    """Harness candidate: SUPERINFER_ATTN_LAYER=1 with
    SUPERINFER_ATTN_INDEXER=1: ``layer_forward`` where ``takes_layer``,
    ``forward`` with the indexer kernel on the other indexer layers."""
    from superinfer.kernels.attn_layer import indexer

    if takes_layer(attn):
        return layer_forward(attn, positions, hidden_states)
    if attn.indexer is not None:
        return indexer.forward_back_half(attn, positions, hidden_states)
    return forward(attn, positions, hidden_states)


def forward_layer_fallback(attn, positions, hidden_states):
    """Harness candidate: ``forward_layer`` with the batch on the fallback."""
    global kernel_max_tokens
    kernel_max_tokens = 0
    try:
        return forward_layer(attn, positions, hidden_states)
    finally:
        kernel_max_tokens = MAX_TOKENS
