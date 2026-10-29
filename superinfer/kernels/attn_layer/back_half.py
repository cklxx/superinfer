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
"""

import os
import tempfile
from functools import cache
from pathlib import Path

import torch

_DIR = Path(__file__).resolve().parent
MAX_TOKENS = 8
# Rows above which a decode batch takes the fallback (0 forces it).
kernel_max_tokens = MAX_TOKENS
HEADS, HEAD_DIM, NOPE = 16, 512, 448
MAX_CHUNKS = 16
Z, HIDDEN = 2048, 5120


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
            MAX_TOKENS * MAX_CHUNKS * HEADS * (HEAD_DIM + 2),
            dtype=torch.float32,
            device=device,
        )
        self.bf16 = torch.empty(
            MAX_TOKENS * (HEADS * HEAD_DIM + Z), dtype=torch.bfloat16, device=device
        )
        self.counters = torch.zeros(16, dtype=torch.int32, device=device)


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

    def wo_b(x):
        return attn.wo_b.quant_method.apply(attn.wo_b, x, None)

    wb = dense_weight(wo_b, Z, wa.device)
    x = torch.randn(MAX_TOKENS, Z, dtype=torch.bfloat16, device=wb.device)
    want = wo_b(x).float()
    got = x.float() @ wb.float().t()
    err = ((got - want).norm() / want.norm()).item()
    if not err < 1e-2:
        raise ValueError(f"wo_b readback disagrees with vLLM's kernel: rel {err:.3g}")
    _ext()
    _workspace(wa.device)
    attn._bh_wa = pack_tiles(*requant_exact(wa))
    attn._bh_wb = pack_tiles(*requant_exact(wb))


def launch(
    q: torch.Tensor,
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
) -> torch.Tensor:
    """Run the kernel; ``compressed`` = (cache, local top-k, token_to_req,
    block_table, is_valid_token) or None on window-only layers. Writes and
    returns the unreduced bf16 [T, 5120]. ``prof``, int64 [num_SMs, 15, 2],
    receives each CTA's (globaltimer ns, clock64) at the stage marks;
    ``early_weights`` (experiment) issues the SM90 weight copies at kernel
    start instead of after the CTA's MLA tasks."""
    t = q.shape[0]
    assert 1 <= t <= MAX_TOKENS
    ws = _workspace(q.device)
    cmp = compressed if compressed is not None else (None,) * 5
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
