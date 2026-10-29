# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode indexer of the DeepSeek V4.1 candidate-consuming layers (24, 28,
32, 36) in one launch (DESIGN.md §4.3, §4.5 step 3): logits on the 2048
candidate blocks layer 20 published, not over ``max_model_len`` columns, then
each row's top 512 (``indexer.cu``). It replaces DeepGEMM's
``fp8_paged_mqa_logits``, the candidate flags and mask and the top-k; the
selected set is vLLM's up to ties at the boundary.

With SUPERINFER_ATTN_INDEXER=1, vLLM's FlashMLA layer calls ``forward`` in
place of the indexer op on those layers: pure-decode batches of at most 8
rows whose longest row is past ``MIN_TOKENS`` run the kernel, anything else
runs the op. Under a FULL CUDA graph the choice is the one made at capture,
which is the kernel.
"""

import os
import tempfile
from functools import cache
from pathlib import Path

import torch

_DIR = Path(__file__).resolve().parent
MAX_TOKENS = 8
HEADS, HEAD_DIM = 32, 128
CAND_BLOCKS, CAND_BLOCK = 2048, 8
TOP_K = 512
# Scoring only the candidates pays off on long rows only. MODEL from the
# H200 per-layer p50s on layer 24 (run 12, one node): against vLLM, +29.1 us
# at 4K tokens and -8.5 us at 300K, crossing near 240K tokens if linear.
# SUPERINFER_ATTN_INDEXER_MIN_LEN (tokens) overrides.
MIN_TOKENS = int(os.environ.get("SUPERINFER_ATTN_INDEXER_MIN_LEN", 240_000))


@cache
def _ext():
    from torch.utils.cpp_extension import load

    build = Path(
        os.environ.get("SUPERINFER_ATTN_BUILD")
        or Path(tempfile.gettempdir()) / "superinfer-attn-build"
    )
    build.mkdir(parents=True, exist_ok=True)
    return load(
        name="attn_indexer",
        sources=[str(_DIR / "indexer.cu")],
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


@cache
def _workspace(index: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Row logits (fp32, never leave L2 in practice) and the per-row tickets,
    which the kernel returns to zero."""
    device = torch.device("cuda", index)
    return (
        torch.empty(MAX_TOKENS * CAND_BLOCKS * CAND_BLOCK, device=device),
        torch.zeros(MAX_TOKENS, dtype=torch.int32, device=device),
    )


def launch(
    q: torch.Tensor,
    weights: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    rows_per_req: int,
    lens: torch.Tensor,
    candidates: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Top-512 request-local positions of each of ``q``'s rows into ``out``.

    Args:
        q: e4m3 [T, 32, 128] index Q, T <= 8.
        weights: fp32 [T, 32] head weights (Q scale and constants folded in).
        kv_cache: uint8 [blocks, bs, 132] FP8 indexer K cache.
        block_table: int32, row ``r // rows_per_req`` maps row r's positions.
        rows_per_req: rows per block-table row.
        lens: int32 [T] causal length of each row.
        candidates: int32 [T, 2048] request-local 8-position blocks, -1 padded.
        out: int32 [T, >= 512], -1 padded.

    """
    logits, ticket = _workspace(q.device.index)
    _ext().run(
        q,
        weights,
        kv_cache,
        block_table,
        rows_per_req,
        lens,
        candidates,
        out,
        logits,
        ticket,
    )


@cache
def _grid_workspace(index: int) -> torch.Tensor:
    """The dense select's grid state (topk_select.cuh), zero between
    launches: the kernel returns it to zero."""
    sms = torch.cuda.get_device_properties(index).multi_processor_count
    n = 4 * MAX_TOKENS * 256 + sms * MAX_TOKENS * 2 + 2
    return torch.zeros(n, dtype=torch.int32, device=torch.device("cuda", index))


def launch_dense(
    q: torch.Tensor,
    weights: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    lens: torch.Tensor,
    max_len: int,
    out: torch.Tensor,
    logits: torch.Tensor | None = None,
) -> None:
    """Top-512 of every causal position of one request's rows into ``out``,
    over the whole grid (``indexer.cu`` dense_kernel, then the grid select).

    Args:
        q, weights, kv_cache: as ``launch``.
        block_table: int32, row 0 maps the request's positions.
        lens: int32 [T] causal length of each row, at most ``max_len``.
        max_len: host bound on ``lens`` (no sync).
        out: int32 [T, >= 512], -1 padded.
        logits: optional fp32 [T, >= max_len], the kernel's logits (checks).
    """
    _ext().run_dense(
        q,
        weights,
        kv_cache,
        block_table,
        lens,
        max_len,
        out,
        _grid_workspace(q.device.index),
        logits,
    )


def takes(op) -> bool:
    """Whether ``op`` (a layer's indexer op) is one this kernel replaces: FP8
    cache, candidate consumer, 32 x 128 heads, top 512. Builds the kernel and
    workspace when it is, before any graph capture."""
    from vllm.model_executor.layers.sparse_attn_indexer import SparseAttnIndexer

    ok = (
        type(op) is SparseAttnIndexer
        and op.candidate_blocks is not None
        and not op.candidate_write
        and op.candidate_block_size == CAND_BLOCK
        and op.candidate_blocks.shape[1] == CAND_BLOCKS
        and not op.use_fp4_cache
        and op.head_dim == HEAD_DIM
        and op.topk_tokens == TOP_K
        and op.dcp_world_size == 1
        and not op.use_pcp
    )
    if ok:
        _ext()
        _workspace(op.topk_indices_buffer.device.index)
    return ok


def long_rows(im, compress_ratio: int, min_tokens: int = MIN_TOKENS) -> bool:
    """Whether the batch's longest row (host metadata, no sync) is past
    ``min_tokens`` tokens and past vLLM's short-context fill (``TOP_K``
    compressed positions). True under graph capture, as vLLM's own
    short-context branch is: a FULL graph keeps the kernel at any length."""
    return torch.cuda.is_current_stream_capturing() or (
        im.max_seq_len > min_tokens and im.max_seq_len // compress_ratio > TOP_K
    )


def _run(op, hidden_states, q, q_scale, weights) -> bool:
    """Run the kernel if this is a pure-decode batch it takes; else False."""
    from vllm.forward_context import get_forward_context

    md = get_forward_context().attn_metadata
    if not isinstance(md, dict) or q_scale is not None:
        return False
    im = md[op.k_cache.prefix]
    t = hidden_states.shape[0]
    d = im.decode
    if (
        im.num_prefills
        or d is None
        or d.requires_padding
        or not 1 <= t == im.num_decode_tokens <= MAX_TOKENS
        or not long_rows(im, op.compress_ratio)
    ):
        return False
    lens = d.seq_lens
    rows_per_req = 1 if lens.dim() == 1 else lens.shape[1]
    lens = lens.reshape(-1)
    if lens.numel() != t:
        return False
    launch(
        q[:t],
        weights[:t],
        op.k_cache.kv_cache,
        d.block_table,
        rows_per_req,
        lens,
        op.candidate_blocks[:t],
        op.topk_indices_buffer[:t],
    )
    return True


def forward(op, hidden_states, q, q_scale, weights) -> None:
    """``op(hidden_states, q, None, weights)`` for an op ``takes`` accepts:
    the kernel on pure-decode batches of at most 8 rows, else the op."""
    if not _run(op, hidden_states, q, q_scale, weights):
        op(hidden_states, (q, q_scale) if q_scale is not None else q, None, weights)


def forward_attn(attn, positions: torch.Tensor, hidden_states: torch.Tensor):
    """Harness candidate: vLLM's ``forward`` as SUPERINFER_ATTN_INDEXER=1
    runs it."""
    before = attn.use_indexer_kernel
    attn.use_indexer_kernel = attn.indexer is not None and takes(
        attn.indexer.indexer_op
    )
    try:
        return type(attn).forward(attn, positions, hidden_states)
    finally:
        attn.use_indexer_kernel = before


def forward_back_half(attn, positions: torch.Tensor, hidden_states: torch.Tensor):
    """Harness candidate: SUPERINFER_ATTN_INDEXER=1 with
    SUPERINFER_ATTN_BACK_HALF=1."""
    from superinfer.kernels.attn_layer import back_half

    back_half.install(attn)
    before = attn.use_back_half
    attn.use_back_half = True
    try:
        return forward_attn(attn, positions, hidden_states)
    finally:
        attn.use_back_half = before
