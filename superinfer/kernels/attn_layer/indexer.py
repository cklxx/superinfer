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
runs the op. A CUDA graph captures both, each under an IF node, and the
longest row picks one on the device at replay (``long_rows_on_device``).
"""

import os
import tempfile
from contextlib import contextmanager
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
    compressed positions). True under graph capture, where the caller
    branches on ``long_rows_on_device`` instead."""
    return torch.cuda.is_current_stream_capturing() or (
        im.max_seq_len > min_tokens and im.max_seq_len // compress_ratio > TOP_K
    )


def long_rows_on_device(
    lens: torch.Tensor, compress_ratio: int, min_tokens: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``long_rows`` on ``lens`` as device flags (long, not long) for the graph
    being captured, read at replay. One pair per graph, ``lens`` buffer and
    threshold, so the layers share it."""
    graph = torch.cuda.CUDAGraph.get_currently_capturing_graph()
    flags = graph.__dict__.setdefault("_superinfer_long_rows", {})
    key = (lens.data_ptr(), compress_ratio, min_tokens)
    if key not in flags:
        # m > min_tokens and m // ratio > TOP_K
        long = lens.max() > max(min_tokens, (TOP_K + 1) * compress_ratio - 1)
        flags[key] = (long, torch.logical_not(long))
    return flags[key]


# Diagnostic: SUPERINFER_ATTN_PICK_COUNT=1 counts each branch's replays on the
# device per call site and logs the counts every 20 s, starting
# SUPERINFER_ATTN_PICK_COUNT_SKIP (300) s after the first capture, past the
# captures (a host copy during another stream's capture would break it).
_PICK_COUNT = os.environ.get("SUPERINFER_ATTN_PICK_COUNT") == "1"
_picks: dict[str, torch.Tensor] = {}


def _log_picks(skip: float) -> None:
    import time

    from vllm.logger import init_logger

    logger = init_logger("vllm.superinfer.attn_layer.indexer")
    time.sleep(skip)
    stream, hosts, last = torch.cuda.Stream(), {}, {}
    while True:
        for name, dev in list(_picks.items()):
            if name not in hosts:
                hosts[name] = torch.empty(2, dtype=torch.int64).pin_memory()
            with torch.cuda.stream(stream):
                hosts[name].copy_(dev, non_blocking=True)
            stream.synchronize()
            now = tuple(hosts[name].tolist())
            if now != last.get(name):
                last[name] = now
                logger.info(
                    "SUPERINFER_ATTN_PICK_COUNT %s long=%d short=%d", name, *now
                )
        time.sleep(20)


def pick_counter(name: str) -> torch.Tensor | None:
    """The diagnostic's device counters [long, short] for call site ``name``
    (None when off); allocate before entering the branches."""
    if not _PICK_COUNT:
        return None
    if name not in _picks:
        import threading

        if not _picks:
            skip = float(os.environ.get("SUPERINFER_ATTN_PICK_COUNT_SKIP", 300))
            threading.Thread(target=_log_picks, args=(skip,), daemon=True).start()
        _picks[name] = torch.zeros(2, dtype=torch.int64, device="cuda")
    return _picks[name]


@contextmanager
def graph_branch(pred: torch.Tensor):
    """Capture the body into an IF node of the graph being captured: it runs
    at replay when the device bool ``pred`` is true."""
    graph = torch.cuda.CUDAGraph.get_currently_capturing_graph()
    graph.begin_capture_to_if_node(pred)
    try:
        yield
    finally:
        graph.end_capture_to_conditional_node()


def _run(op, hidden_states, q, q_scale, weights) -> bool:
    """Run the kernel if this is a pure-decode batch it takes; else False.
    Under graph capture, the kernel and the op each under an IF node."""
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
    args = (
        q[:t],
        weights[:t],
        op.k_cache.kv_cache,
        d.block_table,
        rows_per_req,
        lens,
        op.candidate_blocks[:t],
        op.topk_indices_buffer[:t],
    )
    if not torch.cuda.is_current_stream_capturing():
        launch(*args)
        return True
    long, short = long_rows_on_device(lens, op.compress_ratio, MIN_TOKENS)
    count = pick_counter(f"indexer:{op.k_cache.prefix}")
    with graph_branch(long):
        launch(*args)
        if count is not None:
            count[0] += 1
    with graph_branch(short):
        op(hidden_states, q, None, weights)
        if count is not None:
            count[1] += 1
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
