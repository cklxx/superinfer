"""Dense-then-gather candidate MQA logits: the SM90 route vLLM and SGLang take for the V4.1 indexer.

Both upstreams score candidates below SM100 by running DeepGEMM's dense `fp8_fp4_mqa_logits`
(`sm90_fp8_mqa_logits`) over each row's whole key window and restricting afterwards:
vLLM `vllm/model_executor/layers/sparse_attn_indexer.py:723-762` @ 6f51433838b8 masks in place
(`apply_candidate_mask`), SGLang `python/sglang/kernels/ops/attention/dsv4/index_logits.py:76-116`
@ c00e7e12b64b tiles the dense logits under a memory budget. Here the restriction is the engine's
own `gather_candidate_logits` (index_attn.py), which yields `torch_candidate_mqa_logits`' compact
layout, so this is a drop-in second candidate for the `candidate_index` microbench.

Cost scales with each row's key window `ends - starts`, not with the candidate width; the
microbench decides where it beats the Triton kernel. FP8 Q only (DeepGEMM SM90), 32 or 64 heads,
flat keys only (paged decode is the `decode_index` role).
"""

from __future__ import annotations

from typing import Any

Tensor = Any  # torch.Tensor; torch and deep_gemm are imported inside the function


def deepgemm_dense_candidate_mqa_logits(
    q: Tensor,
    kv: tuple[Tensor, Tensor],
    weights: Tensor,
    blocks: Tensor,
    block_size: int,
    starts: Tensor,
    ends: Tensor,
    *,
    block_table: Tensor | None = None,
    max_seqlen_k: int | None = None,
) -> Tensor:
    """`torch_candidate_mqa_logits` through DeepGEMM's dense SM90 logits plus a gather.

    `max_seqlen_k` bounds `ends - starts` over the rows; it is read from the device when omitted,
    which syncs and so keeps the call out of CUDA graphs."""
    import deep_gemm
    import torch

    from .reference import engine_function

    assert block_table is None, "dense-then-gather covers flat prefill keys only"
    assert q.dtype == torch.float8_e4m3fn and q.shape[1] in (32, 64), (q.dtype, q.shape)
    keys, sf = kv
    lengths = ends - starts
    if max_seqlen_k is None:
        max_seqlen_k = max(int(lengths.max()), 1) if q.shape[0] else 1
    weights = engine_function("_align_mqa_weights")(weights.float())
    dense = deep_gemm.fp8_fp4_mqa_logits(
        (q.contiguous(), None),
        (keys.reshape(-1, keys.shape[-1]).contiguous(), sf.reshape(-1).float().contiguous()),
        weights,
        starts.int().contiguous(),
        ends.int().contiguous(),
        max_seqlen_k,
    )
    return engine_function("gather_candidate_logits")(dense, blocks, block_size, lengths)
