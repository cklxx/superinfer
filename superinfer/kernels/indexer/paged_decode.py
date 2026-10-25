"""Paged MQA logits for the `decode_index` role (`triton_paged_mqa_logits`): one entry point over two ports.

Fills the signature of `torch_candidate_mqa_logits` (deepinfer/.../index_attn.py) on its decode
branch: Q `[tokens, heads, 128]` FP8 E4M3 or BF16, the FP8 index cache split into data
`[pages, page_size, 128]` and FP32 per-token scales `[pages, page_size, 1]`, per-head weights with
the query scale folded in, candidate blocks of `block_size` sequence-local tokens, and a per-token
block table. The dense decode call passes `blocks = arange(table width)` and
`block_size = page_size`.

    out[t, c] = sum_h relu(q[t, h] . k[c] * sf[c]) * w[t, h]    for a valid column c, else -inf
    local(c)  = blocks[t, c // block_size] * block_size + c % block_size
    valid(c)  = blocks[t, c // block_size] >= 0 and local(c) < ends[t] - starts[t]
    k[c]      = cache[block_table[t, local // page_size], local % page_size]

The output keeps the reference's compact column order and its row stride (width rounded up to 256
FP32, i.e. 1024 B for the top-k); the padding columns hold -inf. Each call is one kernel launch.

The kernels are public code copied under `superinfer/kernels/upstream/` (see its NOTICE):

- `vllm`: vLLM `vllm/v1/attention/ops/rocm_aiter_mla_sparse.py` `_fp8_paged_mqa_logits_decode_kernel`
  @ 6f51433 (Apache-2.0). FP8 MMA, page-aligned 64-column tiles split over at most one program per SM.
- `sglang`: SGLang `python/sglang/kernels/ops/attention/dsv4/fp4_indexer.py` `_fp4_index_logits_paged_kernel`
  @ c00e7e1 (Apache-2.0), SGLang's SM90 V4.1 decode scorer. BF16 MMA (exact FP8 upcast), per-column page
  lookup, 64-column tiles grid-strided over 4 programs per SM.

`VARIANT` names the port `bench/indexer_paged_decode.py` measured fastest; `variant=` overrides it per call.
"""

from __future__ import annotations

try:
    import triton
except ImportError:  # no triton: the symbols below stay undefined and triton_indexer is not detected
    triton = None

HEAD_DIM = 128
VARIANTS = ("vllm", "sglang")
VARIANT = "vllm"  # bench/indexer_paged_decode.py on SM89: 18% lower summed p50; H200 pending (docs/kernel-matrix-v41.md)

if triton is not None:

    def _port(variant: str):
        if variant == "vllm":
            from ..upstream.vllm_paged_mqa_logits.vllm.v1.attention.ops.rocm_aiter_mla_sparse import fp8_paged_mqa_logits_triton

            return fp8_paged_mqa_logits_triton
        if variant == "sglang":
            from ..upstream.sglang_index_logits.python.sglang.kernels.ops.attention.dsv4.fp4_indexer import fp8_index_logits_paged

            return fp8_index_logits_paged
        raise ValueError(f"variant={variant!r}, expected one of {VARIANTS}")

    def triton_paged_mqa_logits(
        q: torch.Tensor,
        kv: tuple[torch.Tensor, torch.Tensor],
        weights: torch.Tensor,
        blocks: torch.Tensor,
        block_size: int,
        starts: torch.Tensor,
        ends: torch.Tensor,
        *,
        block_table: torch.Tensor | None = None,
        variant: str | None = None,
    ) -> torch.Tensor:
        """Same contract as `torch_candidate_mqa_logits` with `block_table` (the decode branch)."""
        import torch

        if block_table is None:
            raise ValueError("triton_paged_mqa_logits covers the paged decode branch only; pass block_table")
        cache, sf = kv
        tokens, num_heads, head_dim = q.shape
        num_pages, page_size = cache.shape[:2]
        assert head_dim == HEAD_DIM and cache.shape[2] == HEAD_DIM, f"{q.shape=}, {cache.shape=}"
        assert q.dtype in (torch.float8_e4m3fn, torch.bfloat16), f"{q.dtype=}"
        assert cache.dtype == torch.float8_e4m3fn and sf.dtype == torch.float32, f"{cache.dtype=}, {sf.dtype=}"
        assert sf.shape[:2] == (num_pages, page_size) and sf[0, 0].numel() == 1, f"{sf.shape=}"
        assert q.stride(2) == 1 and cache.stride(2) == 1 and weights.stride(1) == 1, "inner dims must be contiguous"
        assert weights.shape == (tokens, num_heads), f"{weights.shape=}"
        assert blocks.shape[0] == block_table.shape[0] == tokens and blocks.stride(1) == 1 and block_table.stride(1) == 1
        for name, value in (("blocks", blocks), ("block_table", block_table), ("starts", starts), ("ends", ends)):
            assert value.dtype == torch.int32, f"{name}.dtype={value.dtype}"
        return _port(variant or VARIANT)(q, kv, weights, blocks, block_size, starts.contiguous(), ends.contiguous(), block_table)
