"""Indexer top-k: scores [rows, candidates] fp32 -> the k highest-scoring candidate ids, int32.

rows 1 is a single decode token, 32 a decode batch. The Triton impl packs (order-preserving score bits,
index) into one int64 and runs a bitonic top-k over the whole row in registers (`tl.topk`). The check
compares the scores gathered at the returned ids, sorted, with torch.topk's values: exact for a correct
id set, whatever the order and tie-break.
"""

from __future__ import annotations

import sys

import torch
import triton
import triton.language as tl

from _runner import Op, main


@triton.jit
def _topk_kernel(s_ptr, idx_ptr, N: tl.constexpr, K: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, N)
    bits = tl.load(s_ptr + row * N + offs).to(tl.int32, bitcast=True)
    key = bits ^ ((bits >> 31) & 0x7FFFFFFF)  # monotone in the float value
    packed = (key.to(tl.int64) << 32) | offs.to(tl.int64)
    top = tl.topk(packed, K)
    tl.store(idx_ptr + row * K + tl.arange(0, K), (top & 0xFFFFFFFF).to(tl.int32))


def topk_triton(scores, k):
    rows, n = scores.shape
    idx = torch.empty(rows, k, device=scores.device, dtype=torch.int32)
    _topk_kernel[(rows,)](scores, idx, N=n, K=k, num_warps=min(16, max(4, n // 512)))
    return idx


def topk_torch(scores, k):
    return torch.topk(scores, k, dim=-1).indices.to(torch.int32)


def error(out, ref, inputs):
    ids = out.long().sort(dim=-1).values
    if (ids.diff(dim=-1) == 0).any():
        return float("inf")  # a repeated id
    got = inputs["scores"].gather(1, ids).sort(dim=-1, descending=True).values
    return (got - ref).abs().max().item() / ref.abs().max().item()


OP = Op(
    name="topk",
    shapes=[{"candidates": n, "k": k, "rows": r} for n in (512, 2048, 8192) for k in (128, 512) for r in (1, 32)],
    make=lambda s, dev: {"scores": torch.randn(s["rows"], s["candidates"], device=dev), "k": s["k"]},
    reference=lambda scores, k: torch.topk(scores, k, dim=-1).values,
    impls={"torch": topk_torch, "triton": topk_triton},
    tol=0.0,
    bytes=lambda s: s["rows"] * (s["candidates"] * 4 + s["k"] * 4),
    items=lambda s: s["rows"] * s["candidates"],
    error=error,
)

if __name__ == "__main__":
    sys.exit(main(OP))
