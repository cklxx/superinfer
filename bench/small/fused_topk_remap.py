"""Indexer top-k + block-table remap: the `index_topk` role before and after fusion.

`MQA._topk_decode` selects `index_topk` columns of the decode logits and maps them to physical KV slots.
Impls: `torch` (`torch.topk` over the masked row, sort the ids, gather through the block table: the
documented `deep_select.topk` fallback plus `convert_kv_index_ref`), `tilelang` (the Triton top-k standing
in for `deep_select.topk`, whose vendor submodule is empty here, then DeepInfer's TileLang
`convert_kv_index`: the launch pattern the SM90 path runs today), `unfused` (the Triton top-k, then a
Triton remap launch) and `fused` (`topk_remap`). Error is the fraction of output slots that differ from
`topk_remap_ref` (scores are distinct, so the set is unique).
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _runner import TILELANG, Op, deepinfer_ops, main  # noqa: E402

from superinfer.kernels.fused.reference import topk_remap_ref  # noqa: E402
from superinfer.kernels.fused.topk import remap, topk_remap  # noqa: E402

PAGE = 64  # compressed-KV block size of the SM90 decode_index path (DeepGEMM paged MQA, block_kv 64)


def make(s, dev):
    batch, width = s["batch"], s["width"]
    scores = (torch.randperm(batch * width, device=dev).float() / (batch * width)).view(batch, width)
    ends = torch.full((batch,), width, dtype=torch.int32, device=dev)
    ends[batch // 2:] = width * 3 // 4
    blocks = width // PAGE
    tables = torch.stack([torch.randperm(4 * blocks, device=dev)[:blocks] for _ in range(batch)]).int()
    return {"scores": scores, "k": s["k"], "ends": ends, "tables": tables}


def topk_remap_torch(scores, k, ends, tables):
    """Graph-capturable torch chain: mask past `end`, topk, ids ascending, -1 past min(k, end), remap."""
    cols = torch.arange(scores.shape[1], device=scores.device)
    masked = scores.masked_fill(cols >= ends.unsqueeze(1), float("-inf"))
    values, ids = masked.topk(k, dim=1, sorted=False)
    ids = torch.where(values == float("-inf"), scores.shape[1], ids).sort(dim=1).values
    valid = ids < scores.shape[1]
    safe = ids.clamp(max=scores.shape[1] - 1)
    physical = tables.gather(1, safe // PAGE).long() * PAGE + safe % PAGE
    return torch.where(valid, physical, -1).to(torch.int32)


def topk_remap_tilelang(scores, k, ends, tables):
    ids = topk_remap(scores, k, ends)
    deepinfer_ops().convert_kv_index(ids.unsqueeze(1), PAGE, ends.unsqueeze(1), tables)  # in place, as _topk_decode
    return ids


OP = Op(
    name="fused_topk_remap",
    # k 512 = V4.1 index_topk
    shapes=[{"k": k, "width": w, "batch": b} for k, widths in ((128, (2048, 8192, 32768)), (512, (2048, 8192, 32768, 131072)))
            for w in widths for b in (1, 8, 32)],
    make=make,
    reference=lambda scores, k, ends, tables: topk_remap_ref(scores, k, ends, tables, PAGE),
    impls={"torch": topk_remap_torch, **({"tilelang": topk_remap_tilelang} if TILELANG else {}),
           "unfused": lambda scores, k, ends, tables: remap(topk_remap(scores, k, ends), tables, PAGE),
           "fused": lambda scores, k, ends, tables: topk_remap(scores, k, ends, tables, PAGE)},
    tol=0.0,
    bytes=lambda s: s["batch"] * (s["width"] * 4 + s["width"] // PAGE * 4 + s["k"] * 4),
    items=lambda s: s["batch"] * s["width"],
    error=lambda out, ref, inputs: (out != ref).float().mean().item(),
    cuda_only=frozenset({"tilelang", "unfused", "fused"}),
)

if __name__ == "__main__":
    sys.exit(main(OP))
