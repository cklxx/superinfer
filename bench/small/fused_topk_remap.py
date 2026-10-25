"""Indexer top-k + block-table remap: the `index_topk` role (`triton_topk_remap`), its candidates measured.

`MQA._topk_decode` selects `index_topk` columns of the decode logits and maps them to physical KV slots.
Impls: `torch` (`torch.topk` over the masked row, sort the ids, gather through the block table: the
documented `deep_select.topk` fallback plus `convert_kv_index_ref`), `tilelang` (the Triton top-k standing
in for `deep_select.topk`, whose vendor submodule is empty here, then DeepInfer's TileLang
`convert_kv_index`), `triton` (the hand-written fused kernel this role shipped before, now the reference),
and the two SGLang ports behind `topk_remap` (superinfer/kernels/upstream/sglang_dsv4_topk): `sglang_v1`
(topk_v1.cuh) and `sglang_v2` (topk_v2.cuh, the default). Error is the fraction of rows whose sorted slots
differ from `topk_remap_ref` (scores are distinct, so the set is unique; the SGLang rows are unordered).

`end` shapes are the deepinfer layout: `p_sum` is `runtime_max_model_len // ratio` wide (index_attn.py:183)
while the rows hold `end` columns. `--shapes` prints the shape list as JSON and exits."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from _runner import TILELANG, Op, deepinfer_ops, main  # noqa: E402

from superinfer.kernels.fused.reference import topk_remap_ref  # noqa: E402
from superinfer.kernels.fused.topk import topk_remap, topk_remap_triton  # noqa: E402

PAGE = 64  # compressed-KV block size of the SM90 decode_index path (DeepGEMM paged MQA, block_kv 64)


def make(s, dev):
    batch, width = s["batch"], s["width"]
    scores = (torch.randperm(batch * width, device=dev).float() / (batch * width)).view(batch, width)
    end = s.get("end", width)
    ends = torch.full((batch,), end, dtype=torch.int32, device=dev)
    ends[batch // 2:] = end * 3 // 4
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
    ids = topk_remap_triton(scores, k, ends)
    deepinfer_ops().convert_kv_index(ids.unsqueeze(1), PAGE, ends.unsqueeze(1), tables)  # in place, as _topk_decode
    return ids


def same_sets(out, ref, inputs):
    return (out.sort(dim=1).values != ref.sort(dim=1).values).any(dim=1).float().mean().item()


OP = Op(
    name="fused_topk_remap",
    # k 512 = V4.1 index_topk; batch 32 passes SM90's 30 persistent clusters (topk_v2 plan routing)
    shapes=[{"k": k, "width": w, "batch": b} for k, widths in ((128, (2048, 8192, 32768)), (512, (2048, 8192, 32768, 131072)))
            for w in widths for b in (1, 8, 32)]
           + [{"k": 512, "width": 262144, "batch": b, "end": e} for e in (8192, 65536) for b in (1, 8, 32)],
    make=make,
    reference=lambda scores, k, ends, tables: topk_remap_ref(scores, k, ends, tables, PAGE),
    impls={"torch": topk_remap_torch, **({"tilelang": topk_remap_tilelang} if TILELANG else {}),
           "triton": lambda scores, k, ends, tables: topk_remap_triton(scores, k, ends, tables, PAGE),
           "sglang_v1": lambda scores, k, ends, tables: topk_remap(scores, k, ends, tables, PAGE, impl="sglang_v1"),
           "sglang_v2": lambda scores, k, ends, tables: topk_remap(scores, k, ends, tables, PAGE, impl="sglang_v2")},
    tol=0.0,
    bytes=lambda s: s["batch"] * (s.get("end", s["width"]) * 4 + s.get("end", s["width"]) // PAGE * 4 + s["k"] * 4),
    items=lambda s: s["batch"] * s.get("end", s["width"]),
    error=same_sets,
    cuda_only=frozenset({"tilelang", "triton", "sglang_v1", "sglang_v2"}),
)

if __name__ == "__main__":
    if "--shapes" in sys.argv:
        print(json.dumps(OP.shapes))
        sys.exit(0)
    sys.exit(main(OP))
