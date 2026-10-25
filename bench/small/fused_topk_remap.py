"""Microbench: indexer top-k + block-table remap (`index_topk` role), before and after fusion.

`MQA._topk_decode` selects `index_topk` columns of the decode logits and maps them to physical KV
slots. Variants: `torch` (`torch.topk` over the masked row, sort the ids, gather through the block
table: the documented `deep_select.topk` fallback plus `convert_kv_index_ref`), `unfused` (the
Triton top-k, then a Triton remap launch), `tilelang` (the Triton top-k standing in for `deep_select.topk`,
whose vendor submodule is empty here, then DeepInfer's TileLang `convert_kv_index`: the launch pattern
the SM90 path runs today) and `fused` (`topk_remap`). Error is the fraction of
output slots that differ from the reference (scores are distinct, so the set is unique).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[2])]
import _runner  # noqa: E402

PAGE = 64  # compressed-KV block size of the SM90 decode_index path (DeepGEMM paged MQA, block_kv 64)


def torch_topk_remap(scores, k, ends, block_tables, block_size):
    """Graph-capturable torch chain: mask past `end`, topk, ids ascending, -1 past min(k, end), remap."""
    import torch

    cols = torch.arange(scores.shape[1], device=scores.device)
    masked = scores.masked_fill(cols >= ends.unsqueeze(1), float("-inf"))
    values, ids = masked.topk(k, dim=1, sorted=False)
    ids = torch.where(values == float("-inf"), scores.shape[1], ids).sort(dim=1).values
    valid = ids < scores.shape[1]
    safe = ids.clamp(max=scores.shape[1] - 1)
    physical = block_tables.gather(1, safe // block_size).long() * block_size + safe % block_size
    return torch.where(valid, physical, -1).to(torch.int32)


def run(reps: int) -> list[_runner.Row]:
    import torch

    from superinfer.kernels.fused.reference import topk_remap_ref
    from superinfer.kernels.fused.topk import remap, topk_remap

    ops = _runner.deepinfer_ops()
    torch.manual_seed(0)
    rows = []
    for k, widths in ((128, (2048, 8192, 32768)), (512, (2048, 8192, 32768, 131072))):  # 512 = V4.1 index_topk
        for width in widths:
            for batch in (1, 8, 32):
                scores = (torch.randperm(batch * width, device="cuda").float() / (batch * width)).view(batch, width)
                ends = torch.full((batch,), width, dtype=torch.int32, device="cuda")
                ends[batch // 2:] = width * 3 // 4
                blocks = width // PAGE
                tables = torch.stack([torch.randperm(4 * blocks, device="cuda")[:blocks] for _ in range(batch)]).int()
                ref = topk_remap_ref(scores, k, ends, tables, PAGE)
                variants = {
                    "torch": lambda s=scores, e=ends, t=tables: torch_topk_remap(s, k, e, t, PAGE),
                    "unfused": lambda s=scores, e=ends, t=tables: remap(topk_remap(s, k, e), t, PAGE),
                    "fused": lambda s=scores, e=ends, t=tables: topk_remap(s, k, e, t, PAGE),
                }
                if ops is not None:
                    def tilelang(s=scores, e=ends, t=tables):
                        ids = topk_remap(s, k, e)
                        ops.convert_kv_index(ids.unsqueeze(1), PAGE, e.unsqueeze(1), t)  # in place, as _topk_decode
                        return ids

                    variants = {"torch": variants["torch"], "tilelang": tilelang, **{n: v for n, v in variants.items() if n != "torch"}}
                for name, fn in variants.items():
                    error = float((fn() != ref).float().mean())
                    rows.append(_runner.measure(f"k{k} w{width} b{batch}", name, fn, error, reps,
                                                k=k, width=width, batch=batch, bytes_saved=2 * batch * k * 4))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reps", type=int, default=200)
    args = parser.parse_args(argv)
    rows = run(args.reps)
    print(_runner.table("index_topk: indexer top-k + block-table remap (page 64)", rows))
    print(f"\nwrote {_runner.write('index_topk', rows, {'page_size': PAGE})}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
