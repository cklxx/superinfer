"""CPU arithmetic oracle for docs/reports/kv-block-reuse.md; no serving policy is installed.

A record hit means the same immutable logical record was read by this layer at
its previous step. Window page hits use physical ring slots, so they intentionally
have a different meaning. No result is a measured hardware cache hit.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from superinfer.mpk.builders.deepseek_v4_1 import SPARSE_PAGE_SIZE, build_v41_graph
from superinfer.mpk.builders.fixture import fixture_config
from superinfer.mpk.builders.v41_attention import V41AttentionShape
from superinfer.mpk.builders.weights import FIXTURE_CONFIG

H200_L2_BYTES = 50 * 1024**2  # Published H200 SXM L2; sources in the report.
HBM_BYTES_PER_US = 2_700_000  # 2.7 decimal TB/s, supplied by the brief.
Key = tuple[str, int, int]


@dataclass(frozen=True)
class Reads:
    records: dict[Key, int]
    blocks: frozenset[Key]


class PreviousStep:
    """Unbounded previous-step demand oracle, per layer; never infers validity from a page ID."""

    def __init__(self) -> None:
        self.previous: dict[int, Reads] = {}

    def access(self, layer: int, reads: Reads) -> dict[str, int]:
        previous = self.previous.get(layer, Reads({}, frozenset()))
        hits = reads.records.keys() & previous.records.keys()
        result = {
            "records": len(reads.records), "record_hits": len(hits),
            "blocks": len(reads.blocks), "block_hits": len(reads.blocks & previous.blocks),
            "bytes_no_cache": sum(reads.records.values()),
            "bytes_reread": sum(size for key, size in reads.records.items() if key not in hits),
        }
        self.previous[layer] = reads
        return result

    def reset(self) -> None:
        self.previous.clear()


def layer_reads(shape: V41AttentionShape, layer: int, length: int, *, churn: bool = False) -> Reads:
    """Valid-prefix sliding ring + 512 synthetic historical gathers + full valid index scan.

    Sparse picks are spread evenly through the initial 2048-token prefix. Churn
    alternates two disjoint sets in the same pages. This is a synthetic sequence,
    not a prediction of the model's top-k. Index scans use valid lengths, unlike
    today's fixed-capacity wired indexer (reported separately).
    """
    records: dict[Key, int] = {}
    blocks: set[Key] = set()
    page = SPARSE_PAGE_SIZE
    for token in range(length - shape.window, length):
        records["window", layer, token] = shape.kv_record_bytes
        blocks.add(("window", layer, token % shape.window // page))
    if shape.is_sparse(layer):
        source = shape.kv_layer(layer)
        assert source is not None
        stride = (2048 // shape.compress_ratios[layer]) // shape.index_topk
        phase = (length % 2) if churn and length >= 2048 else 0
        for j in range(shape.index_topk):
            token = j * stride + phase
            if token >= length // shape.compress_ratios[layer]:
                raise ValueError("synthetic gather outside the valid compressed prefix")
            records["compressed", source, token] = shape.kv_record_bytes
            blocks.add(("compressed", source, token // page))
    if shape.is_index_source(layer):
        source = shape.index_k_layer(layer)
        assert source is not None
        for token in range(length // shape.compress_ratios[layer]):
            records["index", source, token] = shape.index_head_dim + 4
            blocks.add(("index", source, token // page))
    return Reads(records, frozenset(blocks))


def analyse(cfg: dict, *, churn: bool = False) -> dict:
    text = cfg.get("text_config", cfg)
    shape = V41AttentionShape.from_config(cfg)
    layers = range(text["num_hidden_layers"])
    if (shape.window, shape.index_topk, shape.head_dim) != (128, 512, 512):
        raise ValueError("this synthetic protocol requires window=128, topk=512, head_dim=512")
    plan = build_v41_graph(cfg, seq_len=2048, max_new=256)
    windows = sum(op.outputs["swa_cache"][1] * op.outputs["swa_cache"][2]
                  for op in plan.ops if op.name == "swa_kv_store")
    allocated, blocks = windows, windows // (SPARSE_PAGE_SIZE * shape.kv_record_bytes)
    slope = Fraction(0)
    for op in plan.ops:
        if op.name == "kv_compress":
            pages, page, record = op.outputs["kv_cache_c"]
            allocated += pages * page * (record + shape.index_head_dim + 4)
            blocks += 2 * pages  # one KV block and one combined index-code/scale block
            slope += Fraction(record + shape.index_head_dim + 4, shape.compress_ratios[op.layer])
    wired_index = sum(op.inputs["k"][0] * op.inputs["k"][1] * (shape.index_head_dim + 4)
                      for op in plan.ops if op.name == "index_logits")
    gather = sum(op.outputs["rows"][1] * shape.kv_record_bytes for op in plan.ops if op.name == "kv_gather")
    policy = PreviousStep()
    for layer in layers:
        # End-of-prefill warm state. 2047 records suffice for the stable picks.
        policy.access(layer, layer_reads(shape, layer, 2047, churn=churn))
    steps = []
    totals: dict[str, int] = {}
    for step in range(256):
        length = 2048 + step
        rows = [dict(layer=layer, **policy.access(layer, layer_reads(shape, layer, length, churn=churn)))
                for layer in layers]
        total = {key: sum(row[key] for row in rows) for key in rows[0] if key != "layer"}
        for key, value in total.items():
            totals[key] = totals.get(key, 0) + value
        steps.append(dict(step=step, length=length, layers=rows, **total))
    initial = steps[0]
    # Cold per-layer oracle: the first step has no predecessor; later steps are identical.
    cold = totals["bytes_reread"] - initial["bytes_reread"] + initial["bytes_no_cache"]
    return {
        "selection": "alternating-disjoint" if churn else "stable-spread",
        "layers": len(layers), "page_size": SPARSE_PAGE_SIZE, "record_bytes": shape.kv_record_bytes,
        "index_record_bytes": shape.index_head_dim + 4,
        "window_bytes": windows, "growth_bytes_per_token": int(slope),
        "allocated_bytes": allocated, "allocated_blocks": blocks,
        "l2_bytes": H200_L2_BYTES, "l2_fit_copies": H200_L2_BYTES // allocated,
        "plan_generic_kv_cache_bytes": plan.kv_cache_bytes,
        "wired_no_cache_bytes_per_step": gather + wired_index,
        "block_hit_ratio": totals["block_hits"] / totals["blocks"],
        "record_hit_ratio": totals["record_hits"] / totals["records"],
        "mean_no_cache_bytes": totals["bytes_no_cache"] / 256,
        "mean_reread_bytes": totals["bytes_reread"] / 256,
        "cold_reread_bytes_total": cold,
        "mean_saved_us": (totals["bytes_no_cache"] - totals["bytes_reread"]) / 256 / HBM_BYTES_PER_US,
        "totals": totals, "steps": steps,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="compact summaries as JSON")
    parser.add_argument("--trace", type=Path, help="write every per-layer, per-step result as JSON")
    parser.add_argument("--churn", action="store_true", help="alternate disjoint sparse record sets in the same pages")
    args = parser.parse_args()
    cfg = json.loads(FIXTURE_CONFIG.read_text())
    results = {name: analyse(config, churn=args.churn) for name, config in
               (("release", cfg), ("smoke", fixture_config(cfg)))}
    if args.trace:
        args.trace.write_text(json.dumps(results, indent=2) + "\n")
    summaries = {name: {k: v for k, v in result.items() if k != "steps"} for name, result in results.items()}
    if args.json:
        print(json.dumps(summaries, sort_keys=True))
    else:
        for name, result in summaries.items():
            print(f"{name}: growth={result['growth_bytes_per_token']} B/token window={result['window_bytes']} B "
                  f"arena={result['allocated_bytes']} B/{result['allocated_blocks']} blocks")
            print(f"  blocks={result['totals']['block_hits']}/{result['totals']['blocks']} "
                  f"records={result['totals']['record_hits']}/{result['totals']['records']} "
                  f"no_cache={result['mean_no_cache_bytes']:.0f} B/step "
                  f"reread={result['mean_reread_bytes']:.0f} B/step saved={result['mean_saved_us']:.6f} us/step")
            print(f"  wired_no_cache={result['wired_no_cache_bytes_per_step']} B/step "
                  f"L2={H200_L2_BYTES} B fit={result['l2_fit_copies']} arenas")


if __name__ == "__main__":
    main()
