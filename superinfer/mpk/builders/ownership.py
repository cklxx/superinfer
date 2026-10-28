"""Strict parameter ownership for the (N, N, N) cut: every element of every V4.1 checkpoint tensor has exactly one
owner rank, docs/reports/8card-design.md section 7. A test artifact, not a serving layout: owning the tensors
`tp_shard` replicates costs 89 more collectives per token (81 -> 170), and one collective measured 34.68 us on
8 x H200 (docs/reports/alpha-measured-8xh200.md), 18x the 1.92 us at which this cut would pay. The runtime serves
`tp_shard`'s cut, whose replicas are listed in SERVING_REPLICAS with the collective each one avoids.

    owners(name, dtype, shape, world=8, experts=384)  # ((rank, slices), ...): disjoint, covering the tensor
    ownership_table(rows, world, n_main, n_mtp)       # one OwnedTensor per tensors.tsv row, `{e}` rows kept whole
    REPLICATED                                        # tensors deliberately held by more than one rank: none
    SERVING_REPLICAS                                  # what the serving cut keeps whole on every rank, and why

The rules, per tensor:
* the cuts `tp_shard` already makes stand: heads (`Wq.B` rows, sinks), o_groups (`wo_a` rows, `wo_b` columns),
  shared-expert columns, lm_head and Engram table rows, and routed experts as every expert's intermediate columns
  [r I/N, (r+1) I/N), w1/w3 rows and w2 columns (the default, MPK_MOE_LAYOUT=tp), or whole tensors,
  [r E/N, (r+1) E/N) (MPK_MOE_LAYOUT=ep);
* every tensor `tp_shard` replicates gets contiguous element ranges along dim 0, [r n/N, (r+1) n/N): the KV path
  (`wq_a`, `wkv`, compressor, indexer), every norm, the router (`gate.weight` rows and both biases, which then fall
  on the rank that holds those experts), the hyper-connection mixers, the Engram projections, the embedding and the
  final norm. Rows, never columns: an owner then computes whole dot products and the ranks' results are gathered
  exactly, where a column cut would leave partial sums whose cross-rank order changes the fp32 rounding (world-8
  bit-identity, tests/mpk/test_cpu_group.py). A tensor with fewer rows than ranks (`engram.{q,k}_weight` [4, 5120],
  `confidence_head` [1, 5376], `hc_*_scale` [3]) leaves some ranks with none of it;
* FP8 codes are cut on whole 32-row scale blocks and their F8_E8M0 `.scale` on the matching block rows, so a rank
  dequantises its rows with its own scales;
* `mtp.*` (the DSpark drafter, 7.93 GB) is owned by the same rules, with its 128 routed experts, although no rank
  plan reads it yet (docs/reports/dspark-plan.md).

How each rank then computes with only what it owns, and what that costs per token, is section 7 of the design.
Importing this module imports neither torch nor any adapter.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from superinfer.mpk.builders.tp_shard import _EXPERT, _WIDTH, MOE_LAYOUTS, WORLD, _block, moe_layout, split_axis

BLOCK = 32  # FP8 scale block: 32 x 32 values share one F8_E8M0 exponent
# Tensors deliberately held by more than one rank: name pattern -> why. Strict ownership keeps it empty; an entry
# must say what it duplicates and why it cannot be owned (scripts/gate.sh ownership-replicas reads the CLI line).
REPLICATED: dict[str, str] = {}
# The serving cut (tp_shard) keeps every tensor it does not split whole on all ranks, 2,403,743,168 B per rank.
# Pattern -> the collective that owning it would add (8card-design.md section 7.7); a tensor belongs to the first
# pattern it matches. Keeping these replicated is what holds the plan at 81 collectives per token (83 with Engram).
SERVING_REPLICAS: dict[str, str] = {
    r"^embed\.|^layers\.0\.(attn_norm|attn\.q_norm|attn\.kv_norm)\.weight$":
        "G_E, 1 per token: the input token's embedding row, and layer 0's norms, which nothing earlier carries",
    r"(^|\.)(attn_norm|ffn_norm|q_norm|kv_norm|norm|k_norm)\.weight$":
        "none: owned, they ride AR1/AR2 (+964,096 B per token, +15.6 us at the measured payload curve); kept "
        "whole because 0.96 MB per rank buys nothing",
    r"\.attn\.(wq_a|wkv|compressor\.wkv|compressor\.wgate|indexer\.weights_proj)\.":
        "G_A, 40 per token: q_a, kv and the compressor/indexer inputs, needed whole before attention",
    r"\.indexer\.(wq_b|wk)\.": "G_I, 8 per token: the index query and key",
    r"\.ffn\.gate\.": "G_R, 40 per token: each rank's top-6 of its 48 experts",
    r"\.hc_(attn|ffn)_": "G_H, 80 per token once the plan models hyper-connections",
    r"\.engram\.(wkv|q_weight|k_weight)": "G_X, 2 per token once the plan models Engram",
}

Cut = tuple[slice, ...]


@dataclass(frozen=True)
class OwnedTensor:
    name: str  # a tensors.tsv row; `{e}` rows stand for one tensor per routed expert
    dtype: str
    shape: tuple[int, ...]
    axis: int | str  # the dim the owners split, or "expert" (each expert tensor whole on one rank)
    ranges: tuple[tuple[int, int, int], ...]  # (rank, lo, hi) along `axis`; experts: [lo, hi) of expert ids
    count: int = 1  # tensors this row stands for (the experts of an `{e}` row)

    @property
    def nbytes(self) -> int:
        return self.count * math.prod(self.shape) * _WIDTH[self.dtype]

    def rank_bytes(self, rank: int) -> int:
        per = math.prod(self.shape) * _WIDTH[self.dtype]
        if self.axis == "expert":
            return sum((hi - lo) * per for r, lo, hi in self.ranges if r == rank)
        width = per // self.shape[self.axis]
        return sum((hi - lo) * width for r, lo, hi in self.ranges if r == rank) * self.count


def _split(name: str, dtype: str, shape: tuple[int, ...], world: int, layout: str | None = None
           ) -> tuple[int, tuple[tuple[int, int, int], ...]]:
    axis = split_axis(name, layout)
    if axis is None:  # replicated by tp_shard: own it by rows, so every owner computes whole dot products
        axis = 0
    unit = 1
    if axis == 0 and (dtype == "F8_E4M3" or (dtype == "I8" and not _EXPERT.search(name))) and shape[0] % BLOCK == 0:
        unit = BLOCK  # FP8 codes: whole scale blocks; their .scale rows split as the same number of blocks
    blocks = shape[axis] // unit
    ranges = tuple((r, a * unit, b * unit) for r in range(world) for a, b in [_block(blocks, r, world)])
    return axis, ranges


def owners(name: str, dtype: str, shape: Sequence[int], world: int = WORLD, experts: int = 384,
           layout: str | None = None) -> tuple[tuple[int, Cut], ...]:
    """The owner of every element of one checkpoint tensor: (rank, slices) pairs, disjoint and covering it. A rank
    owning none of the tensor is absent."""
    shape = tuple(shape)
    full = tuple(slice(0, d) for d in shape)
    m = _EXPERT.search(name)
    if m and moe_layout(layout) == "ep":
        e = int(m.group(1))
        return tuple((r, full) for r in range(world) if _block(experts, r, world)[0] <= e < _block(experts, r, world)[1])
    axis, ranges = _split(name, dtype, shape, world, layout)
    return tuple((r, tuple(slice(lo, hi) if i == axis else s for i, s in enumerate(full)))
                 for r, lo, hi in ranges if hi > lo)


def ownership_table(rows: Iterable[tuple[str, str, Sequence[int], int]], world: int = WORLD, *, n_main: int = 384,
                    n_mtp: int = 128, layout: str | None = None) -> list[OwnedTensor]:
    """One OwnedTensor per (name, dtype, shape, count) tensors.tsv row; an `{e}` row's experts split in blocks (ep),
    or each expert's tensor along its axis (tp)."""
    out = []
    layout = moe_layout(layout)
    for name, dtype, shape, count in rows:
        shape = tuple(shape)
        if "{e}" in name and layout == "tp":
            axis, ranges = _split(name.format(e=0), dtype, shape, world, layout)
            out.append(OwnedTensor(name, dtype, shape, axis, tuple(x for x in ranges if x[2] > x[1]), count))
            continue
        if "{e}" in name:
            n = n_mtp if name.startswith("mtp.") else n_main
            if count != n:
                raise ValueError(f"{name}: {count} experts in the table, the config says {n}")
            ranges = tuple((r, *_block(n, r, world)) for r in range(world))
            out.append(OwnedTensor(name, dtype, shape, "expert", ranges, count))
            continue
        axis, ranges = _split(name, dtype, shape, world)
        out.append(OwnedTensor(name, dtype, shape, axis, tuple(x for x in ranges if x[2] > x[1])))
    return out


def read_rows(path: str) -> list[tuple[str, str, tuple[int, ...], int]]:
    """tensors.tsv as (name, dtype, shape, count): `{e}` rows unexpanded, count 1 otherwise."""
    rows = []
    with open(path) as file:
        for line in file:
            name, dtype, shape, *count = line.rstrip("\n").split("\t")
            rows.append((name, dtype, tuple(int(d) for d in shape.split(",")), int(count[0]) if count else 1))
    return rows


def format_table(table: Sequence[OwnedTensor]) -> str:
    """The machine-readable map: name, dtype, shape, count, axis, bytes, then rank:lo-hi per owner (TSV)."""
    lines = ["# name\tdtype\tshape\tcount\taxis\tbytes\towners (rank:lo-hi along axis; experts: expert ids)"]
    for t in table:
        owned = ";".join(f"{r}:{lo}-{hi}" for r, lo, hi in t.ranges)
        lines.append(f"{t.name}\t{t.dtype}\t{','.join(map(str, t.shape))}\t{t.count}\t{t.axis}\t{t.nbytes}\t{owned}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json

    p = argparse.ArgumentParser(description="strict per-element ownership of a V4.1 tensor table")
    p.add_argument("--tensors", required=True, help="tensors.tsv")
    p.add_argument("--config", required=True, help="config.json")
    p.add_argument("--world", type=int, default=WORLD)
    p.add_argument("--out", help="write the map (TSV) here")
    p.add_argument("--moe-layout", choices=MOE_LAYOUTS, help="the routed experts' layout [MPK_MOE_LAYOUT, else tp]")
    a = p.parse_args(argv)
    layout = moe_layout(a.moe_layout)
    t = json.loads(open(a.config).read())
    t = t.get("text_config", t)
    table = ownership_table(read_rows(a.tensors), a.world, n_main=t["n_routed_experts"],
                            n_mtp=t.get("dspark_n_routed_experts", t["n_routed_experts"]), layout=layout)
    if a.out:
        with open(a.out, "w") as file:
            file.write(format_table(table))
    total = sum(x.nbytes for x in table)
    per = [sum(x.rank_bytes(r) for x in table) for r in range(a.world)]
    for r, b in enumerate(per):
        print(f"rank {r}: owns {b} B = {b / 1e9:.3f} GB (MoE layout {layout})")
    print(f"owned {sum(per)} of {total} B ({len(table)} rows); replicated by name: {len(REPLICATED)}")
    # the serving cut (tp_shard) keeps every unsplit main-stack tensor whole on each rank: each falls under the first
    # SERVING_REPLICAS pattern it matches, by the collective it avoids; a tensor under none is unlisted
    from superinfer.mpk.builders.tp_shard import read_tensor_table

    serving = {pattern: 0 for pattern in SERVING_REPLICAS}
    held = unlisted = 0
    for name, dtype, shape in read_tensor_table(a.tensors):
        if name.startswith("mtp.") or split_axis(name, layout) is not None:
            continue
        held += 1
        pattern = next((p for p in SERVING_REPLICAS if re.search(p, name)), None)
        if pattern is None:
            unlisted += 1
        else:
            serving[pattern] += math.prod(shape) * _WIDTH[dtype]
    for pattern, nbytes in serving.items():
        print(f"OWNERSHIP serving replica {SERVING_REPLICAS[pattern].split(',')[0].split(':')[0]}: {nbytes:,} B ({pattern})")
    print(f"OWNERSHIP serving replicas: {held} tensors, {sum(serving.values()):,} B per rank, unlisted: {unlisted}; "
          f"replicated: {len(REPLICATED)}")
    return 0 if sum(per) == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
