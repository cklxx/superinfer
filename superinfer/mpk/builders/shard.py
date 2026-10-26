"""Cut a `GraphPlan` into one contiguous shard per rank: pipeline stages whose ops, concatenated, are the plan.

    shards = shard_plan(plan, ranks=8)
    shards[r].plan                 # a GraphPlan holding ops[start:stop] of the plan, op.index unchanged
    shards[r].receives             # names rank r reads before writing: "tokens" on rank 0, the stream after
    shards[r].sends                # names rank r hands rank r + 1; the last rank hands RESULT back to rank 0
    check_concatenation(plan, shards)  # ShardError unless the shards are the plan, op for op

A cut falls only where a sublayer starts (`CUT_OPS`: attn_norm, ffn_norm, final_norm), so one rank owns a layer's
whole attention sublayer and its sliding-window KV cache with it. In a dense, window-only plan the residual stream
`x` is the only tensor that crosses a cut. In the full V4.1 plan a cut also carries index_topk's `out` and
kv_compress's `kv_cache_c`, and from layer 20 on index_k_store's `k` and `k_scale`, because later layers read the
latest producer of those names (docs/launch-n-summary.md, item 3).
The cuts balance parameter bytes: of every placement of ranks - 1 cuts on the sublayer starts, the one with the
smallest largest shard, the earliest such placement when several tie. A crossing set is the dataflow's own: the
inputs the plan after the cut reads before it writes them, an input read through a view (`VIEWS`) counted as its
source. Importing this module imports neither torch nor any adapter.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Any

# Ops that open a sublayer: the residual stream `x` is the whole state between the op before and this one.
CUT_OPS = ("attn_norm", "ffn_norm", "final_norm")
# Inputs that are views of another output (a slice of it, or the stream as it stands).
VIEWS = {"q_a": "q_a_kv", "residual": "x", "candidates": "out"}
# The step's input on rank 0, and what the last rank returns to rank 0.
INPUTS = ("tokens",)
RESULT = ("logits",)


class ShardError(ValueError):
    """One line naming why a plan cannot be cut for this many ranks, or why shards are not the plan."""


@dataclass(frozen=True)
class PlanShard:
    rank: int
    ranks: int
    start: int  # the first op's position in the plan
    stop: int  # one past the last
    plan: Any  # GraphPlan with ops[start:stop]
    receives: tuple[str, ...]
    sends: tuple[str, ...]

    @property
    def param_bytes(self) -> int:
        return self.plan.param_bytes

    @property
    def layers(self) -> tuple[int, ...]:
        return tuple(sorted({op.layer for op in self.plan.ops if op.layer is not None}))


def _source(name: str) -> str:
    return VIEWS.get(name, name)


def upward_inputs(ops: Iterable[Any]) -> tuple[str, ...]:
    """The names `ops` read before writing them (a view counted as its source), in first-read order."""
    written: set[str] = set()
    read: dict[str, None] = {}
    for op in ops:
        for name in op.inputs:
            source = _source(name)
            if source not in written:
                read.setdefault(source, None)
        written |= set(op.outputs)
    return tuple(read)


def cut_points(plan: Any) -> list[int]:
    """Positions where a shard may start, after position 0: every sublayer start."""
    return [i for i, op in enumerate(plan.ops) if i and op.name in CUT_OPS]


def _balanced(sizes: Sequence[int], parts: int) -> list[int]:
    """Start positions (into `sizes`) of `parts` contiguous groups minimizing the largest group sum."""
    n = len(sizes)
    prefix = [0]
    for s in sizes:
        prefix.append(prefix[-1] + s)
    inf = float("inf")
    # best[k][j]: the smallest largest sum splitting sizes[:j] into k groups; start[k][j]: the last group's start
    best = [[inf] * (n + 1) for _ in range(parts + 1)]
    start = [[0] * (n + 1) for _ in range(parts + 1)]
    best[0][0] = 0
    for k in range(1, parts + 1):
        for j in range(k, n - (parts - k) + 1):
            for i in range(k - 1, j):
                cost = max(best[k - 1][i], prefix[j] - prefix[i])
                if cost < best[k][j]:
                    best[k][j], start[k][j] = cost, i
    starts, j = [], n
    for k in range(parts, 0, -1):
        j = start[k][j]
        starts.append(j)
    return starts[::-1]


def shard_plan(plan: Any, ranks: int) -> list[PlanShard]:
    """One shard per rank, ShardError when the plan has fewer sublayers than ranks."""
    if ranks < 1:
        raise ShardError(f"ranks={ranks}: a plan needs at least one rank")
    ops = list(plan.ops)
    bounds = [0, *cut_points(plan), len(ops)]
    segments = len(bounds) - 1
    if ranks > segments:
        raise ShardError(f"ranks={ranks}: the plan has {segments} sublayer segments ({len(ops)} ops), "
                         "one rank needs at least one")
    sizes = [sum(op.param_bytes for op in ops[a:b]) for a, b in zip(bounds, bounds[1:])]
    starts = [bounds[s] for s in _balanced(sizes, ranks)] + [len(ops)]
    shards = []
    for rank, (a, b) in enumerate(zip(starts, starts[1:])):
        receives = upward_inputs(ops[a:b])
        sends = upward_inputs(ops[b:]) if b < len(ops) else RESULT
        shards.append(PlanShard(rank=rank, ranks=ranks, start=a, stop=b, plan=replace(plan, ops=ops[a:b]),
                                receives=receives, sends=sends))
    check_concatenation(plan, shards)
    return shards


def check_concatenation(plan: Any, shards: Sequence[PlanShard]) -> None:
    """ShardError unless the shards' ops, in rank order, are the plan's ops one for one (equal PlanOps), each
    rank receives exactly what the rank before sends, and rank 0 receives only the step input."""
    ops = [op for shard in shards for op in shard.plan.ops]
    if len(ops) != len(plan.ops):
        raise ShardError(f"shards hold {len(ops)} ops, the plan {len(plan.ops)}")
    for position, (mine, theirs) in enumerate(zip(ops, plan.ops)):
        if mine != theirs:
            raise ShardError(f"shard op {position} is {mine.name}#{mine.index}, the plan's is "
                             f"{theirs.name}#{theirs.index}")
    for shard in shards:
        if [op.index for op in shard.plan.ops] != list(range(shard.start, shard.stop)):
            raise ShardError(f"rank {shard.rank} does not hold plan ops [{shard.start}, {shard.stop})")
        if shard.rank == 0:
            extra = set(shard.receives) - set(INPUTS)
            if extra:
                raise ShardError(f"rank 0 reads {sorted(extra)} before any op writes it")
        else:
            missing = set(shard.receives) - set(shards[shard.rank - 1].sends)
            if missing:
                raise ShardError(f"rank {shard.rank} reads {sorted(missing)}, which rank {shard.rank - 1} "
                                 "does not send")
    if shards and set(RESULT) - set(shards[-1].sends):
        raise ShardError(f"the last rank does not return {RESULT}")
