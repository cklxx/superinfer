"""Cut a V4.1 `GraphPlan` for tensor and expert parallelism: rank r of (N, TP=N, EP=N), docs/reports/8card-design.md.

    shards = tp_shards(plan, world=8)
    shards[r].plan                    # rank r's plan: the plan's ops at this rank's widths, plus the allreduces
    shards[r].source[i]               # the plan op rank op i comes from, None for an inserted allreduce
    shards[r].experts, .vocab         # [lo, hi) of the routed experts and the lm_head rows this rank holds
    shards[r].inter                   # [lo, hi) of each routed expert's intermediate columns it holds
    shards[r].gathers                 # the Engram row gathers the rank needs, by layer (no plan op yet)
    rank_slice(name, shape, r, 8, n)  # the slice of a checkpoint tensor rank r stores, None when it stores none
    rank_tensor(name, dtype, shape, data, r, 8, n)  # that slice of the tensor's bytes, as a CPU torch tensor
    rank_parameters(pmap, plan, shards[r], shapes)  # the ParameterMap rank r loads and fuses
    rank_bytes(tensors, r, 8, n)      # the bytes rank r keeps of a tensor table (tensors.tsv)

What rank r of N holds (design section 3, the (8,8,8) row):
* attention: heads [r H/N, (r+1) H/N) -- their Wq.B rows, attention sinks and the q they attend with -- and o_groups
  [r G/N, (r+1) G/N): their Wv.group rows and the matching out_proj (wo_b) columns. o_proj then holds a partial sum
  of the stream, which one allreduce per layer completes. The KV path (Wq.A|Wkv.A, the compressor, the indexer) and
  every norm are replicated: one KV head is shared by all query heads, so every rank attends over the same rows.
  This cut is the serving layout and is not strict ownership. It holds 2,403,743,168 B per rank that every other
  rank also holds (`ownership.SERVING_REPLICAS`, each with the collective it avoids), and no rank holds mtp.*.
  `ownership.py` gives every element one owner as a test artifact only: that costs 170 collectives per token instead
  of 81, at a measured 34.68 us each (docs/reports/8card-design.md section 7).
* MoE: routing is replicated (gate.weight, gate.bias over all experts), so every rank sees the same top-k. The shared
  expert is column-cut, rows [r S/N, (r+1) S/N) of w1 and of w3 and those columns of w2. The routed experts follow
  MPK_MOE_LAYOUT (`moe_layout`):
  - tp (the default): every rank holds intermediate columns [r I/N, (r+1) I/N) of every expert -- those rows of w1
    and of w3 (w13 stacks them, gate then up) and those columns of w2 -- and computes its slice of every selected
    expert, so the ranks' loads match. Whole experts per rank do not: at batch 1 some ranks hold none of the six
    selected and others three, and the allreduce waits for the busiest (run 3: 52 us median per call).
  - ep (MPK_MOE_LAYOUT=ep): rank r holds routed experts [r E/N, (r+1) E/N) whole and computes only the selected ones
    it holds, which may be none.
  Either way moe_combine sums the rank's shared partial and its expert partials, and the layer's second allreduce
  completes the stream: the same collectives.
* the residual: rank 0 alone adds it (o_proj and shared_w2 keep `residual` on rank 0, every other rank runs the plain
  linear), so the allreduce counts it once; the device runtime's `add_residual_once` rule (its moe_mul_sum_add layer).
* head: lm_head rows [r V/N, (r+1) V/N) (vocab-parallel). argmax_partial finds the rank's best over its rows;
  `argmax_pack` writes each (value, index) as SLOT_LANES byte lanes in slot r of N (the index offset to the whole
  vocab), +0 elsewhere; `argmax_allreduce` sums the slots, which delivers every rank's candidates exactly (the
  device collectives move bf16 only, and a byte is exact in bf16); `argmax_unpack` hands them to argmax_reduce,
  slot 0 first, so a tie goes to the lowest index. Embedding and final norm are replicated.
* the DSpark heads' Markov chain (builders/dspark_heads.py, the step graph's back part): it reads the draft pass's
  logits, which the cut leaves vocab-parallel, so each row's Markov head holds the same rows [r V/N, (r+1) V/N) of
  its weight and adds them to the rank's logits slice, and its argmax takes the slotted allreduce as the head's
  does. Its embeddings, the confidence head and the collect read whole tokens: replicated.
* Engram: rows [r n/N, (r+1) n/N) of each layer's table (`gathers` names the layers). The plan has no Engram op
  (`_UNMODELED_SPARSE["engram_layer_ids"]`), so the two gathers are named here and are not plan ops; the tables'
  bytes are counted in `rank_bytes`.

So a V4.1 rank plan has 2 allreduces per layer plus the argmax one: 81 at 40 layers. One table (`_ROW`, `_COL`,
`_EXPERT`, `_SINK`) cuts checkpoint tensors, scales cut like their codes, and both the byte count and every loader
use it. A plan or config it cannot cut evenly (heads, o_groups, shared columns, experts, expert columns or vocab not
divisible by N) raises ShardError naming the dimension. Importing this module imports neither torch nor any adapter.
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from superinfer.mpk.builders.deepseek_v4_1 import DTYPE_BYTES, SM90_TASKS, PlanOp, _op_bytes
from superinfer.mpk.builders.shard import ShardError

WORLD = 8
# The vocab-parallel argmax ops and their DSpark Markov-chain counterparts (one row each, builders/dspark_heads.py).
ARGMAX_PARTIAL = ("argmax_partial", "dspark_markov_argmax")
ARGMAX_REDUCE = ("argmax_reduce", "dspark_markov_token")
# The ops inserted into a rank plan. `allreduce` sums the stream's partials; `argmax_allreduce` the slotted argmax.
ALLREDUCE_OPS = ("allreduce", "argmax_allreduce")
# The slotted argmax's other inserted ops, and the bf16 byte lanes of one candidate: 4 for the value's fp32 bits, 4
# for its whole-vocab index (the device collectives move bf16 only; a byte is exact in bf16).
ARGMAX_SLOT_OPS = ("argmax_pack", "argmax_unpack")
SLOT_LANES = 8

# Checkpoint tensors (release names; a scale cuts like its codes) cut along rows, along columns, by expert, by head.
_ROW = re.compile(r"\.attn\.wq_b\.|\.attn\.wo_a\.|\.shared_experts\.w[13]\.|^head\.|\.engram\.embed\.|"
                  r"\.markov_head\.head\.")
_COL = re.compile(r"\.attn\.wo_b\.|\.shared_experts\.w2\.")
_SINK = re.compile(r"\.attn\.attn_sink$")
_EXPERT = re.compile(r"\.experts\.(\d+)\.")
_EXPERT_COL = re.compile(r"\.experts\.\d+\.w2\.")  # under tp: w2 by columns, w1 and w3 by rows
MOE_LAYOUTS = ("ep", "tp")
# Plan weights the cut changes; a mapped tensor feeding one must match a rule above, or the rank would hold it whole.
_CUT_WEIGHTS = {"Wq.B", "Wv.group", "out_proj", "attn_sink", "shared_experts.w13", "shared_experts.w2",
                "experts.w13", "experts.w2", "lm_head", "dspark.markov_head"}
_WIDTH = {"BF16": 2, "F16": 2, "F32": 4, "F8_E4M3": 1, "I8": 1, "U8": 1, "F8_E8M0": 1}


def moe_layout(layout: str | None = None) -> str:
    """The routed experts' layout: `layout`, else MPK_MOE_LAYOUT, else tp. Every cut function defaults to it, so the
    processes of one run (planner, loaders, manifests) agree through the environment. ep (whole experts per rank)
    is the opt-out: uneven expert loads cost the allreduce (run 3: 52 us median per call)."""
    layout = layout or os.environ.get("MPK_MOE_LAYOUT") or "tp"
    if layout not in MOE_LAYOUTS:
        raise ShardError(f"MPK_MOE_LAYOUT={layout}: expected one of {', '.join(MOE_LAYOUTS)}")
    return layout


@dataclass(frozen=True)
class TPShard:
    rank: int
    world: int
    plan: Any  # GraphPlan at this rank's widths, allreduce ops inserted, op.index = position
    source: tuple[int | None, ...]  # rank op position -> the plan op it cuts, None for an allreduce
    experts: tuple[int, int]  # [lo, hi) routed experts held
    vocab: tuple[int, int]  # [lo, hi) lm_head rows held
    gathers: tuple[tuple[int, tuple[int, int]], ...]  # (Engram layer, [lo, hi) of its table's rows), no plan op
    inter: tuple[int, int] = (0, 0)  # [lo, hi) of each held expert's intermediate columns
    moe_layout: str = "tp"

    @property
    def ranks(self) -> int:
        return self.world

    @property
    def allreduces(self) -> list[Any]:
        return [op for op in self.plan.ops if op.name in ALLREDUCE_OPS]


def _block(n: int, rank: int, world: int) -> tuple[int, int]:
    return rank * n // world, (rank + 1) * n // world


def _even(what: str, n: int, world: int) -> int:
    if n % world:
        raise ShardError(f"world={world}: {what}={n} is not divisible by {world}, so the ranks cannot hold equal cuts")
    return n // world


def _scale(shape: tuple[int, ...], axis: int, world: int) -> tuple[int, ...]:
    return tuple(d // world if i == axis else d for i, d in enumerate(shape))


def _cut(op: PlanOp, nbytes: int, **changes: Any) -> PlanOp:
    return _op_bytes(replace(op, **changes), nbytes)


def _allreduce(op: PlanOp, world: int, b: int, h: int) -> PlanOp:
    return PlanOp("allreduce", op.stage, None, inputs={"x_partial": (b, h)}, outputs={"x": (b, h)},
                  buffers={"x_buffer": (world, b, h)}, layer=op.layer,
                  notes=(f"sums the {world} ranks' partial stream after {op.name} (the device runtime's allreduce_layer: "
                         "input, a [world, batch, hidden] buffer, output)",))


def tp_shard(plan: Any, rank: int, world: int = WORLD, *, config: Mapping[str, Any] | None = None,
             layout: str | None = None) -> TPShard:
    """Rank `rank` of (world, TP=world, EP=world), or with the routed experts column-cut under the tp `moe_layout`.
    ShardError when the plan cannot be cut evenly. `config` (the checkpoint's config.json) names the Engram layers
    and table rows for `gathers`."""
    layout = moe_layout(layout)
    if world < 1 or not 0 <= rank < world:
        raise ShardError(f"rank {rank} of world {world}: need 0 <= rank < world")
    if plan.include_mtp:
        raise ShardError("the plan carries MTP layers; the tensor-parallel cut covers the main stack only")
    v = {k: val for k, (val, _) in plan.derived.items()}
    nbytes = DTYPE_BYTES[plan.dtype]
    b, h, hd = plan.batch * plan.rows, v["hidden_size"], v["head_dim"]  # token rows: R per request in a pass
    heads = _even("num_attention_heads", v["num_attention_heads"], world)
    groups = _even("o_groups", v["o_groups"], world)
    shared = _even("n_shared_experts*moe_intermediate_size", v["n_shared_experts"] * v["moe_intermediate_size"], world)
    inter = v["moe_intermediate_size"]
    if layout == "tp":
        experts, cols = v["n_routed_experts"], _even("moe_intermediate_size", inter, world)
        lo_e, lo_i = 0, rank * cols
    else:
        experts, cols = _even("n_routed_experts", v["n_routed_experts"], world), inter
        lo_e, lo_i = rank * experts, 0
    vocab = _even("vocab_size", v["vocab_size"], world)
    ol, gd = v["o_lora_rank"], v["wv_group_dim"]
    lo_v = rank * vocab
    first = rank == 0
    ops: list[PlanOp] = []
    source: list[int | None] = []

    def emit(op: PlanOp, src: int | None) -> None:
        ops.append(op)
        source.append(src)

    for op in plan.ops:
        name, cut = op.name, None
        if name == "q_b_proj":
            cut = _cut(op, nbytes, outputs={"q": (b, heads * hd)}, weights={"Wq.B": (heads * hd, op.weights["Wq.B"][1])})
        elif name == "attend_split":
            q, rows = op.inputs["q"], op.inputs["rows"]
            partial = op.outputs["partial"]
            cut = _cut(op, nbytes, inputs={"q": (q[0], heads, q[2]), "rows": rows},
                       outputs={"partial": (*partial[:2], heads, partial[3])})
        elif name == "attend_merge":
            partial = op.inputs["partial"]
            cut = _cut(op, nbytes, inputs={"partial": (*partial[:2], heads, partial[3])},
                       outputs={"attn_out": (b, heads * hd)}, weights={"attn_sink": (heads,)})
        elif name == "attn_inverse_rope":
            cut = _cut(op, nbytes, inputs={"attn_out": (b, heads * hd)}, outputs={"attn_out": (b, heads * hd)})
        elif name == "wv_group":
            cut = _cut(op, nbytes, inputs={"attn_out": (b, heads * hd)}, outputs={"wv": (b, groups * ol)},
                       weights={"Wv.group": (ol, gd)}, repeat=groups,
                       notes=(f"{groups} linear tasks, o_groups [{rank * groups}, {(rank + 1) * groups})",))
        elif name in ("o_proj", "shared_w2"):
            key, act = ("out_proj", "wv") if name == "o_proj" else ("shared_experts.w2", "shared_act")
            width = groups * ol if name == "o_proj" else shared
            out = "x_partial" if name == "o_proj" else "x_shared"
            adds = first and "residual" in op.inputs  # an hc plan's sub-layers add no residual (hc_post mixes it)
            inputs = {act: (b, width)} | ({"residual": (b, h)} if adds else {})
            method = "linear_with_residual_layer" if adds else "linear_layer"
            task = SM90_TASKS[method]
            cut = _cut(op, nbytes, inputs=inputs, outputs={out: (b, h)}, weights={key: (h, width)},
                       kernel=task.register_name, task=task,
                       notes=op.notes + (() if "residual" not in op.inputs else
                                         (f"rank {rank}: the residual is added on rank 0 only",) if not first else
                                         ("rank 0 adds the residual once for every rank",)))
        elif name == "shared_w13":
            cut = _cut(op, nbytes, outputs={"shared_gate_up": (b, 2 * shared)},
                       weights={"shared_experts.w13": (2 * shared, h)},
                       notes=(f"shared columns [{rank * shared}, {(rank + 1) * shared}) of w1, then of w3",))
        elif name == "shared_act":
            cut = _cut(op, nbytes, inputs={"shared_gate_up": (b, 2 * shared)}, outputs={"shared_act": (b, shared)})
        elif name in ("experts_w13", "experts_act", "experts_w2") and layout == "tp":
            (rows, k, _), held = next(iter(op.outputs.values())), f"intermediate columns [{lo_i}, {lo_i + cols})"
            if name == "experts_w13":
                cut = _cut(op, nbytes, outputs={"expert_gate_up": (rows, k, 2 * cols)},
                           weights={"experts.w13": (experts, 2 * cols, h)},
                           notes=(f"every routed expert's {held}: those rows of w1, then of w3",))
            elif name == "experts_act":
                cut = _cut(op, nbytes, inputs={"expert_gate_up": (rows, k, 2 * cols)},
                           outputs={"expert_act": (rows, k, cols)})
            else:
                cut = _cut(op, nbytes, inputs={**op.inputs, "expert_act": (rows, k, cols)},
                           weights={"experts.w2": (experts, h, cols)},
                           notes=(f"every routed expert's {held} of w2: a partial of each selected expert",))
        elif name in ("experts_w13", "experts_w2"):
            key = "experts.w13" if name == "experts_w13" else "experts.w2"
            cut = _cut(op, nbytes, weights={key: (experts, *op.weights[key][1:])},
                       notes=(f"routed experts [{lo_e}, {lo_e + experts}) of {v['n_routed_experts']}; a selected "
                              "expert held elsewhere contributes nothing here",))
        elif name == "moe_combine":
            cut = _cut(op, nbytes, outputs={"x_partial": (b, h)},
                       notes=("the rank's shared partial plus its partial of every selected expert" if layout == "tp"
                              else "the rank's shared partial plus the selected experts it holds",))
        elif name == "lm_head":
            cut = _cut(op, nbytes, outputs={"logits": (b, vocab)}, weights={"lm_head": (vocab, h)},
                       notes=(f"vocab rows [{lo_v}, {lo_v + vocab})",))
        elif name == "dspark_markov_head":
            res = op.attrs["residual"]  # the draft's logits row: this rank's slice
            (e,) = [key for key in op.inputs if key != res]
            (dst,) = op.outputs
            rows = op.outputs[dst][0]
            cut = _cut(op, nbytes, inputs={e: op.inputs[e], res: (rows, vocab)}, outputs={dst: (rows, vocab)},
                       weights={"dspark.markov_head": (vocab, op.weights["dspark.markov_head"][1])},
                       notes=(f"vocab rows [{lo_v}, {lo_v + vocab}), added to the rank's logits slice",))
        elif name in ARGMAX_PARTIAL:
            tasks = op.outputs["partial_value"][1]
            if vocab % tasks:
                raise ShardError(f"world={world}: {vocab} vocab rows per rank do not split over {tasks} argmax tasks")
            ((src, (rows, _)),) = op.inputs.items()
            cut = _cut(op, nbytes, inputs={src: (rows, vocab)},
                       notes=(f"indices into this rank's rows; argmax_pack offsets them by {lo_v}",))
        elif name in ARGMAX_REDUCE:
            rows, tasks = op.inputs["partial_value"]
            slots = {"partial_value": (rows, world * tasks), "partial_index": (rows, world * tasks)}
            cut = _cut(op, nbytes, inputs=slots)
        emit(cut if cut is not None else op, op.index)
        if name in ("o_proj", "moe_combine"):
            emit(_op_bytes(_allreduce(op, world, b, h), nbytes), None)
        elif name in ARGMAX_PARTIAL:
            rows, tasks = op.outputs["partial_value"]
            width = world * tasks * SLOT_LANES
            whole = {"partial_value": (rows, world * tasks), "partial_index": (rows, world * tasks)}
            for inserted in (
                    PlanOp("argmax_pack", op.stage, None, inputs=dict(op.outputs),
                           outputs={"argmax_slots": (rows, width)}, layer=op.layer,
                           notes=(f"rank {rank}'s {tasks} (value, index) candidates as {SLOT_LANES} byte lanes each "
                                  f"in slot {rank} of {world}, +0 elsewhere; indices offset by {lo_v}",)),
                    PlanOp("argmax_allreduce", op.stage, None, inputs={"argmax_slots": (rows, width)},
                           outputs={"argmax_slots": (rows, width)}, layer=op.layer,
                           notes=("a bf16 sum in which every other rank adds +0: every byte lane arrives exact",)),
                    PlanOp("argmax_unpack", op.stage, None, inputs={"argmax_slots": (rows, width)}, outputs=whole,
                           layer=op.layer, notes=("every rank's candidates, slot order, for argmax_reduce",))):
                emit(_op_bytes(inserted, nbytes), None)
    ops = [replace(op, index=i) for i, op in enumerate(ops)]
    t = plan.derived
    engram: list[tuple[int, tuple[int, int]]] = []
    cfg = dict((config or {}).get("text_config", config or {}))
    layers, rows = cfg.get("engram_layer_ids") or (), cfg.get("engram_num_embeddings") or ()
    for layer, n in zip(layers, rows):
        if layer < t["num_hidden_layers"][0] and layer not in plan.dropped_engram_layers:
            engram.append((int(layer), _block(int(n), rank, world)))
    return TPShard(rank=rank, world=world, plan=replace(plan, ops=ops), source=tuple(source),
                   experts=(lo_e, lo_e + experts), vocab=(lo_v, lo_v + vocab), gathers=tuple(engram),
                   inter=(lo_i, lo_i + cols), moe_layout=layout)


def tp_shards(plan: Any, world: int = WORLD, *, config: Mapping[str, Any] | None = None,
              layout: str | None = None) -> list[TPShard]:
    """Every rank's shard, checked against the plan (`check_tp_shards`)."""
    shards = [tp_shard(plan, rank, world, config=config, layout=layout) for rank in range(world)]
    check_tp_shards(plan, shards)
    return shards


def check_tp_shards(plan: Any, shards: Sequence[TPShard]) -> None:
    """ShardError unless every rank plan is the plan op for op (each source once, in order) plus one allreduce after
    every o_proj and every moe_combine and one per argmax (the head's, if any, and each Markov row's), the ranks run
    the same op sequence, and their vocab ranges tile the plan's exactly, as do their routed experts (ep) or every
    expert's intermediate columns (tp) while the other range is whole on every rank."""
    world = len(shards)
    v = {k: val for k, (val, _) in plan.derived.items()}
    # one per argmax: the head's when the plan has one (the DSpark draft pass ends at its rank-local logits), and
    # each row's of the DSpark Markov chain
    want = sum(op.name in ("o_proj", "moe_combine", *ARGMAX_PARTIAL) for op in plan.ops)
    for shard in shards:
        cut = [i for i in shard.source if i is not None]
        if cut != [op.index for op in plan.ops]:
            raise ShardError(f"rank {shard.rank}: its ops cut {len(cut)} plan ops, not the plan's {len(plan.ops)} "
                             "in order")
        if len(shard.allreduces) != want:
            raise ShardError(f"rank {shard.rank}: {len(shard.allreduces)} allreduce ops, expected {want} (one per "
                             "o_proj and per moe_combine, plus one per argmax)")
        names = [(op.name, op.layer) for op in shard.plan.ops]
        if names != [(op.name, op.layer) for op in shards[0].plan.ops]:
            raise ShardError(f"rank {shard.rank}: its op sequence differs from rank 0's; ranks run in lockstep")
    if len({s.moe_layout for s in shards}) != 1:
        raise ShardError(f"the ranks' MoE layouts differ: {[s.moe_layout for s in shards]}")
    tiled, whole = [("vocab rows", v["vocab_size"], [s.vocab for s in shards])], []
    experts = ("routed experts", v["n_routed_experts"], [s.experts for s in shards])
    columns = ("expert intermediate columns", v["moe_intermediate_size"], [s.inter for s in shards])
    tiled, whole = (tiled + [columns], [experts]) if shards[0].moe_layout == "tp" else (tiled + [experts], [columns])
    for what, total, ranges in tiled:
        if [r[0] for r in ranges] != [0, *[r[1] for r in ranges[:-1]]] or ranges[-1][1] != total:
            raise ShardError(f"the {world} ranks' {what} {ranges} do not tile [0, {total})")
    for what, total, ranges in whole:
        if any(r != (0, total) for r in ranges):
            raise ShardError(f"the {world} ranks' {what} {ranges} are not whole [0, {total}) on every rank")


# -- checkpoint tensors -------------------------------------------------------------------------------------------

def split_axis(name: str, layout: str | None = None) -> int | str | None:
    """How the cut splits checkpoint tensor `name`: 0 (rows), 1 (columns), "expert", or None (replicated). A routed
    expert's tensors split by expert under the ep `moe_layout`, by rows (w1, w3) and columns (w2) under tp."""
    name = name.removeprefix("model.")
    kind = _split_kind(name)
    if kind == "expert":
        return 1 if moe_layout(layout) == "tp" and _EXPERT_COL.search(name) else \
            "expert" if moe_layout(layout) != "tp" else 0
    return kind


def _split_kind(name: str) -> int | str | None:
    """`split_axis` before the layout choice, which is the only part of it that changes between calls: the regexes
    over a release table (93418 tensors, per rank) are the manifest check's time."""
    kind = _SPLIT_KIND.get(name)
    if kind is None:
        if _EXPERT.search(name):
            kind = "expert"
        elif _ROW.search(name) or _SINK.search(name):
            kind = 0
        elif _COL.search(name):
            kind = 1
        else:
            kind = "whole"
        _SPLIT_KIND[name] = kind
    return None if kind == "whole" else kind


_SPLIT_KIND: dict[str, int | str] = {}


def rank_slice(name: str, shape: Sequence[int], rank: int, world: int, n_experts: int,
               layout: str | None = None) -> tuple[slice, ...] | None:
    """The part of checkpoint tensor `name` rank `rank` stores, one slice per dim; None when it stores none of it
    (a routed expert held by another rank)."""
    shape = tuple(shape)
    full = tuple(slice(0, d) for d in shape)
    axis = split_axis(name, layout)
    if axis is None:
        return full
    if axis == "expert":
        lo, hi = _block(n_experts, rank, world)
        return full if lo <= int(_EXPERT.search(name).group(1)) < hi else None
    a, b = _block(shape[axis], rank, world)
    return tuple(slice(a, b) if i == axis else s for i, s in enumerate(full))


def rank_tensor(name: str, dtype: str, shape: Sequence[int], data: memoryview, rank: int, world: int,
                n_experts: int, layout: str | None = None) -> Any:
    """Rank `rank`'s part (`rank_slice`) of checkpoint tensor `name`, whose stored bytes are `data`, as a CPU torch
    tensor at its load dtype (`weights.LOAD_DTYPES`); None when the rank stores none of it. A tensor the rank stores
    whole comes back uncopied. Imports torch."""
    import torch

    from superinfer.mpk.builders.weights import LOAD_DTYPES

    shape = tuple(shape)
    cut = rank_slice(name, shape, rank, world, n_experts, layout)
    if cut is None:
        return None
    whole = torch.frombuffer(bytearray(data), dtype=getattr(torch, LOAD_DTYPES[dtype])).reshape(shape)
    return whole if all(c.start == 0 and c.stop == d for c, d in zip(cut, shape, strict=True)) else whole[cut].contiguous()


def _slice_bytes(dtype: str, cut: tuple[slice, ...]) -> int:
    return math.prod(s.stop - s.start for s in cut) * _WIDTH[dtype]


def rank_bytes(tensors: Iterable[tuple[str, str, Sequence[int]]], rank: int, world: int, n_experts: int,
               layout: str | None = None) -> int:
    """Bytes rank `rank` keeps of a tensor table, (name, safetensors dtype, shape) per tensor, at the stored widths.
    `mtp.*` is left out: the cut covers the main stack, and MTP is speculative."""
    total = 0
    for name, dtype, shape in tensors:
        if name.startswith("mtp."):
            continue
        cut = rank_slice(name, shape, rank, world, n_experts, layout)
        if cut is not None:
            total += _slice_bytes(dtype, cut)
    return total


def read_tensor_table(path: Any) -> list[tuple[str, str, tuple[int, ...]]]:
    """tensors.tsv (name, dtype, comma shape[, count]) as one row per tensor; an `{e}` row expands to its count of
    experts (384 in the main stack, 128 in the MTP layers)."""
    rows = []
    with open(path) as file:
        for line in file:
            name, dtype, shape, *count = line.rstrip("\n").split("\t")
            dims = tuple(int(d) for d in shape.split(","))
            if "{e}" in name:
                rows += [(name.format(e=e), dtype, dims) for e in range(int(count[0]))]
            else:
                rows.append((name, dtype, dims))
    return rows


def rank_parameters(pmap: Any, plan: Any, shard: TPShard,
                    shapes: Mapping[str, tuple[str, Sequence[int]]] | None = None) -> Any:
    """The ParameterMap rank `shard.rank` loads: `pmap` (of the uncut `plan`) with every entry moved to its rank op,
    the routed experts it does not hold made unused (the loader streams them past), and stored bytes and packed
    shapes at the cut. `shapes`: checkpoint tensor -> (dtype, shape), `pmap.shapes` when None. ShardError when a
    tensor feeding a cut plan weight has no cut rule, or a cut would split an FP8 scale block."""
    from superinfer.mpk.builders import packed as packing
    from superinfer.mpk.builders.weights import ParameterMap

    shapes = pmap.shapes if shapes is None else shapes
    n = {k: val for k, (val, _) in plan.derived.items()}["n_routed_experts"]
    position = {src: i for i, src in enumerate(shard.source) if src is not None}
    out = ParameterMap(config=pmap.config)
    for name, (index, key) in pmap.entries.items():
        dtype, shape = shapes[name]
        cut = rank_slice(name, shape, shard.rank, shard.world, n, shard.moe_layout)
        if key in _CUT_WEIGHTS and split_axis(name, shard.moe_layout) is None:
            raise ShardError(f"checkpoint tensor {name} feeds the cut weight {key}, but no cut rule names it")
        if cut is None:
            out.unused_tensors.append(name)
            scale = pmap.packed[name].scale if name in pmap.packed else None
            if scale:
                out.unused_tensors.append(scale)
            continue
        out.entries[name] = (position[index], key)
        out.nbytes[name] = _slice_bytes(dtype, cut)
        out.shapes[name] = (dtype, tuple(s.stop - s.start for s in cut))
        if name in pmap.packed:
            record = pmap.packed[name]
            sdtype, sshape = shapes[record.scale]
            scut = rank_slice(record.scale, sshape, shard.rank, shard.world, n, shard.moe_layout)
            axis = split_axis(name, shard.moe_layout)
            logical = list(record.shape)
            width = logical[axis] // shape[axis] if isinstance(axis, int) else 1  # FP4 columns: 2 lanes a byte
            # an FP8 cut along either axis, and an FP4 one along K, must keep whole 32-lane scale blocks
            if isinstance(axis, int) and (record.fmt == packing.FP8 or (record.fmt == packing.FP4 and axis == 1)):
                lo, hi = cut[axis].start * width, cut[axis].stop * width
                if lo % packing.BLOCK or (hi - lo) % packing.BLOCK or scut[axis].start * packing.BLOCK != lo:
                    raise ShardError(f"{name}: the rank {shard.rank} cut [{lo}, {hi}) of axis {axis} splits a "
                                     f"{packing.BLOCK}-wide scale block")
            if isinstance(axis, int):
                logical[axis] = (cut[axis].stop - cut[axis].start) * width
            out.packed[name] = packing.PackedTensor(name, record.scale, record.fmt, tuple(logical))
            out.scale_of[record.scale] = name
            out.nbytes[record.scale] = _slice_bytes(sdtype, scut)
            out.shapes[record.scale] = (sdtype, tuple(s.stop - s.start for s in scut))
    out.unused_tensors = sorted(set(pmap.unused_tensors) | set(out.unused_tensors))
    labels = {f"{op.name}#{op.index}": f"{op.name}#{position[op.index]}" for op in plan.ops}
    out.unmapped_ops = [labels.get(label, label) for label in pmap.unmapped_ops]
    out.reasons = {labels.get(label, label): why for label, why in pmap.reasons.items()}
    return out


def main(argv: list[str] | None = None) -> int:
    import argparse
    import json

    p = argparse.ArgumentParser(description="per-rank stored bytes of a tensor table under the (N, N, N) cut")
    p.add_argument("--tensors", required=True, help="tensors.tsv")
    p.add_argument("--config", required=True, help="config.json")
    p.add_argument("--world", type=int, default=WORLD)
    p.add_argument("--moe-layout", choices=MOE_LAYOUTS, help="the routed experts' layout [MPK_MOE_LAYOUT, else tp]")
    a = p.parse_args(argv)
    t = json.loads(open(a.config).read())
    t = t.get("text_config", t)
    rows = read_tensor_table(a.tensors)
    layout = moe_layout(a.moe_layout)
    per = [rank_bytes(rows, r, a.world, t["n_routed_experts"], layout) for r in range(a.world)]
    main_bytes = sum(_slice_bytes(d, tuple(slice(0, x) for x in s)) for n_, d, s in rows if not n_.startswith("mtp."))
    for r, m in enumerate(per):
        print(f"rank {r}: {m} B = {m / 1e9:.3f} GB (MoE layout {layout})")
    print(f"main stack {main_bytes / 1e9:.3f} GB over {len(rows)} tensors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
