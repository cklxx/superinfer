"""The DSpark draft block pass of DeepSeek-V4.1 as one plan: the checkpoint's three draft layers (mtp.0-2) over k
rows, for the step graph of docs/reports/dspark-heads-sm90.md (step 4) and docs/reports/dspark-multirow.md.

The rows are [golden, noise x (k - 1)] (`dspark_noise_token_id`), read from `BLOCK_TOKENS`: the plan's first op
scatters the golden token (dspark_heads.GOLDEN) into slot 0; the noise slots are written once. They pass through the
three draft layers as the decoder does (hc trunk, sliding-window attention, 128-expert MoE with top-3 routing), with
two differences, as `dspark_executor.block` runs them on the CPU:
- attention is bidirectional inside the block: each kv_gather is a block gather (attrs["block"]), every row reading
  the same window [start - W, start + k), the committed window plus the whole block, so its rows are (k, W + k, D),
  W + k rounded up to a multiple of the split count (`block_width`; the extra rows are invalid, masked);
- the block sits at start = `POSITION` (the commit's new position), not at the pass's own paged metadata: every op
  that reads a position carries attrs["position_from"], and row t is at start + t.
The pass ends at the hidden state (the hc-collapsed x before the final norm) and the logits of each row, the
outputs of the ops marked attrs["dspark_output"] = `HIDDEN` (the head's hc_pre_apply: its x) and `LOGITS` (lm_head:
its logits); the heads (builders/dspark_heads.py) read their row r as hidden_of(r) and logits_of(r). There is no argmax:
the heads' Markov chain picks the drafts.

Layer ids are offset by the target's num_hidden_layers (40..42 in the release), so the draft's KV rings, weights and
tasks do not collide with the target's in the one persistent kernel that runs a whole step; weights.map_parameters
reads layer n_main + i as the checkpoint's mtp.<i>.* (`offset_index`). Embed and head are the target's, the final
norm mtp.<last>.norm.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable, Mapping
from dataclasses import replace
from typing import Any

from superinfer.mpk.builders import dspark_heads

BLOCK_TOKENS = "dspark_block_tokens"  # int64 (k, 1): golden, then noise; a module input, the noise written once
POSITION = "dspark_new_position"  # int32 [1]: the block's first position, dspark_step's commit output
RING = "dspark_swa_l"  # + the draft layer: its window ring; the first shift's store writes it, the block gather reads
BLOCK = "swa_block"  # (1, k, record): the draft block's own KV records, slot pos % k (patch 0038)
HIDDEN, LOGITS = "dspark_hidden", "dspark_logits"  # (k, H) and (k, vocab)
# ops whose task reads a token position (RoPE, ring slot, window end): in the draft pass it comes from POSITION
POSITION_OPS = ("swa_kv_store", "kv_gather", "attend_split", "attn_inverse_rope", "kv_compress", "index_q_prep",
                "index_k_store", "index_topk")


def draft_config(cfg: Mapping[str, Any]) -> dict:
    """The release config as the draft's own decoder: its three layers, window-only, the DSpark experts."""
    cfg = copy.deepcopy(dict(cfg))
    t = cfg["text_config"]
    n = t["num_nextn_predict_layers"]
    t.update(
        num_hidden_layers=n,
        n_routed_experts=t["dspark_n_routed_experts"],
        num_experts_per_tok=t["dspark_num_experts_per_tok"],
        first_k_dense_replace=0,
        compress_ratios=[0] * (2 * n),
        kv_source_layer_ids=list(range(n)),
        index_source_layer_ids=list(range(n)),
        engram_layer_ids=[],
    )
    return cfg


def draft_aliases(tensors: Iterable[str], last: int) -> dict[str, str]:
    """Draft-plan tensor name -> checkpoint name, for a plan of its own (layers 0..2): the mtp.* layers as layers.*,
    the shared embedding and head."""
    aliases = {"embed.weight": "embed.weight", "head.weight": "head.weight", "norm.weight": f"mtp.{last}.norm.weight"}
    for name in tensors:
        if name.startswith("mtp.") and name.split(".", 2)[2].startswith(("attn", "ffn", "hc_")):
            aliases[name.replace("mtp.", "layers.", 1)] = name
    return aliases


def draft_index(index: Any, aliases: Mapping[str, str]) -> Any:
    """A weights.CheckpointIndex of the draft as a plan of its own: draft_config, and the aliased tensors."""
    return replace(index, config=draft_config(index.config),
                   tensors={name: index.tensors[src] for name, src in aliases.items() if src in index.tensors})


def offset_index(index: Any) -> Any:
    """A weights.CheckpointIndex of the offset draft plan: the checkpoint's own, whose layer n_main + i
    weights.map_parameters already reads as mtp.<i>, with its final norm mtp.<last>.norm."""
    t = index.config.get("text_config", index.config)
    return replace(index, tensors={**index.tensors,
                                   "norm.weight": index.tensors[f"mtp.{t['num_nextn_predict_layers'] - 1}.norm.weight"]})


def block_splits(width: int) -> int:
    """Split-KV tasks over a block gather of `width` rows, as v41_attention plans a window (attn_kv_tile rows each)."""
    from superinfer.mpk.builders.v41_attention import attn_kv_tile

    return -(-width // attn_kv_tile())


def block_width(width: int) -> int:
    """The block gather's rows: W + k rounded up to a multiple of its split count (the split takes equal shares, and
    v41_sparse_mla_split asserts it); the rows past W + k are invalid, masked as the gather's rows past kv_len are."""
    splits = block_splits(width)
    return splits * -(-width // splits)


def build_dspark_draft_plan(config: Mapping[str, Any], *, k: int | None = None, seq_len: int, max_new: int,
                            offset: bool = True, weights: str | None = None) -> Any:
    """The draft block pass for k rows (default `dspark_block_size`). `seq_len + max_new` is the request's extent, as
    for the target plan; `offset` False numbers the draft layers 0..2 (a plan of its own)."""
    from superinfer.mpk.builders.deepseek_v4_1 import PlanOp, build_v41_graph

    t = config.get("text_config", config)
    k = int(t["dspark_block_size"]) if k is None else k
    n_main = int(t["num_hidden_layers"]) if offset else 0
    plan = build_v41_graph(draft_config(config), seq_len=seq_len, max_new=max_new, rows=k, weights=weights)
    ops = [PlanOp("dspark_draft_scatter", "dspark", None, inputs={dspark_heads.GOLDEN: (1, 1)},
                  outputs={BLOCK_TOKENS: (k, 1)}, dtype=plan.dtype, weight_format=plan.weights,
                  attrs={"k": k, "slot": 0})]
    for op in plan.ops:
        if op.name in ("argmax_partial", "argmax_reduce"):
            continue
        op = replace(op, inputs=dict(op.inputs), outputs=dict(op.outputs), attrs=dict(op.attrs))
        if op.layer is not None:
            op.layer += n_main
        if op.name == "embedding":
            op.inputs = {BLOCK_TOKENS: op.inputs.pop("tokens")}
        if op.name == "swa_kv_store":  # the block's own records, never the ring (patch 0038)
            ((_, (_, _, record)),) = op.outputs.items()
            op.outputs = {BLOCK: (1, k, record)}
        if op.name == "kv_gather":
            ring = op.inputs.pop("swa_cache")  # the layer's draft window; the heads' first shift writes it
            op.inputs[f"{RING}{op.layer}"], op.inputs[BLOCK] = ring, (1, k, ring[2])
            rows, width, dim = op.outputs["rows"]
            op.outputs["rows"] = (rows, block_width(width + k), dim)
            op.attrs["block"] = True
            op.attrs["sliding_window"] = width  # the model's window; the padded width's tail is invalid
        if op.name == "attend_split":
            rows, width, dim = op.inputs["rows"]
            op.inputs["rows"] = (rows, block_width(width + k), dim)
            op.outputs["partial"] = partial = (rows, block_splits(width + k), *op.outputs["partial"][2:])
        if op.name == "attend_merge":
            op.inputs["partial"] = partial  # the layer's split, just before it
        if op.layer is not None and op.name in POSITION_OPS:
            op.attrs["position_from"] = POSITION
        if op.layer is None and op.name == "hc_pre_apply":
            op.attrs["dspark_output"] = HIDDEN  # its x
        if op.name == "lm_head":
            op.attrs["dspark_output"] = LOGITS  # its logits
        ops.append(op)
    if not any(op.attrs.get("dspark_output") == HIDDEN for op in ops):
        raise ValueError("the DSpark draft plan needs the hc trunk: its hidden is the head's hc_pre_apply output")
    return replace(plan, model_type="dspark_draft", include_mtp=False,
                   ops=[replace(op, index=i) for i, op in enumerate(ops)])


ACCEPTED = "dspark_accepted"  # int32 (1,): mtp_verify_strict's count, accepted drafts + 1 (dspark_step)
Z = "dspark_z"  # (R, H): the heads' first shift, main_norm(main_proj([a | b | c])) of the verify pass's rows


def window_store_ops(config: Mapping[str, Any], *, committed: int, k: int | None = None, seq_len: int,
                     max_new: int) -> list[Any]:
    """The draft-window KV store of one verify pass (docs/reports/dspark-heads-sm90.md, the first shift): for each
    draft layer, its Wkv projection alone (`Wkv.A`, DeepInfer's prefill_only main_kv_proj) over the first shift's
    `committed` rows `Z`: the store keeps only the KV columns of q_a_kv, each output column of the linear is its own
    dot product, and `dspark_executor.DSparkCPU.propose` applies the Wkv slice alone; then its swa_kv_store into
    that layer's ring (`RING` + layer, the ring the draft pass's block gather reads, as the k-row plan sizes it), rows
    t < `ACCEPTED` only, at the verify pass's own positions. Layer ids and weights are the offset draft plan's
    (offset_index)."""
    plan = build_dspark_draft_plan(config, k=k, seq_len=seq_len, max_new=max_new)
    rings = {op.layer: op.inputs[f"{RING}{op.layer}"] for op in plan.ops if op.name == "kv_gather"}
    ql = int(config.get("text_config", config)["q_lora_rank"])
    ops = []
    for op in plan.ops:
        if op.name not in ("q_a_kv_proj", "swa_kv_store"):
            continue
        op = replace(op, inputs=dict(op.inputs), outputs=dict(op.outputs), attrs=dict(op.attrs), index=-1)
        op.attrs.pop("position_from", None)  # the verify pass's rows: its paged metadata places them
        if op.name == "q_a_kv_proj":
            (key, (_, h)), = op.inputs.items()
            ((rows, _),) = op.weights.values()  # Wq.A|Wkv.A: q_lora_rank + the KV head's columns
            op.inputs = {Z: (committed, h)}
            op.outputs = {key2: (committed, rows - ql) for key2 in op.outputs}
            op.weights = {"Wkv.A": (rows - ql, h)}
        else:
            op.inputs = {key: (committed, *shape[1:]) for key, shape in op.inputs.items()} | {ACCEPTED: (1,)}
            op.inputs["q_a_kv"] = (committed, op.inputs["q_a_kv"][1] - ql)
            op.outputs = {f"{RING}{op.layer}": rings[op.layer]}  # the ring, not the draft pass's block buffer
        ops.append(op)
    return ops

