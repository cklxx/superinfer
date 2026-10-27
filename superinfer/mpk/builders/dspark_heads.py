"""The DSpark heads of DeepSeek-V4.1 as one module plan (docs/reports/dspark-heads-sm90.md).

The draft side of a DSpark step around the draft block pass, from `dspark_executor.DSparkCPU.propose`:

  first shift  the residual stream entering the three `dspark_target_layer_ids` layers -> [a | b | c] (glue
               `dspark_features`) -> `mtp.0.main_proj` (FP8 32x32 in the release) -> `mtp.0.main_norm` RMSNorm: the
               projected target features the draft layers' window KV is built from, over the verify pass's rows
               (`committed`; `mark_features` names their producers in the target plan).
  last shift   per draft row i, in order: the Markov embedding of the previous token (row 0: the golden token,
               row i: row i-1's draft), its rank-`dspark_markov_rank` product added to the row's draft logits, the
               argmax of that sum as draft i; then the confidence head (glue `dspark_confidence`),
               sigmoid([hidden_i | e_i] . w) in fp32, over the row's pre-norm hidden and its Markov embedding.

The last shift's ops are batch 1: row i's embedding needs row i-1's argmax, so the `rows` draft rows are unrolled.
The module's inputs (`MODULE_INPUTS`) are buffers the step graph's producers write: the target pass's three
features, each draft row's hidden and logits, and the golden token. The draft block pass,
the verify tasks and the window-KV store are not in this plan.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

FEATURES = tuple(f"dspark_feature_{j}" for j in range(3))
GOLDEN = "dspark_golden"
HIDDEN = "dspark_hidden"  # (rows, H): the draft rows' pre-norm hidden (dspark_draft.HIDDEN), the confidence's input
CHAIN = "dspark_chain"  # int64 (rows, 1): the Markov chain's inputs, the golden token then drafts 0 .. rows - 2
DRAFTS = "dspark_drafts"  # int64 (1, rows): the drafts, the step's hand-off reads them
EMBEDS = "dspark_e"  # (rows, H_rank): the chain's Markov embeddings, the confidence's input


def hidden_of(row: int) -> str:
    return f"dspark_hidden_{row}"


def logits_of(row: int) -> str:
    return f"dspark_logits_{row}"


def module_inputs(rows: int) -> dict[str, str]:
    """The heads plan's caller-written inputs and their dtypes, for `rows` draft rows."""
    names = {name: "bf16" for name in FEATURES} | {GOLDEN: "int64", HIDDEN: "bf16"}
    for row in range(rows):
        names[hidden_of(row)] = names[logits_of(row)] = "bf16"
    return names


def mark_features(plan: Any, config: Mapping[str, Any]) -> Any:
    """`plan` (the target pass; its verify at R = k + 1 rows) with the producer of each feature marked
    attrs["dspark_output"] = FEATURES[j]: the last op before layer dspark_target_layer_ids[j]'s attn_norm that writes
    x (with the hc trunk, that layer's attn-site hc_pre_apply). Its (R, H) output is the residual stream entering the
    layer, the CPU runtime's observations[p]["features"][layer]."""
    from dataclasses import replace

    targets = list(config.get("text_config", config)["dspark_target_layer_ids"])
    ops, last_x, marked = [replace(op, attrs=dict(op.attrs)) for op in plan.ops], None, set()
    for op in ops:
        if op.name == "attn_norm" and op.layer in targets and op.layer not in marked:
            if last_x is None:
                raise ValueError(f"no op writes x before layer {op.layer}'s attn_norm")
            last_x.attrs["dspark_output"] = FEATURES[targets.index(op.layer)]
            marked.add(op.layer)
        if "x" in op.outputs:
            last_x = op
    if marked != set(targets):
        raise ValueError(f"the plan lacks the DSpark feature layers {sorted(set(targets) - marked)}")
    return replace(plan, ops=ops)


def build_dspark_heads_plan(config: Mapping[str, Any], *, rows: int | None = None, argmax_tasks: int = 1,
                            weights: str | None = None, committed: int = 1,
                            window: tuple[int, int] | None = None) -> Any:
    """The heads' ops for `rows` draft rows (default `dspark_block_size`) and a first shift over `committed` rows:
    1, or the verify pass's k + 1 (its features, of which the accepted ones feed the draft window). `window`
    (seq_len, max_new, the request's extent) adds the draft-window KV store after the first shift
    (dspark_draft.window_store_ops, k = `rows`)."""
    from superinfer.mpk.builders.deepseek_v4_1 import (
        DTYPE_BYTES, GraphPlan, PlanOp, _op_bytes, _task_op, derive_dims, releases_packed)

    cfg = config.get("text_config", config)
    rows = int(cfg["dspark_block_size"]) if rows is None else rows
    h, vocab, rank = int(cfg["hidden_size"]), int(cfg["vocab_size"]), int(cfg["dspark_markov_rank"])
    targets = list(cfg["dspark_target_layer_ids"])
    if len(targets) != 3 or rows < 1 or committed < 1 or vocab % argmax_tasks:
        raise ValueError("DSpark heads need 3 target layers, at least one draft row and argmax tasks dividing vocab")
    weights = weights or ("w4a8" if releases_packed(dict(config)) else "bf16")
    n_main, last = int(cfg["num_hidden_layers"]), int(cfg["num_nextn_predict_layers"]) - 1
    first, final = n_main, n_main + last  # mtp.0 holds main_proj/main_norm, mtp.<last> the Markov/confidence heads
    one = 1  # the last shift is batch 1 (module docstring)
    c = committed
    ops: list[tuple[int, Any]] = [
        (first, PlanOp("dspark_features", "dspark", None, inputs={name: (c, h) for name in FEATURES},
                       outputs={"dspark_f": (c, 3 * h)}, attrs={"target_layers": targets})),
        (first, _task_op("linear_layer", "dspark_main_proj", "dspark", c, inputs={"dspark_f": (c, 3 * h)},
                         outputs={"dspark_y": (c, h)}, weights={"dspark.main_proj": (h, 3 * h)})),
        (first, _task_op("rmsnorm_layer", "dspark_main_norm", "dspark", c, inputs={"dspark_y": (c, h)},
                         outputs={"dspark_z": (c, h)}, weights={"dspark.main_norm.weight": (h,)})),
    ]
    if window is not None:
        from superinfer.mpk.builders.dspark_draft import window_store_ops

        ops += [(op.layer, op) for op in window_store_ops(config, committed=c, k=rows, seq_len=window[0],
                                                         max_new=window[1])]
    previous = GOLDEN
    owners: dict[str, int] = {}  # op name -> the index of row 0's op, whose weight later rows read (`weight_from`)
    for row in range(rows):
        e, logits, token = f"dspark_e_{row}", f"dspark_markov_logits_{row}", f"dspark_token_{row}"
        ops += [
            (final, _task_op("embed_layer", "dspark_markov_embed", "dspark", one, inputs={previous: (one, 1)},
                             outputs={e: (one, rank)}, weights={"dspark.markov_embed": (vocab, rank)},
                             attrs={"row": row})),
            (final, _task_op("linear_with_residual_layer", "dspark_markov_head", "dspark", one,
                             inputs={e: (one, rank), logits_of(row): (one, vocab)}, outputs={logits: (one, vocab)},
                             weights={"dspark.markov_head": (vocab, rank)},
                             attrs={"row": row, "residual": logits_of(row)})),
            (final, _task_op("argmax_partial_layer", "dspark_markov_argmax", "dspark", one,
                             inputs={logits: (one, vocab)},
                             outputs={"partial_value": (one, argmax_tasks), "partial_index": (one, argmax_tasks)},
                             attrs={"row": row})),
            (final, _task_op("argmax_reduce_layer", "dspark_markov_token", "dspark", one,
                             inputs={"partial_value": (one, argmax_tasks), "partial_index": (one, argmax_tasks)},
                             outputs={token: (one, 1)}, attrs={"row": row})),
        ]
        previous = token
    # After the chain: the collect (patch 0040) gathers the golden token and the drafts into the chain and the
    # drafts buffer, the chain's embeddings are recomputed in one batched task, and one confidence task runs over
    # all rows. Per row, the confidence would join the draft's hidden with the row's embedding while both also feed
    # another task (row 0: the final norm, the Markov head), which the annotated graph cannot represent; and k
    # scatters into one buffer are k full writers, of which a reader is ordered after the last only.
    tokens = {f"dspark_token_{row}": (one, 1) for row in range(rows)}
    ops += [
        (final, PlanOp("dspark_collect", "dspark", None, inputs={GOLDEN: (one, 1)} | tokens,
                       outputs={CHAIN: (rows, 1), DRAFTS: (1, rows)}, attrs={"k": rows})),
        (final, _task_op("embed_layer", "dspark_markov_embed", "dspark", rows, inputs={CHAIN: (rows, 1)},
                         outputs={EMBEDS: (rows, rank)}, weights={"dspark.markov_embed": (vocab, rank)},
                         attrs={"row": rows})),  # weight_from row 0's embed (below)
        (final, PlanOp("dspark_confidence", "dspark", None, inputs={HIDDEN: (rows, h), EMBEDS: (rows, rank)},
                       outputs={"dspark_confidences": (rows, 1)}, weights={"dspark.confidence": (1, h + rank)})),
    ]
    nbytes = DTYPE_BYTES["bf16"]
    plan_ops = []
    for index, (layer, op) in enumerate(ops):
        op.index, op.layer, op.weight_format = index, layer, weights
        op = _op_bytes(op, nbytes)
        if op.weights and op.attrs.get("row", 0) > 0:  # one copy of each head: counted, mapped and loaded on row 0
            op.attrs["weight_from"] = owners[op.name]
            op.param_bytes = 0
        elif op.weights:
            owners[op.name] = index
        plan_ops.append(op)
    return GraphPlan(model_type="dspark_heads", batch=1, seq_len=1, max_new=rows, dtype="bf16", device="cpu",
                     target_cc=90, attention_impl="dspark heads module", include_mtp=False, ops=plan_ops,
                     derived=derive_dims(cfg), unmodeled={}, kv_cache_bytes=0, weights=weights,
                     rows=committed)  # the first shift's rmsnorm runs one task per row (grid max_num_batched_tokens)
