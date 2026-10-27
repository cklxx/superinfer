"""One DSpark speculative step of DeepSeek-V4.1 on SM90, as a module plan (docs/reports/dspark-heads-sm90.md).

In persistent-kernel order, for k = `dspark_block_size` drafts:

  verify    mtp_verify_strict: the previous step's k drafts against the target pass's k + 1 argmax ids -> the
            accepted count (accepted drafts + 1) and the k + 1 verified tokens (accepted drafts, then the bonus)
  commit    mtp_accept_commit at the runtime's step: the new position and the committed tokens
  golden    v41_dspark_golden_sm90: verified[accepted - 1], the bonus token, which the Markov head embeds first
  heads     builders/dspark_heads.py: features -> main_proj -> main_norm, then per row the Markov chain and the
            confidence head (k draft ids, k confidences)
  scatter   mtp_token_scatter / mtp_float_scatter: each row's draft id and confidence into slot i of the step's
            [1, k] buffers (the step log reads the confidences)
  hand off  eagle3_commit (MPK_SPEC_DECODE): the target's ids 0..accepted-1 (the accepted drafts, then the bonus,
            the golden token) into the runtime's token row at step + 1, the k drafts after them, new_token_nums =
            accepted (prepare_next_batch advances step by it and feeds tokens[step .. step + k], the next verify
            batch), and the drafts into `PREV_DRAFTS` for the next verify. Rollback is the rejected rows left past
            the next kv_len. mtp_prepare_verify does not fit this runtime: it writes the golden token at step + 1 and
            new_token_nums = k + 1, so step would advance k + 1 per pass whatever was accepted.

Inputs with no producer in this plan (`MODULE_INPUTS`, with the heads module's): the previous step's drafts, the
target pass's k + 1 argmax ids and its three features, each draft row's hidden and logits. Their producers are the
k + 1-row target verify pass and the k-row draft block pass, which the batch-1 V4.1 decoder plan does not yet build
(`dspark_executor.device_missing`).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from superinfer.mpk.builders import dspark_heads

PREV_DRAFTS = "dspark_prev_drafts"
TARGET_IDS = "dspark_target_ids"
ACCEPT_HIST = "dspark_accept_hist"  # int32: eagle3_commit's histogram of the accepted count, then its trace
MODULE_INPUTS = {PREV_DRAFTS: "int64", TARGET_IDS: "int64", ACCEPT_HIST: "int32"}


def accept_hist_size(k: int) -> int:
    """eagle3_ops.cuh eagle3_commit_kernel: bins 0..k + 1, a trace counter, then 16 records of 2k + 2 ints."""
    return k + 3 + 16 * (2 * k + 2)


def build_dspark_step_plan(config: Mapping[str, Any], *, k: int | None = None, argmax_tasks: int = 1,
                           weights: str | None = None, committed: int = 1,
                           window: tuple[int, int] | None = None) -> Any:
    """The step's ops for k drafts (default `dspark_block_size`, the release's 5). `committed` and `window` are the
    heads' (build_dspark_heads_plan): in the step graph (dspark_graph) the first shift runs over the verify pass's
    k + 1 rows and stores the accepted ones into the draft window."""
    from dataclasses import replace

    from superinfer.mpk.builders.deepseek_v4_1 import PlanOp

    cfg = config.get("text_config", config)
    k = int(cfg["dspark_block_size"]) if k is None else k
    heads = dspark_heads.build_dspark_heads_plan(config, rows=k, argmax_tasks=argmax_tasks, weights=weights,
                                                 committed=committed, window=window)
    final = max(op.layer for op in heads.ops)
    accepted, verified = "dspark_accepted", "dspark_verified"
    before = [
        PlanOp("dspark_verify", "dspark", None, inputs={PREV_DRAFTS: (k,), TARGET_IDS: (k + 1,)},
               outputs={accepted: (1,), verified: (k + 1,)}, attrs={"k": k}),
        PlanOp("dspark_commit", "dspark", None, inputs={accepted: (1,), verified: (k + 1,)},
               outputs={"dspark_new_position": (1,), "dspark_committed": (k + 1,), "dspark_committed_count": (1,)},
               attrs={"k": k}),
        PlanOp("dspark_golden", "dspark", None, inputs={accepted: (1,), verified: (k + 1,)},
               outputs={dspark_heads.GOLDEN: (1, 1)}),
    ]
    after = []
    for row in range(k):
        after += [
            PlanOp("dspark_draft_scatter", "dspark", None, inputs={f"dspark_token_{row}": (1, 1)},
                   outputs={"dspark_drafts": (1, k)}, attrs={"k": k, "slot": row}),
            PlanOp("dspark_confidence_scatter", "dspark", None, inputs={f"dspark_confidence_{row}": (1, 1)},
                   outputs={"dspark_confidences": (1, k)}, attrs={"k": k, "slot": row}),
        ]
    after.append(PlanOp("dspark_handoff", "dspark", None,
                        inputs={TARGET_IDS: (k + 1,), "dspark_drafts": (1, k), accepted: (1,),
                                ACCEPT_HIST: (accept_hist_size(k),)},
                        outputs={PREV_DRAFTS: (k,)}, attrs={"k": k}))
    ops = []
    for op in before + heads.ops + after:
        attrs = dict(op.attrs)
        if "weight_from" in attrs:  # re-indexed: the heads' row-0 owner moves by len(before)
            attrs["weight_from"] += len(before)
        layer = op.layer if op.layer is not None else final
        ops.append(replace(op, index=len(ops), layer=layer, attrs=attrs, weight_format=heads.weights))
    return replace(heads, model_type="dspark_step", max_new=k, attention_impl="dspark step module", ops=ops)
