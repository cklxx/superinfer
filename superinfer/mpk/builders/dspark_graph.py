"""One DSpark speculative step of DeepSeek-V4.1 as one persistent kernel's graph (docs/reports/dspark-heads-sm90.md,
the step graph): four module plans registered in order into a kernel of k + 1 batched tokens under MPK_SPEC_DECODE.

  target  the V4.1 decoder over k + 1 rows (the golden token and the previous step's k drafts, tokens[step ..
          step + k]), its three DSpark features marked (dspark_heads.mark_features); its argmax ids are the
          verify's `dspark_step.TARGET_IDS`
  front   dspark_step up to the heads' last shift: the accept (count, golden, the block's position
          `dspark_draft.POSITION`), then the first shift over the k + 1 rows and the draft-window store of all of
          them (dspark_draft.window_store_ops into each draft layer's ring, `dspark_draft.RING`; why all, below)
  draft   the k-row draft block pass (dspark_draft.build_dspark_draft_plan): [golden, noise x (k - 1)] through the
          three draft layers at the block's position; its hidden and logits (`dspark_draft.HIDDEN`, `LOGITS`)
  back    dspark_step's last shift: per row the Markov chain over the draft's hidden and logits rows
          (`dspark_heads.hidden_of`, `logits_of`), the confidence head, the scatters, and the eagle3_commit handoff

Each part keeps its own plan: the draft's config (dspark_draft.draft_config: its experts, window-only) and weight
names (dspark_draft.offset_index) are not the target's. The wiring shares one tensor namespace across the parts, so
a name a later part reads binds to the earlier part's producer.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

PARTS = ("target", "front", "draft", "back")


def prefill_rows() -> int | None:
    """MPK_PREFILL_ROWS=R: the step graph's target and front at R rows (build_dspark_graph's `prefill_rows`), so a
    prefill pass feeds R prompt tokens while a verify pass stays at k + 1 (MPK_SPEC_DECODE_ROWS). Unset: None, k + 1
    rows as before. 2..R_MAX (the rings hold R_MAX rows past the window)."""
    from superinfer.mpk.builders.deepseek_v4_1 import R_MAX

    value = os.environ.get("MPK_PREFILL_ROWS", "")
    if not value:
        return None
    if not value.isdigit() or not 2 <= int(value) <= R_MAX:
        raise ValueError(f"MPK_PREFILL_ROWS={value!r}: 2..{R_MAX} rows a prefill pass")
    return int(value)


@dataclass(frozen=True)
class StepGraph:
    k: int
    parts: tuple[tuple[str, Any], ...]  # (name, plan) in registration order, `PARTS`

    def plan(self, name: str) -> Any:
        return dict(self.parts)[name]


def _renumber(plan: Any, ops: list[Any]) -> Any:
    """`ops` of `plan` as a plan of their own, indices 0.., a head row's `weight_from` moved with its owner."""
    index = {op.index: i for i, op in enumerate(ops)}
    out = []
    for i, op in enumerate(ops):
        attrs = dict(op.attrs)
        if "weight_from" in attrs:
            attrs["weight_from"] = index[attrs["weight_from"]]  # the owner is in the same part
        out.append(replace(op, index=i, attrs=attrs))
    return replace(plan, ops=out)


def build_dspark_graph(config: Mapping[str, Any], *, k: int | None = None, seq_len: int, max_new: int,
                       argmax_tasks: int = 1, weights: str | None = None, prefill_rows: int | None = None,
                       **target_options: Any) -> StepGraph:
    """The step graph for k drafts (default `dspark_block_size`); `seq_len + max_new` the request's extent.
    `prefill_rows`: the target and the front (its first shift and draft-window store) at max(k + 1, prefill_rows)
    rows, a prefill chunk's width; a verify pass still feeds k + 1 (the kernel's MPK_SPEC_DECODE_ROWS) and its idle
    rows' tasks stop at the step's live count. `target_options`: build_v41_graph's own (drop_engram_layers, ...)."""
    from superinfer.mpk.builders import dspark_draft, dspark_heads, dspark_step
    from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph

    cfg = config.get("text_config", config)
    k = int(cfg["dspark_block_size"]) if k is None else k
    rows = max(k + 1, prefill_rows or 0)
    target = dspark_heads.mark_features(
        build_v41_graph(config, seq_len=seq_len, max_new=max_new, rows=rows, argmax_tasks=argmax_tasks,
                        weights=weights, **target_options), config)
    step = dspark_step.build_dspark_step_plan(config, k=k, argmax_tasks=argmax_tasks, weights=weights,
                                              committed=rows, window=(seq_len, max_new))
    last = next(i for i, op in enumerate(step.ops) if op.name == "dspark_markov_embed")
    # The window store keeps all k + 1 rows, not the accepted count's: a rejected row sits at a position >= the
    # block's (step + accepted), which the block gather never reads from the ring (its window is below the block,
    # the block comes from the block buffer), it displaces only a position more than the window below the block
    # (the ring is window + R_MAX slots, P-rings), and the next verify pass rewrites it. Without the count the
    # stores read only their projections: the accept task feeding them as well as the golden token's consumers
    # would be a fork and a join producer at once, which the annotated graph cannot represent (one
    # dependent_event a task).
    step = replace(step, ops=[replace(op, inputs={key: shape for key, shape in op.inputs.items()
                                                  if key != dspark_draft.ACCEPTED})
                              if op.name == "swa_kv_store" else op for op in step.ops])
    draft = dspark_draft.build_dspark_draft_plan(config, k=k, seq_len=seq_len, max_new=max_new, weights=weights)
    return StepGraph(k, (("target", target), ("front", _renumber(step, step.ops[:last])), ("draft", draft),
                         ("back", _renumber(step, step.ops[last:]))))
