---
name: serving
description: "Use when a question is about superinfer serving speed or how to measure it (DeepSeek-V4.1-Flash, 4×H200 TP4, spec decode, batch 1). Routes to the node that answers it."
version: 1.0.0
---
# serving

tok/s per user = AL / (T_draft + T_verify + T_other); read which term a change moves and its share before its size — the largest term is often the least movable ← MODEL (superinfer/docs/optimization-rules.md §1)
setting → DeepSeek-V4.1-Flash, 4×H200 SXM TP4, DSpark k=5, batch 1 ← superinfer/docs/optimization-log.md
every change → names its part (drafting, verification, acceptance), the term it moves, and its side effect on the other terms
verify graph 82% of the step looks like the whole lever, but share is not headroom: it is weight-bound and near-flat in rows, so the ratio moves through AL or the outside-verify ~18% ← MEASURED(run 56) → verify-width
lever ledger → never deleted, superseded → superinfer/docs/optimization-log.md

"may this number be quoted or credited?" ? claim-admissibility : next
"where does one step's time go?" ? step-anatomy : next
"is lever X worth building?" ? lever-sizing : next
"drafter, k, rejection method, draft graph" ? drafter : next
"MoE layer, experts, shared expert" ? moe : —
