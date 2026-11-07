---
name: serving
description: "Use when a question is about superinfer serving speed or how to measure it (DeepSeek-V4.1-Flash, 4×H200 TP4, spec decode, batch 1). Routes to the node that answers it."
version: 1.0.0
---
# serving

setting → DeepSeek-V4.1-Flash, 4×H200 SXM TP4, DSpark k=5, batch 1 ← ~/projects/superinfer/superinfer/docs/optimization-log.md
tok/s per user → AL / (T_draft + T_verify + T_other) ← MODEL (optimization-rules.md §1)
every change → names its part (drafting, verification, acceptance), the term it moves, and its side effect on the other terms

"may this number be quoted or credited?" ? claim-admissibility : next
"where does one step's time go?" ? step-anatomy : next
"is lever X worth building?" ? lever-sizing : next
"drafter, k, rejection method, draft graph" ? drafter : next
"MoE layer, experts, shared expert" ? moe : not this tree

lever ledger (never deleted, superseded) → ~/projects/superinfer/superinfer/docs/optimization-log.md
