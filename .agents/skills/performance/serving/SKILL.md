---
name: serving
description: "Use when a question is about superinfer serving speed or how to measure it (DeepSeek-V4.1-Flash, 4×H200 TP4, spec decode, batch 1). Routes to the node that answers it."
version: 1.0.0
---
# serving

Read which term of tok/s per user = AL / (T_draft + T_verify + T_other) a change moves, and know the verify graph's 82% share is weight-bound and near-flat in rows, so the ratio moves through AL or the outside-verify 18%, not through re-timing a kernel inside the 82% ← MODEL (superinfer/docs/optimization-rules.md §1), MEASURED(run 56)
setting → DeepSeek-V4.1-Flash, 4×H200 SXM TP4, DSpark k=5, batch 1 ← superinfer/docs/optimization-log.md
every change → names its part (drafting, verification, acceptance), the term it moves, and its side effect on the other terms
lever ledger → never deleted, superseded → superinfer/docs/optimization-log.md

82% looks like the whole lever; it is share, not headroom, and a kernel-level gain inside it still leaves the ratio where it was ← MEASURED(run 56)

a change that only re-times a kernel in the verify graph → stop and size it through AL or the outside-verify 18% first; if neither moves, the lever cannot reach the bar → lever-sizing

"may this number be quoted or credited?" ? claim-admissibility : next
"where does one step's time go?" ? step-anatomy : next
"is lever X worth building?" ? lever-sizing : next
"drafter, k, rejection method, draft graph" ? drafter : next
"MoE layer, experts, shared expert" ? moe : —
