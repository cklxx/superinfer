---
name: step-anatomy
description: "Use when asking where one decode step's time goes on the current base, or which block a change must move. Decides the block and routes to its node."
version: 1.0.0
---
# step-anatomy

Read the verify graph's 82% of the step first, but treat it as share, not headroom: at a 5211 µs median the verify graph is 4287 µs, outside-verify work can only take the remaining ~18%, and the graph is weight-bound ← MEASURED(run 56)
B base → current base since 11-03; A stack → frozen, numbers kept for reference only
verify critical path, B → LowBatchMoE 1525 µs (34.8%), DenseFp8Gemm 649, Lamport AR 350, SmallDecode ≈ 300, IdxLogits 185, CombineInvRope 174, router 146 ← MEASURED(run 56)
outside verify, B → ~910 µs: drafter graph 581, post-forward graph 182, metadata graph 48, eager 35–40 ← MEASURED(run 56)
host → leads the GPU by 3–7 ms → step is GPU-bound ← MEASURED(run 56)
mHC side pair → inflates the attention chain kernel it co-runs with by ~4 µs/layer (≈ 140–160 µs/step); placement does not help ← MEASURED(1×H200 NVL, si-attn 11-06)

the A→B 1.37× is two unpaired runs (598.8 vs 437.8 tok/s p50 synthetic) and node spread ~6% eats most of it; never use it for a small-decimal comparison ← MEASURED(runs 43/41)

outside-verify work can only take ~18% → route every outside lever to draft-overhead and size it there; a verify-graph lever must move AL or the row cost, because the graph is weight-bound and near-flat in rows → verify-width

"MoE row" ? moe : next
"drafter graph, post-forward, Markov, eager tail" ? draft-overhead : next
"cost of one more or fewer verify row" ? verify-width : next
"attention, indexer, dense, boundary rows" ? superinfer/docs/optimization-log.md Verification table : —

B per-kernel table and dense pin carry → references/b-base-verify-chain.md
A stack step split (drafter break-even inputs) → references/a-stack-step.md
