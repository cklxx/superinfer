---
name: lever-sizing
description: "Use when deciding whether an optimization idea is worth building or renting for. Decides the bar it must clear and the block verdict (CONTINUE / PROTOTYPE-ONLY / STOP)."
version: 1.0.0
---
# lever-sizing

significance bar → 2% of tok/s; A stack: ~170 µs/step or AL +0.078 at step 8.5 ms, AL 3.881 ← MODEL (superinfer/docs/optimization-rules.md §1)
significance bar on B → 0.02 × 4961 ≈ 99 µs/step ← MODEL (step from run 58 rk5, unprofiled); run 56's 5211 is nsys at ~136K context → 104, flips no verdict; rules still quote 170 (derivation: docs/reports/adaptive-verification-b.md §1)
MODEL upper bound < bar → not built, unless already built and passing its gate
headroom table → every kernel type ≥ 2% of verify kernel time gets a row; blocks + gaps reconcile to graph time within 5% ← policy (superinfer/docs/optimization-rules.md §2)
verify forward size → 931 launches of 38 kernel types; top 15 types = 95% of kernel time ← MEASURED(run 19)
bytes floor → MODEL bytes ÷ 4.04 TB/s; reference, never target ← MEASURED(PR #470, head GEMV 331 MB in 81.9 µs)
gap to best demonstrated ≥ bar and a named change ? CONTINUE : next
nothing faster demonstrated, < 60% of 4.04 TB/s and ≥ 2× bytes floor ? PROTOTYPE-ONLY (cheapest harness test next) : STOP
≥ 85% of 4.04 TB/s ? STOP : —
hypothesis → checked against 4.8 TB/s peak before sizing (6× K reads needed 7.31 TB/s) ← MODEL
step-delta MODEL → DAG what-if on a node trace, not chain-linear (chain-linear error 89–90 µs vs 19.1) ← MEASURED(run 27)
claim frozen before a rental (interval, falsifier, mutant) → evidence-chain
sized / closed lever list → superinfer/docs/optimization-log.md status "sized" and "closed"
