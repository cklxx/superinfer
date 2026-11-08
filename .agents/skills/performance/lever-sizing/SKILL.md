---
name: lever-sizing
description: "Use when deciding whether an optimization idea is worth building or renting for. Decides the bar it must clear and the block verdict (CONTINUE / PROTOTYPE-ONLY / STOP)."
version: 1.0.0
---
# lever-sizing

Read the MODEL upper bound against the bar before building: 2% of tok/s is ~99 µs/step on B and ~170 µs/step or AL +0.078 on A, and a bound under it is not built unless already built and passing its gate ← MODEL (superinfer/docs/optimization-rules.md §1)
run 56's 5211 is nsys at ~136K context → 104 µs/step; it flips no verdict, and the rules still quote 170 for A (derivation: docs/reports/adaptive-verification-b.md §1)
headroom table → every kernel type ≥ 2% of verify kernel time gets a row; blocks + gaps reconcile to graph time within 5% ← policy (superinfer/docs/optimization-rules.md §2)
verify forward size → 931 launches of 38 kernel types; top 15 types = 95% of kernel time ← MEASURED(run 19)
bytes floor → MODEL bytes ÷ 4.04 TB/s; a reference, never a target ← MEASURED(PR #470, head GEMV 331 MB in 81.9 µs)
step-delta MODEL → DAG what-if on a node trace, not chain-linear
claim frozen before a rental (interval, falsifier, mutant) → evidence-chain
sized / closed lever list → superinfer/docs/optimization-log.md status "sized" and "closed"

a per-call percentage is not a step gain: router GEMM retune −5.3% = 8.7 µs/step, below the ~99 µs bar; chain-linear step MODELS are wrong by 89–90 vs 19.1 µs; 6× K reads needed 7.31 TB/s against a 4.8 TB/s peak, so that MODEL is impossible ← MEASURED(1×H200 NVL, 11-06; run 27), MODEL

≥ 85% of 4.04 TB/s → stop tuning that kernel and move to scheduling; its demonstrated ceiling is spent
nothing faster demonstrated, < 60% of 4.04 TB/s and ≥ 2× bytes floor → PROTOTYPE-ONLY: run the cheapest harness test next, not a rental
gap to best demonstrated ≥ bar and a named change ? CONTINUE : next
