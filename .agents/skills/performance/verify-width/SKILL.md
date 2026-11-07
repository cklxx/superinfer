---
name: verify-width
description: "Use when a change moves how many rows the target verifies per step (draft length k, adaptive or variable width). Decides what a verify row costs and whether moving the width can pay."
version: 1.0.0
---
# verify-width

width today → M = 6 rows at k=5, fixed ← MEASURED(run 58)
K 5/6/7 on B → +178 µs ITL p50 per increment, the two agreeing to 1 µs ← MEASURED(run 58, unpaired)
that 178 → c_v (one verify row) + c_d (one drafter position); adaptive width buys only c_v ← MODEL
c_v on B → ≈ 51 µs/row, range [18, 78] ← MODEL
verify graph at batch 1 → weight-bound, so near-flat in rows ← MEASURED(dt3r2, 1×H200 NVL; run 56; run 26)
oracle ceiling → 2.935 × c_v = 151 µs/step [53, 229] against the B bar (lever-sizing) ← MODEL
break-even → c_v = 33.8 µs/row; below it no predictor clears the bar ← MODEL
mechanism → only measurement is A's ~1000 µs/step, 6.6× the ceiling ← MEASURED(superinfer/docs/optimization-log.md 10-30)
verdict on B → NOGO by model ← docs/reports/adaptive-verification-b.md
reopen ? c_v measured > 34 µs/row (verify-graph span at 5 vs 6 rows, drafting held at k=5) : closed
AL and per-position acceptance at each k → drafter-acceptance
the K-sweep arms the 178 comes from → drafter-acceptance references/k-sweep-run58.md

the arithmetic, and where the model is weakest → references/adaptive-verification-b.md
