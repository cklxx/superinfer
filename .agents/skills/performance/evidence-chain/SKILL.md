---
name: evidence-chain
description: "Use when an isolated, harness or step-level gain is offered as a serving gain. Decides which chain link the evidence covers and whether that link passes."
version: 1.0.0
---
# evidence-chain

chain → MODEL → harness → serving stamps → matched step delta → e2e A/B; stop at the first failed link
each link → predeclared interval [L, U], L > 0, frozen before renting
interval test → observed CI intersects [0.8L, 1.2U] and its 95% half-width ≤ ½ minimum worthwhile gain ← policy (superinfer/docs/verification-protocol.md §2)
step link → critical-path saving, not summed kernel time
e2e link → improvement CI excludes 0 and its lower bound > minimum worthwhile gain
isolated sum → e2e carry: lean MoE + dense pins −165 µs/step of ~365 isolated (≈45%) ← MEASURED(run 57)
MODEL bandwidth price → e2e carry: fused all-reduce + mHC +2.6% ≈ 37% of MODEL ← MEASURED(run 12)
per-kernel in-chain carry ← MEASURED(run 57 traces) only; chain stand-ins failed calibration → harness-conditions

why a MODEL missed (six classes, with cases) → references/why-models-miss.md
a full chain that passed, link by link → references/next-n6-chain.md
