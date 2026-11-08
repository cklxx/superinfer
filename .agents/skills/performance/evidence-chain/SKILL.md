---
name: evidence-chain
description: "Use when an isolated, harness or step-level gain is offered as a serving gain. Decides which chain link the evidence covers and whether that link passes."
version: 1.0.0
---
# evidence-chain

Read the carry ratio before the gain: lean MoE + dense pins carried −165 of ~365 µs/step isolated into e2e (≈45%), so halve any isolated number before it enters a plan ← MEASURED(run 57)
chain → MODEL → harness → serving stamps → matched step delta → e2e A/B; stop at the first failed link — the unrun link is where the credit dies
each link → predeclared interval [L, U], L > 0, frozen before renting
interval test → observed CI intersects [0.8L, 1.2U] with 95% half-width ≤ ½ minimum worthwhile gain ← policy (superinfer/docs/verification-protocol.md §2)
step link → critical-path saving, not summed kernel time
e2e link → improvement CI excludes 0 and its lower bound > minimum worthwhile gain
per-kernel in-chain carry ← MEASURED(run 57 traces) only; chain stand-ins failed calibration → harness-conditions

a MODEL price is not immune: fused all-reduce + mHC carried ≈37% of MODEL, so over half is lost in the same chain ← MEASURED(run 12)

stop at the first failed link: an unrun link is unknown, not zero, and a chain stand-in cannot fill it → harness-conditions

why a MODEL missed (six classes, with cases) → references/why-models-miss.md
a full chain that passed, link by link → references/next-n6-chain.md
