---
name: ab-design
description: "Use when planning, running or grading an end-to-end A/B on a rented node. Decides pairing, repeat count and whether the result is a pass, a loss or inconclusive."
version: 1.0.0
---
# ab-design

arms → same node, unprofiled, interleaved (ABBA or A/B/A), clocks/power/throttle logged at 1 Hz
pilot → ≥ 3 paired run blocks; variance from run blocks, never from requests ← policy (superinfer/docs/verification-protocol.md §7)
blocks needed → n ≈ ((1.96 + 0.84) · s / δ)², s = pilot run-block SD of log ratio, δ = minimum log gain ← MODEL
requests → paired by start-order position with identity checked; keys repeat
same-node A/A drift → 26 µs/step chunk gap, per-request a2/a1 0.9983 ← MEASURED(run 57)
effect < A/A drift → unresolved with one A/A pair (dense pins v3 MODEL −13 µs/step) ← MEASURED(run 58)
failed or incomplete runs → kept as failures
flat or under-powered → inconclusive; no metric switch, no dropped requests
accuracy before credit → gsm8k, long-context gate at operating length, logprob vs stock ← superinfer/docs/profiling-protocol.md §6
