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
3 interleaved repeats vs same-seed pairing → pairing resolves a smaller δ at equal node time; prefer it when the arms accept a fixed seed and prompt per request
three repeats per arm → smallest one-sided permutation p is 1/C(6,3) = 0.05, and only with fully disjoint ranges ← MODEL (docs/reports/accept-repeat-protocol.md §4)
verdict at n=3 → SURVIVES (disjoint, sign matches) / NOISE (overlapping ranges) / REVERSED / INCONCLUSIVE (< 2 repeats landed)
every verdict line → also states whether |diff| ≥ the bar: real and below the bar is a verdict, not a win
spread near the effect under test → raise the sample before concluding NOISE (8 sessions × seeds; 24 requests ≈ 6K drafts at the default)
acceptance repeats → hold prompt set, seeds, temperature, max tokens and k fixed; interleave ABABAB
node spread across runs → +6.0% on the same regime (453.7 vs 428.0) and +4.6% on the same tree and gate (595.8 → 623.1) → nothing under ~6% is a cross-node result ← MEASURED(runs 56/58, 51/52)
failed or incomplete runs → kept as failures
flat or under-powered → inconclusive; no metric switch, no dropped requests
accuracy before credit → gsm8k, long-context gate at operating length, logprob vs stock ← superinfer/docs/profiling-protocol.md §6
