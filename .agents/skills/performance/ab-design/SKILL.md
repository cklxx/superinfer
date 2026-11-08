---
name: ab-design
description: "Use when planning, running or grading an end-to-end A/B on a rented node. Decides pairing, repeat count and whether the result is a pass, a loss or inconclusive."
version: 1.0.0
---
# ab-design

Read the A/A drift and node spread against the effect before the effect: 26 µs/step same-node and +4.6–6.0% across runs means a difference below the drift is unresolved however clean the run looks ← MEASURED(runs 57/58, 51/52)
arms → same node, unprofiled, interleaved (ABBA or A/B/A), clocks/power/throttle logged at 1 Hz
pilot → ≥ 3 paired run blocks; variance from run blocks, never from requests ← policy (superinfer/docs/verification-protocol.md §7)
blocks needed → n ≈ ((1.96 + 0.84) · s / δ)², s = pilot run-block SD of log ratio, δ = minimum log gain ← MODEL
requests → paired by start-order position with identity checked; keys repeat
3 interleaved repeats vs same-seed pairing → pairing resolves a smaller δ at equal node time; prefer it when the arms accept a fixed seed and prompt per request
three repeats per arm → smallest one-sided permutation p is 1/C(6,3) = 0.05, and only with fully disjoint ranges ← MODEL (docs/reports/accept-repeat-protocol.md §4)
acceptance repeats → hold prompt set, seeds, temperature, max tokens and k fixed; interleave ABABAB
failed or incomplete runs → kept as failures
spread near the effect under test → raise the sample before concluding NOISE (8 sessions × seeds; 24 requests ≈ 6K drafts at the default)

an effect below the A/A drift is unresolved, not a win: dense pins v3 at MODEL −13 µs/step cannot be read from one A/A pair at 26 µs/step ← MEASURED(runs 57/58)
verdict at n=3 → SURVIVES (disjoint, sign matches) / NOISE (overlapping ranges) / REVERSED / INCONCLUSIVE (< 2 repeats landed)
every verdict line → also states whether |diff| ≥ the bar: real and below the bar is a verdict, not a win

flat or under-powered → inconclusive; no metric switch, no dropped requests
accuracy before credit → gsm8k, long-context gate at operating length, logprob vs stock ← superinfer/docs/profiling-protocol.md §6
