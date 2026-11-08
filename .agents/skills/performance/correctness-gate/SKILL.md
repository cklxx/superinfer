---
name: correctness-gate
description: "Use when a change claims bitwise equality, an accuracy tolerance, or a passing eval gate. Decides whether that correctness result is admissible and still valid."
version: 1.0.0
---
# correctness-gate

A gate is only a gate if a mutant fails it: tie flip, local noise keys and raw seed all went red at loop 13–21, so read the mutant result before the PASS ← MEASURED(markov-device-2026-11-07)
reference → stock vLLM on the same inputs and real checkpoint weights, never a stand-in's behaviour
bitwise or a tolerance ? bitwise where the math is reorderable : tolerance with a measured repeated-reference noise floor
tie rules are part of the contract → a tie mutant fails on natural bf16 ties before any forced case is reached ← MEASURED(markov-device-2026-11-07); one kernel's actual rule → draft-overhead references/markov-shard-preconditions.md
non-bitwise variant (fp32 summation order, cuBLAS heuristic at tp 3 / tp 8) → needs its own accuracy gate, reported as info ← MEASURED(markov-device-2026-11-07, run 25)
gate must exercise the new decision → candidate count > selected count, ties, operating context length; short-context gsm8k cannot validate a long-context indexer
CPU or desktop gate (E4M3 round-trip, shard equivalence, trajectory replay) → a filter before renting, never a result
proxy accuracy margin → is not a deployment margin → claim-admissibility

a PASS is tied to its base commit, not to the kernel: run 25's 11-01 bitwise PASS went stale when the 11-03 import made stock seed per cache column and the kernel kept the raw seed ← MEASURED(markov-device-2026-11-07)
base switch or import ? re-run the bitwise check before quoting the old PASS : —

any correctness failure → stops speed credit; a CPU or desktop PASS is a filter before renting, never a result ← superinfer/docs/verification-protocol.md §6
accuracy arms run before credit → ab-design
