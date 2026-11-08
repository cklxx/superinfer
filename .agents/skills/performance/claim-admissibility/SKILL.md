---
name: claim-admissibility
description: "Use when deciding whether a perf number may be quoted, credited to a lever, or used to flip a default. Decides its label and which admissibility check applies."
version: 1.0.0
---
# claim-admissibility

Read the chain-link label before the magnitude: only the e2e A/B link earns speed credit, so every earlier number — proxy, harness, step — is evidence for one link and never the credit ← superinfer/docs/verification-protocol.md
number without MEASURED(run) / MODEL(formula) / EXTERNAL(citation) → not quoted
missing link → unknown, not zero
prediction meets an H200 measurement → a row in superinfer/docs/model-vs-measured.md, held or missed, never deleted

a proxy accuracy margin looks close and does not carry: 4070 concat 1.38e-4 vs bound 6.92e-5 on the full H200 build ← MEASURED(run 37)

tolerance changed after seeing the result → new experiment, not a pass; a number without provenance or with an unrun link → not quoted ← superinfer/docs/verification-protocol.md §2

"isolated or harness gain: how far does it carry?" ? evidence-chain : next
"does this harness or proxy setup match serving?" ? harness-conditions : next
"number from nsys, ncu, stamps, counters or a parser" ? trace-validity : next
"synthetic gate, real load or real sampler?" ? load-choice : next
"pairing, repeats, power or verdict of an e2e A/B" ? ab-design : next
"bitwise, tolerance, mutant or eval gate" ? correctness-gate : next
"a headline number for a reader outside the lever log" ? scorecard : —

full protocol → superinfer/docs/verification-protocol.md
