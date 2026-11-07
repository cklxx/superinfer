# A chain that passed: index logits next_n = 6

Source: superinfer/docs/optimization-log.md rows 11-02/11-03; superinfer/kernels/index_logits/CLAIMS.md §1.

MODEL step saving at run 26 lengths → [+117, +154] µs/step ← MODEL
harness → +114.8 µs/step, bitwise equal at 16 points; band missed low (DRAM 2.94 TB/s vs assumed [3.0, 4.04]) ← MEASURED(run 38)
real-trace harness saving → +30.0 µs/step, inside [+20, +35] ← MEASURED(run 38)
e2e → paired per request 1.0053, CI95 [1.0035, 1.0075], 111 pairs; ISL ≥ 100K 1.0073; < 100K 1.0006 ← MEASURED(run 40, 4×H200 NVL)
accuracy → gsm8k 248/250, long context 383/384, 0 flips ← MEASURED(run 40)
harness band missed low → still passed the predeclared harness test X3 ≥ 60 µs/step ← superinfer/kernels/index_logits/CLAIMS.md
