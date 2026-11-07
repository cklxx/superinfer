---
name: draft-overhead
description: "Use when cutting time outside the verify graph: drafter graph, Markov head, post-forward graph, decode prep, eager tail. Decides which draft-side levers are closed and which remain."
version: 1.0.0
---
# draft-overhead

outside-verify total → step-anatomy
drafter graph true idle → 55.1 µs/step: 36.4 at 5 cuBLAS stream-K memsets around Markov bias GEMMs, 8.3 first QNormRope boundary, 37.7 over ~90 non-PDL boundaries ← MEASURED(run 57)
draft heads → 96–99% of 4.04 TB/s; no gap ≥ bar → STOP except Markov loop ← MEASURED(run 24)
LM heads per decode step → 2 (verify, draft), ~85 µs each ← MEASURED(run 56)
draft-prep CUDA graph → +2.43% tok/s → default ← MEASURED(run 17)
TP-sharded Markov head → +98.6 µs/step net of 19.5 µs exchange, < bar → closed ← MEASURED(run 25); its two unpinned preconditions → references/markov-shard-preconditions.md
Markov table in E4M3 → gate on argmax rows kept and max relative error before any device time (superinfer/bench/drafter_replay/markov_fp8_gate.py); never run on a real table → no acceptance claim
Markov bias fused into sampling → +4.4 µs/step; 66 MB/position at 2.1–2.3 TB/s, no bandwidth left → closed ← MEASURED(1×H200 NVL, 11-06)
decode prep lite → −10.7 / −0.7 µs pairs on a Qwen3-0.6B proxy ← MEASURED(1×H200 NVL, 11-07); V4.1 −15..−20 µs/step ← MODEL → e2e pending
decode prep as a graph → +10 µs/step → parked ← MEASURED(1×H200 NVL, 11-07)
eager tail graphed → −30..−40 µs/step; graph24 + graph94 merge → −5..−15 ← MODEL (run 57 tracea) → building
memset-free split-vocab Markov bias GEMV → −25..−36 µs/step ← MODEL → open
whole step as one graph → sized (A outside-graph time: step-anatomy references/a-stack-step.md)
