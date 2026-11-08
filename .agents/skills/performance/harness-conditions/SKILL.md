---
name: harness-conditions
description: "Use when a harness, single-GPU slice or proxy-GPU number is about to stand in for serving. Decides whether its conditions match serving closely enough to transfer."
version: 1.0.0
---
# harness-conditions

A harness number transfers only in the context it reproduces; check the co-running work first, because isolated ncu at locked clocks gave IdxSelect2 266 → 51 µs and the missing remainder is absent from the serving chunk gap ← MEASURED(runs 51/52)
weights read once per step → time with cold L2 (evict > L2 before each launch)
co-residency → proven by per-CTA start/end stamps, never by register/smem arithmetic (two misses) → moe-co-residency
co-running work (shared expert, mHC side pair, collectives, PDL edges) → present in the harness, else the number is isolated-only
same work across harness vs serving → match routes, shapes, context, carveout, graph capture
ncu at serving shapes → `--clock-control none`, real routes ← superinfer/docs/profiling-protocol.md §5
1×H200 NVL slice vs 4×H200 SXM serving → record the SKU; NVL nodes ran without the fused mHC all-reduce ← MEASURED(run 40)
dev GPU timings → never reported as deployment-GPU measurements

warm L2 hides the cost: MoE combine 81K vs 125K cycles, and a chain-context stand-in got in-chain carry wrong at wo_b 30–40% vs truth 85–94% ← MEASURED(superinfer/docs/optimization-rules.md §3.2, dt4r2, 1×H200 NVL)
4070 proxy → plumbing only; ratios reproduce, rankings invert (cases → evidence-chain references/why-models-miss.md)

co-running work absent from the harness → the number is isolated-only: direction, never a benefit; a 1×H200 NVL number does not become a 4×SXM result without a re-measure
