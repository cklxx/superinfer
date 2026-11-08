---
name: harness-conditions
description: "Use when a harness, single-GPU slice or proxy-GPU number is about to stand in for serving. Decides whether its conditions match serving closely enough to transfer."
version: 1.0.0
---
# harness-conditions

a harness number transfers only in the context it reproduces; check the co-running work first, because isolated ncu at locked clocks gave IdxSelect2 266 → 51 µs and the remainder is absent from the chunk gap ← MEASURED(runs 51/52)
weights read once per step → time with cold L2 (evict > L2 before each launch); warm L2 hid MoE combine 81K vs 125K cycles ← MEASURED(superinfer/docs/optimization-rules.md §3.2)
co-residency → proven by per-CTA start/end stamps, never by register/smem arithmetic (two misses) → moe-co-residency
co-running work (shared expert, mHC side pair, collectives, PDL edges) → present in the harness, else the number is isolated-only
same work across harness vs serving → match routes, shapes, context, carveout, graph capture
4070 proxy → plumbing only; ratios reproduce, rankings invert (cases → evidence-chain references/why-models-miss.md)
ncu at serving shapes → `--clock-control none`, real routes ← superinfer/docs/profiling-protocol.md §5
chain-context stand-in (96-layer graphs, side kernel) → in-chain carry wrong: wo_b 30–40% vs truth 85–94% ← MEASURED(dt4r2, 1×H200 NVL) → in-chain carry from e2e traces only
1×H200 NVL slice vs 4×H200 SXM serving → record the SKU; NVL nodes ran without the fused mHC all-reduce ← MEASURED(run 40)
dev GPU timings → never reported as deployment-GPU measurements
