---
name: moe-cost
description: "Use when pricing the MoE layer per verify step: distinct experts, bytes, latency terms, serving-vs-harness gaps. Decides what sets MoE µs per layer and what a change can move."
version: 1.0.0
---
# moe-cost

D per layer → mean 22.48 (p10/p50/p90 17/22/28), ΣD over 40 layers 899 ← MEASURED(run 26)
padding experts at batch 1 → none (FULL graphs at multiples of 6) ← MEASURED(run 26)
D −1 per layer → −64 µs/step; set by routing, not a kernel ← MODEL (DAG on run 27)
LowBatchMoE, 6 rows → 49.4 µs/call, 90.5 MB at 36–40% of DRAM peak → latency-bound ← MEASURED(dn1, 1×H200 NVL)
LowBatchMoE warp time → start/exit barriers 14.7%, dequant 17.2%, data waits 15.2%, front wait 10.8%, serialized wgmma + issue 8.3%, tile-boundary wait 0.4% ← MEASURED(dn1, 1×H200 NVL)
LowBatchMoE call, lean + barriers → 42.03 µs; + GEMM1 descriptor hoist 39.87 ← MEASURED(1×H200 NVL, 11-06 / 11-07)
lean + barriers in serving → LowBatchMoE −112 µs/step on the verify chain ← MEASURED(run 57)
12 / 18 rows (batch 2/3) → A and B MoE identical, Δ 0.00 µs ← MEASURED(1×H200 NVL, 11-07)
A w13_ring → 21.53 + 0.943 µs per expert (3.32 TB/s marginal) ← MEASURED(run 29a fit)
A pipelined-kernel consumers → ≈ 1.05 µs per claim + 0.83 µs per K group per warp, data already in smem ← MEASURED(run 37)
serving vs harness MoE gap (A) → accounting: 7.8 µs/layer pre-route shared-expert time counted as MoE ← MEASURED(runs 23/24/27)
