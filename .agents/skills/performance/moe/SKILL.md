---
name: moe
description: "Use when a question touches the MoE layer of the verify forward: routed experts, shared expert, LowBatchMoE, ring kernels. Routes to cost, co-residency or lever status."
version: 1.0.0
---
# moe

MoE → the largest verify-chain row on B: 1525 µs, 34.8% of the verify critical path; read its share first, because it decides whether the question is cost, residency or a closed lever ← MEASURED(run 56) → step-anatomy
LowBatchMoE → B's MoE: routed + shared expert in one launch (residency → moe-co-residency)
ring kernels → A's MoE: w13_ring / w2_ring + Humming shared expert as separate kernels
MoE's 49.4 µs/call at 36–40% of DRAM peak is latency-bound — a bandwidth-style fix does not apply even to the largest row ← MEASURED(dn1, 1×H200 NVL) → moe-cost

"what sets µs per layer?" ? moe-cost : next
"can kernel X run beside the MoE on the same SMs?" ? moe-co-residency : next
"has lever X been tried, and why did it close?" ? moe-levers : —
