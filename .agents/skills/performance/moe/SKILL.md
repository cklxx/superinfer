---
name: moe
description: "Use when a question touches the MoE layer of the verify forward: routed experts, shared expert, LowBatchMoE, ring kernels. Routes to cost, co-residency or lever status."
version: 1.0.0
---
# moe

MoE is the largest verify row (1525 µs, 34.8% of the critical path) but it is latency-bound at 36–40% of DRAM peak, so read D and residency before a kernel idea; a bandwidth-style fix does not apply ← MEASURED(run 56; dn1, 1×H200 NVL)
LowBatchMoE → B's MoE: routed + shared expert in one launch (residency → moe-co-residency)
ring kernels → A's MoE: w13_ring / w2_ring + Humming shared expert as separate kernels

the largest row looks like the bandwidth lever; 49.4 µs/call at 36–40% of DRAM peak is latency-bound (barriers 14.7%, dequant 17.2%), so a bandwidth fix leaves it ← MEASURED(dn1, 1×H200 NVL) → moe-cost

a kernel-only idea against the largest row → stop and check D and residency first → moe-cost, moe-co-residency

"what sets µs per layer?" ? moe-cost : next
"can kernel X run beside the MoE on the same SMs?" ? moe-co-residency : next
"has lever X been tried, and why did it close?" ? moe-levers : —
