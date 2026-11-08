---
name: moe-levers
description: "Use before proposing an MoE kernel or scheduling change. Decides whether the lever is already default, open, parked or closed, and on what evidence."
version: 1.0.0
---
# moe-levers

Compare a new MoE lever to the one that cleared the bar: the lean consumer + barrier fix is −112 µs/step in serving and now default (amd #82), so anything smaller is not a lever ← MEASURED(run 57) → moe-cost
GEMM1 descriptor hoist (B) → −70..−100 µs/step ← MODEL → e2e pending
descriptor hoist in every loop (B) → −0.13 µs/call beyond GEMM1 → parked ← MEASURED(1×H200 NVL, 11-07)
hoisted wgmma descriptor → must mask the address (& 0x3FFF); bits leak into LBO, swizzled layouts hide it ← MEASURED(dh2, 1×H200 NVL)
MoE dock: expert GEMM reads Humming layout in place (A) → 365.4 → 391.3 tok/s → default ← MEASURED(run 11)
early down-proj / deeper ring (B) → +2.9% / +1.6% per call, 0/5 faster → closed ← MEASURED(1×H200 NVL, 11-06)
LowBatchMoE without clusters (B) → 60.6 vs 49.3 µs, spills → closed ← MEASURED(ncu 1×H200 NVL, 11-04)
early route in every CTA (B) → +2.24%, 5/5 slower → closed ← MEASURED(1×H200 NVL, 11-05)
N2 small-tile shared W13 (A) → Stream-K tiles fail accuracy; DP form −13.32 µs/layer → stopped ← MEASURED(run 34)
shared-expert L2 prefetch from attention (A) → layer −1.965 µs → stopped; cause in evidence-chain references/why-models-miss.md ← MEASURED(run 39)
cooperative router (A) → 11.5 vs 9.85 µs → closed ← MEASURED(run 18)
router weight prefetch during attention (A) → router weights cold 4.31 vs warm 3.69 µs, prefetch cost more → closed ← MEASURED(run 11)

a per-call percentage is not a step gain: router GEMM retune −5.3% = 8.7 µs/step, below the ~99 µs B bar ← MEASURED(1×H200 NVL, 11-06)
pipelined whole-layer kernel (A) → 139.0 µs/layer vs band [41.0, 51.4] and a failed correctness gate → killed; speed does not outrank accuracy ← MEASURED(run 37)

closed or parked → do not reopen without a new measured number; residency-caused closures → moe-co-residency
