---
name: moe-co-residency
description: "Use when a change overlaps other work with the MoE kernels or puts a spinning/collective kernel near them. Decides from measured residency whether they can share SMs."
version: 1.0.0
---
# moe-co-residency

Count resident CTAs against the SMs before proposing overlap: LowBatchMoE needs all 264 CTAs resident, so any spinning co-runner stalls it ← MEASURED(run 57)
Engram in-graph NCCL all-gather (13 SMs, spinning) late on one rank → 0.1–2 ms stall in 129/299 verify replays under nsys ← MEASURED(run 57)
same stall in serving → 0.2% of alone chunks, +1.0–2.5 ms in both arms; join fix +0.62% p50, per request 1.0002 → parked ← MEASURED(run 58)
AR early release → hangs every arm; parked-PDL residency deadlock is the unproven model ← MEASURED(run 54)
A early W2 start → act CTAs (576 × 80 regs) block W2 under PDL: −16.3 µs/layer ← MEASURED(run 23)
A resident expert ring → holds SMs other phases need: +23.6 µs/layer ← MEASURED(run 19)
A shared expert after W13 → w2_ring holds the SMs: 75.0 vs 70.8 µs/layer ← MEASURED(run 20)
A shared expert on its own SMs → 70.7–72.8 µs/layer, no gain ← MEASURED(run 19)
co-running shared W13 cost → serving ≤ 3.6 µs/layer vs harness 9.54 → harness attribution does not transfer ← MEASURED(runs 24/27 vs run 31)

register/smem arithmetic predicted co-residency twice and was wrong: Humming W13 61,440 regs vs DeepGEMM prenorm 65,280 each fill the file, and a pipelined kernel vs big_fuse was co-resident 0/800 layers — stamps are the only proof ← MODEL, MEASURED(run 37)

shared-W13 family reopens ? serving act/W2 co-run ≥ 3.6 µs/layer measured : closed; AR early release hangs every arm → do not restart it
