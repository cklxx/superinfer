# Routed-expert kernel claim records (verification-protocol.md)

One record per lever. Each is frozen before its H200 run. A later change creates a new record and keeps the old one.

## 1. Early W2 start in the ring chain (`SI_MOE_EARLY_H`) — CLOSED, run 23

**Block** (optimization-rules.md §2): routed + shared MoE layers, verify forward, 36 rows : 21 distinct experts.

**Question.** Do W2 CTAs start earlier and save at least 4.2 µs/layer (2% of step) with the shared expert forked as in serving, if the act runs on at most one CTA per SM (mode 1) and W2 waits on per-expert ready counts instead of the act grid (mode 2)?

**Arms.** Pack `earlyh.tgz` (sha256 c8b88a01), branch `si-gemm/early-h` 6cf850d1e = main 6780c7a56 + the opt-in modes. Base mode 0 (today's chain); candidate mode 2; mode 1 is diagnostic. Every arm runs in one `graph_proxy.py --shared --modes 0,1,2 --blocks 10 --replays 20` process: 40 layers, full graph µs/layer, 1×H200, H200 knobs 8/7/2.

**Mechanism** (MEASURED, run 19 stamps, 36:21). W2 CTAs start 32.8–41.3 µs while W13 ends p50 28.1 / max 34.9. The 576 act CTAs (80 regs) queue for W13's slots, and PDL releases W2 only once every act CTA has started.

**MODEL `[L, U]`, frozen before run 23.**

- `--shared`: [0.3, 10.5] µs/layer (gated); standalone: [0.5, 10.5] (reported).
- U = late-start fix 3.7 (W2 stream start max − p50) + the act tail 6.83 (nsys).
- Mode 1 interval includes a loss: [0, 3.7] minus a second act round [0, 6.83].
- Gate, in both `--shared` processes: 95% half-width ≤ 2.1, mean > 0, CI meets [0.24, 12.6], mean ≥ 4.2; check, graph bitwise, mutant rejected.

**Principles** (§3), predicted vs measured.

| Principle | Prediction | MEASURED, run 23 |
| --- | --- | --- |
| 3.4 co-residency | one act CTA beside two W13 CTAs (2 × 22,528 + 20,480 = 65,536 regs), W2 beside the act | act CTAs start at 24.6–28.0 µs as W13 exits; W2 starts end as act CTAs exit (47.1 vs 46.9 mode 1, 53.4 vs 54.3 mode 2) |
| 3.5 issue | `w2_ring_ready` loop 292 vs 289 SASS instr per K group, 81 regs; untouched kernels' SASS identical | not separable from the residency loss |
| 3.6 serialization | per-item fence + atomic is small | mode 2 act end max 54.3 vs 46.9 (mode 1) |

**Result** (MEASURED, run 23, `/data/tmp/run23/pull/out/out/earlyh/`).

- Full graph µs/layer, routed only: 58.37 / 66.48 / 69.19 (modes 0 / 1 / 2), outputs bitwise equal.
- With the shared expert forked: 71.07 / 81.42 / 87.41. Mode 2 vs 0: −16.31 µs, CI [−16.43, −16.20], and −16.30 in the repeat. Outside `[L, U]`: **miss**.
- Act after its W13 wait: about 2.4 µs per item p50, about 5 µs in the tail. The fixed grid gives each warp 2 items, so it ends later than mode 0's act.
- The `NO_WAIT` mutant crashed (5 samples in 10 timing blocks) and proved nothing; fixed on the branch.

**Cause.** The co-residency the design needed did not happen, and the fixed grid doubled the act's latency chain. The likely limiter is the L1/shared carveout (act kernels 1.3 KB shared, no carveout hint; W13 and W2 about 105 KB per CTA); inferred from start/exit stamps, not tested.

**Closed.** A matched carveout is worth at most 3.6 µs/layer in mode 0 (MODEL: W2 stream start max − p50). With all experts ready at the same time, per-expert counts add at most about 1.7. Both are under 4.2.
