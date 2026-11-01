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

## 2. w13_ring fixed cost: shared-W13 residency stall — OPEN, frozen 2026-11-02 before the r29f stamps

**Block** (optimization-rules.md §2): routed + shared MoE layers, verify forward. MEASURED run 29a recorded-route fit: w13_ring segment (routes ready → w13_ring end) 21.53 + 0.943·D µs, kernel duration 19.27 + 0.941·D. MODEL bar: 4.4 µs/layer (170 µs/step, DAG replay, amd #35). Run 29a's full-graph control failed (MEASURED synthetic D22: 78.357 µs/layer, outside the frozen 72.6 ± 2.5 control); these retained fits are diagnostic, not a passed experiment.

**Sources.** `/data/tmp/run29a/pull/out/out/slice-moe-ring/result.json`; `/data/tmp/si-moe-w13-fixed/{NOTE.md,CLAIMS.md,shared_wait.py,shared_wait.json}`. The external frozen CLAIMS SHA256 is `1a70079f6d76356b3f9943bc9890493abeac58c89bd232b176a13a155699d442`. This record preserves its N1–N6 bounds and S1–S6 predictions; the gate below is stated separately.

**Question.** What is the D-independent 21.53 µs made of, and does a named change reach 4.4 µs/layer?

**Mechanism** (MEASURED, nsys node traces: harness run 18 `gates/n1b`, run 23 `earlyh/n0`; serving run 24, run 27, 4 ranks each).

- Routes ready → shared W13 Humming end: 11.04 / 11.17 in the harness, 11.87–12.29 in serving.
    - In serving, Humming starts 7.7 µs before the routes are ready, then runs 19.6–19.9 µs beside the router (11.0 in the harness).
- Humming end → w13_ring end is 28.6–29.5 in all four traces. This holds even though Humming's own duration and start offset differ by 9 µs.
- w13_act starts 0.29–1.34 µs after Humming ends. w13_act needs every ring CTA to have run `launch_dependents` (stream.cu, the first instruction).
- Residency, MODEL from CUPTI launch attributes (H200 per SM: 65,536 regs, 233,472 B smem, 1 KB per CTA):
    - Humming W13 CTA: 640 × 96 = 61,440 regs and 152,576 B, grid 132.
    - Ring CTA: 22,528 regs and 102,960 B.
    - Neither fits beside the other, so no ring CTA is resident while its SM holds a Humming CTA. Grid size alone does not prove that Humming occupies every SM simultaneously. A delayed first start versus staggered ring starts remains a hypothesis for the stamps, not a measured global launch barrier.

**Decomposition** (µs/layer).

| ID | Part | Value | Label |
| --- | --- | --- | --- |
| A1 | routes ready → Humming end | harness 11.0–11.2, serving 11.9–12.3 | MEASURED |
| A2 | removable part of A1: (A1 + 29.4) − (launch gap + G1 alone 30.34) | harness 8.2 (agrees with MEASURED G1 8.25); serving 10.6 | MODEL from trace pieces |
| A3 | running fixed: Humming end → end, minus 0.943·D | harness 9.7 (D = 21); serving 7.4–8.2 (D̄ 22.48 assumed) | MODEL from measured spans and fitted slope |
| A4 | A3 by phase: dispatch ≤ 0.4, union 1.0–1.5, x staging 1.5–3.0, first refill 0.8–1.2, drain 0.5–1.0 | 3.8–7.1 | MODEL |
| A5 | remainder A3 − A4: the fixed share of the tail and/or x staging | 2.6–5.9 | unexplained |

**MODEL `[L, U]`, µs/layer saved in serving.** N1–N3 are alternatives for removing the same A2, so their bounds do not add.

| ID | Change | L | U | Verdict |
| --- | --- | --- | --- | --- |
| N1 | Shared W13 finishes inside the pre-routes window (7.7 µs today) | 0 | 10.6 | PROTOTYPE-ONLY |
| N2 | Shared W13 kernel co-resident with two ring CTAs (≤ 20,480 regs, ≤ 25,504 B per SM) | 0 | 8.6 | PROTOTYPE-ONLY |
| N3 | Shared expert folded into the ring, v2: templated so routed-only SASS is unchanged; both act halves issued together | 0 | 8.6 | PROTOTYPE-ONLY |
| N4 | Router writes the expert list; no in-kernel union | 0.3 | 1.0 | STOP |
| N5 | Single-pass x staging in registers | 0.3 | 1.5 | STOP |
| N6 | After N1–N3 only: PDL-early ring, x staged before `griddepcontrol.wait` | 0 | 1.6 | STOP |

- U for N1 = serving 0.61 + 40.6–40.9 today vs 0.61 + 30.34 alone.
- N2/N3 = N1 − 2.0. That 2.0 is the 6.76 MB of shared W13 bytes at 3.32 TB/s inside the W13 window.
- N4 + N5 + N6 combined: [0.6, 4.1], under the bar.

**Predicted readings for the r29f stamps** (`w13_stamps.py`; cold read flush, single call, top_k = D at D = 1/2/4).

| ID | Reading | Prediction |
| --- | --- | --- |
| S1 | duration intercept over D = 1/2/4, no shared expert | 9.7–14 (no A1 term; cold x/ids) |
| S2 | wave, no shared expert | ≤ 0.3 |
| S3 | prologue intercept / slope over D = 1/2/4 | 3.0–6.5 / 0.6–1.2 (min(7, 1.364·D) prefetch groups) |
| S4 | tail intercept | ≤ 1.0 if the tail scales with D, ≥ 2.5 if fixed (then A5 is mostly tail) |
| S5 | edge (CUPTI duration − stamp span), no shared expert | 0.5–2.0 |
| S6 | span at D = 22, top-6, no shared expert | 30–37 |
| S7 | Shared arm minus no-shared at the same D: change in **edge + wave** | MODEL prediction 7–11; gate below |

- **Gate to reopen the shared-W13 family (2026-11-02 amendment before H200 data):** edge + wave grows ≥ 7 µs vs the no-shared arm at the same D (D = 22, and D = 1 reported). Report edge and wave separately. This supersedes the earlier edge-only admission criterion; S1–S6 remain unchanged.
- Wave is start max − start min; edge is CUPTI duration − stamp span, from separate trials. Their sum is a diagnostic, not an additive partition with prologue/streaming/tail and not automatically removable time. The amendment accounts for ring CTAs starting early on SMs not yet occupied by Humming. The 4070 plumbing observation motivated this distinction; it is not H200 evidence.
- S1–S6 are MODEL predictions extrapolated from a different D range; top_k also changes at small D. If S1 exceeds 14, A3/A4 miss by that excess. If S4's ≤ 1.0 branch holds and S5 ≤ 2, inspect union/x staging with extra marks rather than attributing the remainder to tail.

**Not claimed.** Serving A2 has not been measured as a with/without pair. Runs 24/27 never measured their own D. Nothing has been built or measured for any N. No e2e claim.

## 3. Run 30 grading of record 2 — shared-W13 family NOT REOPENED

**Sources.** MEASURED H200 results: [original output JSON](../../reports/data/r29f-run30-2026-11-02/run30/w13_stamps.json), [original output log](../../reports/data/r29f-run30-2026-11-02/run30/w13_stamps.log), and [executed v3 source](../../reports/data/r29f-run30-2026-11-02/harness/w13_stamps.py). See the [companion analysis](../../reports/r29f-run30-2026-11-02.md) for flush/control grading. Local pull: `/data/tmp/run30/pull/out/out/r29f/`, verified against `PULL_SHA256SUMS`. The executed source matches `/data/tmp/run30/packs/1-r29f.tgz`, SHA256 `03986c88821c53831745b177aa674cf0785999a0e2181386bd6b71b58c4b7042`. These are original output logs, **not retained raw timelines**.

Record 2 remains frozen above. All timings below are µs; measured fits describe the sampled regime, not a measured kernel at D = 0. The output retains medians of 20 stamped and 5 separately profiled trials per case, not their distributions or confidence intervals.

| Claim | Frozen prediction | MEASURED run 30 | Grade |
| --- | --- | --- | --- |
| S1 | cold D1/2/4 duration intercept 9.7–14 | 6.047; warm-input intercept 6.048 | **MISS**, below the lower bound; no cold-input increase in the fitted duration intercept |
| S2 | no-shared wave ≤ 0.3 | cold cases 0.160–0.192; D1/2/4 intercept 0.200 | HIT |
| S3 | prologue intercept 3.0–6.5, slope 0.6–1.2 | 4.256 + 0.717714·D; prologue 8.384 at D6 and 8.576 at D22 | HIT for the small-D fit; larger-D samples support saturation, not exact constancy |
| S4 | tail intercept ≤ 1.0 if D-scaled; ≥ 2.5 if fixed | 0.376 + 0.273143·D over D1/2/4 | Small-tail-intercept branch HIT; large fixed-tail branch rejected in this regime, not proof of proportionality at all D |
| S5 | no-shared edge 0.5–2.0 | cold D1/2/4: 0.847/0.704/1.024; D22: 0.592; D6: −0.001 | HIT at D1/2/4 and D22; **MISS at D6** if read across all cold cases. Separate-pass subtraction is not a physical negative launch latency |
| S6 | cold no-shared D22 span 30–37 | 30.352 | HIT |
| S7 | shared-minus-cold edge + wave grows ≥ 7 at D22; report D1 too | D22: −0.273 + 0.000; D1: −0.127 + 0.000 | **Numerical MISS; co-running premise UNVERIFIED**, so not a serving-mechanism falsification |

### Shared-arm overlap cannot be reconstructed per trial

| Case | Retained shared-minus-cold duration / span / edge / wave (MEASURED) | Per-trial Humming start/end vs ring start |
| --- | --- | --- |
| D1 | −0.735 / −0.608 / −0.127 / 0.000 | unavailable for all stamped/profiled trials |
| D22 | −1.217 / −0.944 / −0.273 / 0.000 | unavailable for all stamped/profiled trials |

The executed `w13_stamps.py:180–194` enqueues a read flush on the main stream, makes the side stream wait for it, calls shared Humming on the side stream, calls the routed chain on main, and joins side afterward. It **allows** overlap; it does not establish it. These are eager Python calls, not the graph-replayed routes-ready ordering in serving. A host enqueue gap could let Humming finish before the ring is submitted; that is a hypothesis, not a measured explanation for the negative deltas. The shared call also consumes x, so identical input-cache state cannot be assumed. D22 routing uses the same deterministic seed; D1 consumes successive random expert selections across modes.

The source discards the needed evidence: lines 210–214 reduce absolute warp stamps to timing parts; lines 219–220 retain only ring durations from CUPTI, dropping Humming and all absolute event times; lines 223–233 serialize medians. Neither JSON nor log nor the final pull archive contains per-trial Humming timing, absolute ring timing, or Humming launch attributes. Missing overlap evidence is **not zero overlap**. The arm is unvalidated for a serving co-run falsification; it is not proven INVALID by an observed lack of overlap. No gate was met, no N1–N3 lower bound becomes positive, and the family stays closed.

**Required pack repair before another interpretation (design only, not run):**

- Warm all shared/routed paths, then capture a graph with a shared-stream fork **before** the main-stream router/routes producer; ring depends on routes-ready, not shared completion; join shared only after routed work. Use the serving router/top-k work for a serving claim, or explicitly label a route-write-only graph as a harness. Graph capture removes the host enqueue gap but does not itself prove matching concurrency.
- Retain every profiled kernel's name, device/stream, absolute start/end, graph/replay identity and launch attributes; retain every stamped trial's raw warp rows. Keep stamp and CUPTI trial identities separate rather than pretending separate-pass medians are paired.
- Validate the concurrency opportunity: shared W13 is already running and remains unfinished at routes-ready, with the intended launch shape/resources. Report each replay's Humming start/end relative to routes-ready and ring CUPTI start, plus actual interval overlap. Ring warp starts delayed until Humming retires can itself be the stall; do not require resident execution overlap on the same SM. If shared has finished **before routes-ready/ring eligibility**, classify that arm INVALID for this hypothesis, not a falsification. Do not add synthetic resident spinners and call their interference serving evidence.

### Intrinsic estimate: withdraw the small-D extrapolation, not invent a new wait

S1 genuinely missed. MODEL lower-bound error = 9.7 − 6.047 = **3.653**. The earlier 9.7 was MODEL `29.50 − 0.943 × 21 = 9.697`: a high-D post-Humming residual assembled from a different trace and fitted slope, not a direct intrinsic-duration measurement. Calling it the D1/2/4 intercept was unjustified. The new high-D diagnostic residual is MODEL `30.944 − 0.943 × 22 = 10.198`; this can coexist with the small-D intercept because the fitted regimes differ. It does not prove either is transferable to serving.

MEASURED cold duration slope over D1/2/4 is 1.787714, versus the old roughly 0.94 high-D slope. Top-k changes with D in the small cases, and the initial prefetch is not yet saturated. MEASURED prologue fit is `4.256 + 0.717714·D` at small D, but reaches 8.576 at D22; MODEL difference from its small-D intercept is 4.320. That regime change is large enough to make an unchanged-intercept extrapolation unsafe; it is not an additive causal attribution of the entire duration discrepancy. Warm-input prologue intercept is 3.952, while the duration intercept remains 6.048, so the predicted large cold-input shift is unsupported by these fits.

**Provenance correction to record 2:** the [run29a result](../../reports/data/r29f-run30-2026-11-02/run29a/result.json) gives recorded-route kernel intercept **19.258** (slope 0.941221), not 19.27; **19.270** is synthetic. Recorded segment intercept **21.530** is correct. Subtracting 6.047 from either old intercept does not measure shared wait: route/top-k regime, graph versus eager context, input state, and timing boundary differ. The old full-graph control failure is not retroactively repaired by this grading. A4's phase budgets and A5's unexplained remainder remain hypotheses, not separately measured costs or available speedup. The small tail intercept does not identify union versus x staging without extra marks.

**Outcome:** no kernel change, no H200 rerun by this review, no e2e result. N1–N6 bounds above remain historical frozen predictions, not newly validated savings. The optimization log is updated by the companion run30 report; tok/s remains `not run e2e; defaults 431.6 (run 28)`.
