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

## 4. Shared-W13 sizing after run 31 — SIZING ONLY, frozen 2026-11-02

**Scope.** Verification, routed + shared MoE, six tokens/top-6/D22. No implementation, GPU run, or deployment is authorized by this record. Drafting and acceptance are unchanged by design; that is not a model-evaluation result. Records 1–3 remain frozen. The coordinator reopened sizing on run31 Part B evidence, **not a retrospective S7 pass**: Part A was skipped, D1 was not supplied by Part B, and its graph/input boundary differs from S7.

**MEASURED evidence.** `/data/tmp/run31/pull/out/out/r31/context/result.json` (SHA256 `e712af52ba4c6bab075ee16b28b7ed3d406c944aa253beb6a5e166187e4a7d63`): predecessor context +1.7765 µs, co-running shared context +9.5355 µs, total +11.5205 µs; co-running edge + wave +9.151 µs, prologue +3.072 µs; shared live at routes-ready 20/20 planned triplets. These are medians of paired differences, not additive median phases. The result is `valid: true` but retains `UNEXPLAINED: last-layer graph-tail/input-clamp caveat`; total misses its frozen [7,11] interval. Independent raw verification by si-gemm found **89 registers/thread on node versus 92 in the frozen CPU build** (trace events and `build-evidence/cuobjdump.txt` agree). Both round to 96, but the exact-resource contract misses: Part B did not call Part A's resource check, so `valid: true` is not resource-compatible acceptance. The probe is layer 39, input clamped, no next-layer work, synthetic normalized weights with recorded IDs relabelled E64. The shared effect is controlled-arm attribution, not 9.5355 µs of demonstrated removable time. No new e2e result.

### Ranked mechanisms and net predictions

Positive means the **complete layer finishes earlier**, including shared activation/down and join. These MODEL intervals predict signed net savings, not the stall removed, not confidence intervals, and not guaranteed bounds. A measured regression is a lower-bound MISS, never clipped to zero. Every L remains zero because no candidate has demonstrated a gain. N1–N3 are alternatives; do not sum them.

| Rank / ID | Named mechanism and decisive uncertainty | Frozen MODEL net [L,U], µs/layer | MODEL step saving at endpoints, µs |
| --- | --- | --- | --- |
| 1 / N2 | Retile **only dense shared W13** to non-warp-specialized, low-stage MMA; retain BF16 activations, MXFP8 weight interpretation, shared act/down and the routed binary. Fit a shared CTA beside two production ring CTAs. Smaller tiles may lose memory-level parallelism or move the shared join onto the critical path. | [0,8.6] | [0,314.068] |
| 2 / N1 | Accelerate shared W13 itself using dense-only tile/Stream-K tuning, enough to complete within the existing pre-routes window; no earlier launch before input readiness and no extra router delay. Historical 19.6–19.9 to 7.7 µs requires MODEL 2.55–2.58× speedup, not yet demonstrated. | [0,10.6] | [0,376.603] |
| 3 / N3 | Fold-v2: separately templated shared MXFP8 work, unchanged routed hot-loop SASS, both shared activation halves issued together. Avoid v1's per-item kind/pointer branches and serialized halves; extra weight traffic and down-path tail remain. | [0,8.6] | [0,314.068] |

**How the intervals are sized.** Retain the earlier serving opportunity hypothesis 10.6 (record 2 A2), now supported qualitatively, not numerically validated, by run31's 9.5355 context delta. N2/N3 reserve 2.0 µs of that opportunity for overlap/critical-tail cost: MODEL `10.6 − 2.0 = 8.6`. The earlier bytes/rate calculation is **not** evidence that the cost will be 2.0, nor an achievable-bandwidth target. This is an explicit scenario budget: larger lost parallelism, router interference, or shared delay can defeat the prediction. At the 8.6 endpoint, gross saving must reach 10.6 and net penalty must not exceed 2.0; at smaller gross saving, allowed penalty shrinks. N1 assumes no critical-path penalty. No measured candidate supports those premises yet. Ranking is by cheapest testable mechanism, not invented nonzero lower bounds or distinct performance forecasts.

**No better supported alternative.** Event-only after-W13 and grid-padding partition stay closed as built. Enforced SM affinity is not what the earlier partition tested, but has neither an available validated mechanism here nor a demonstrated positive bound; it does not outrank N2. N4–N6 retain MODEL combined [0.6,4.1] µs/layer, below the 4.4 bar, and N6 depends on first solving the shared interference. Reusing the old own-FP8 kernel unchanged has only a MEASURED 1.2 µs proxy gain, not enough to justify replacing the current top candidate.

### Resource feasibility is necessary, not a residency proof

Humming's installed 0.1.17 source exposes `block_shape`, `warp_shape`, `num_stages`, `use_stream_k`, `use_warp_spec`, and `num_ctas_per_sm` (`humming/config/config.py:524–545`); `humming/forward.py:161` accepts `tuning_config`. The vLLM dense compute config only selects compute semantics (`vllm/model_executor/layers/quantization/utils/humming/linear.py:156–163`): this is **not an existing serving tuning flag**. A future isolated prototype can reuse the Humming entry point rather than rewrite FP8 math or repack weights. Proposed bounded compile search: small-M MMA, N=64, K=32/64, two/three stages, no producer warpgroup; enumerate only legal configurations. These are search coordinates, not a claim that any config compiles or meets resources. Keep the same accumulation semantics and do not introduce activation FP8 quantization to obtain a faster answer.

- Production ring: allocation-rounded registers 22,528/CTA, shared payload 102,960 B/CTA. MODEL remaining registers `65536 − 2×22528 = 20480`.
- **Correction to record 2's boundary:** `233472 − 2×(102960 + 1024) = 25504 B` includes the shared CTA's own reserve. Its static + launch-dynamic **payload must be ≤24,480 B**, since `2×(102960+1024) + (24480+1024) = 233472`. Account for allocation rounding, threads, warps, block slots and the actual device carveout as well; equality is not proof of residency.
- The stamped ring is different: run31's observed 89 registers (frozen build: 92) round to 96, or 24,576/CTA. Its two-CTA register remainder is only **16,384**, not 20,480. **Chosen diagnostic strategy:** minimal CTA start/end/SM-ID ring stamps must compile at ≤88 registers/thread, with the same allocation-rounded resources and two-CTA occupancy as production; shared diagnostic stamps must likewise preserve the selected shared configuration's resource allocation. Primary net timing uses unstamped binaries. If this resource-equivalent probe cannot be built, return BLOCKED; do not substitute the existing 96-register ring or interpret its failure as a production N2 failure. Shared-only SM IDs cannot prove where/when ring CTAs reside.
- **Local compile-resource gate, not runtime:** retain exact sm_90a cubin, build flags/hash, `cuobjdump --dump-resource-usage`, static/register resources and launcher dynamic-smem evidence. Dynamic launch size is not established by cubin inspection alone. Check both production and diagnostic joint budgets, identical routed SASS, no spills, and matching L1/shared carveout. Missing evidence fails closed. This task has not compiled a candidate.
- Local `cudaFuncGetAttributes`/occupancy validation of sm_90a is **BLOCKED on the 4070 Ti (SM89)**. The agreed replacement is local compile evidence, then H200 runtime checks **before timing**: actual attributes, chosen dynamic allocation/carveout, device limits and occupancy API results. An occupancy API for either kernel alone cannot certify heterogeneous co-residency; the arithmetic and stamps below remain mandatory.

### What the closed attempts actually exclude

All numbers in this table are MEASURED single-H200 full-graph proxy µs/layer, not e2e. Historical common fixture: 24 layers, 36 routed rows/21 experts; it is not today's D22 fixture. Do not use the old copies-only-subtracted “in-graph” number as a complete-layer gain.

| Attempt / original source | Result and what is ruled out | What remains untested |
| --- | --- | --- |
| After-W13, run20 `/data/tmp/run20/pull/out/saw.log:10–19` | Fork 70.8/70.8; after-W13 75.0; no-shared 58.2. Event-only rescheduling regressed 4.2 despite W13 returning to 30.14. Delayed shared completion erased the removed stall. | Another shared kernel/admission policy. The attribution of delayed launch to W2 occupancy was a MODEL, not a universal impossibility proof. |
| Fold-v1, run19 `/data/tmp/run19/pull/out/fold.log:19–50` | Fork 79.2/79.2 vs fold 80.4/80.5; saving −1.25. W13 improved 40.54→36.69, but W2 worsened 25.87→30.54 and activation tail 10.56→13.22. That implementation loses. | Separately templated v2: v1 also changed routed SASS/resources and serialized shared activation halves. Its no-shared 72.0 was already slower than the earlier same-node 58.5. No v2 gain is measured. |
| Grid sizing/smem padding, run19 `/data/tmp/run19/pull/out/smp.log:2–30` | Baseline 70.8; reserved-SM parameter 0/4/8/12/16 gave 70.7/71.5/71.8/72.0/72.8. This sweep fails the gain bar. | This was **not physical SM affinity**; best-arm stamps at parameter 0 do not establish separation for nonzero parameters. Other real occupancy arrangements are not falsified. |
| Own FP8 shared chain, run19 `/data/tmp/run19/pull/out/sfp8.log:18–50` | M6 standalone full shared chain 16.8 vs Humming 21.4; no-router graph 69.8 vs 71.0, only 1.2 saved. Router-proxy graph 104.1 vs 98.1 lost 6.0. Standalone improvement does not transfer. | The 16.8 is **gate-up/act + down, not isolated W13**. Router proxy actually ran 38.90/39.71, not the historical 9.85 window, and left W13 effectively uncontended. No real-router rerun was made. It neither proves nor falsifies W13-only completion inside today's 7.7 window. |

### DAG step MODEL, not a 40× speed claim

Use `superinfer/bench/dag_sim/sim.py` and `data/run27-target_verify_b1_k5.npz`: four ranks × 26 retained launches, launch 0 excluded, 40 W13 nodes. Reproduction API:

```python
g = sim.load("superinfer/bench/dag_sim/data/run27-target_verify_b1_k5.npz")
_, base = g.replay()
_, new = g.replay(sim.scaler(g, r"w13_ring", minus_ns=cut_us * 1000))
saved_step_us = -np.median(new - base) / 1000
```

MODEL cuts 1/4.4/8.6/10.6 µs give 40.000/170.5765/314.068/376.603 µs step saving. Effective `k = saved_step_us/cut_us` is 40.00/38.77/36.52/35.53, not a constant 40; speculative depth is separately k=5 in this dataset. Post-forward is unchanged. No tok/s conversion or AL claim.

The table maps an assumed **net** layer gain to an equivalent uniform W13 productive-work cut, clipping work at zero and preserving calibrated launch gaps, topology and shared branch. It is a sizing surrogate, **not a simulation of the new shared kernel**: it cannot predict occupancy, cache/bandwidth changes, router slowdown or changed shared critical-path timing. Do not shorten shared work again in this model and double-count the same gain. After a prototype, feed its separately measured branch changes into a matched graph; a newly critical shared branch may cap or invalidate this transfer. Run27→current-stack and rank/layer uniformity are explicit unvalidated assumptions.

### Cheapest positive-net-gain slice for N2 (design only)

Reuse the graph-proxy/Part-B fixture and raw-capture machinery; **do not rerun the unvalidated Part A or a standalone-only speed test**. One H200, no server, D22/top-6/six tokens, one fixed middle layer with real router/top-k, preceding work and a successor retained. Clamp inputs identically at layer boundaries to prevent random-chain overflow; record that this is still a proxy. Same weights, IDs, routing weights and state in both arms. Replace only shared W13; same shared act/down and same routed binaries. If a real-producer fixture is unavailable, return BLOCKED rather than substitute a long router stand-in. D1 and D sweeps are deferred: they cannot prove this optimization's D22 net gain.

1. **Before H200:** compile-resource checks above, a bounded legal-config shortlist (at most four), capture/dependency checks, and parser CPU tests. No candidate is built by this docs task. A proposed run is blocked until these artifacts exist. A future pack must name its exact candidates and correctness tolerance before data.
2. **First on H200:** runtime resource/occupancy gate, then warm all paths and check correctness. Routed output must match the unchanged deterministic routed path; shared W13/complete layer must pass the predeclared same-work BF16 accuracy check, all outputs finite. Include a missing-half mutant and prove the checker rejects it. Preserve fork-before-router, routes-only ring dependency, and join-after-both branches.
3. **Exploration then held-out confirmation:** use at most five alternating paired blocks per resource-valid config to pick the best *complete-layer* result, not fastest standalone shared W13. Freeze that winner, then collect 20 new alternating baseline/candidate pairs; no selection using confirmation pairs. Read-flush weights (>L2) before each replay outside the timed graph. Compile/capture/allocation/logging excluded from timing. Retain all pairs, including slow or failed ones; incomplete collection is INVALID.
4. **Time the actual contract.** For each arm, in one replay let Q=input-ready→routes-ready, R=routes-ready→ring-end, T=ring-end→complete shared+routed join. Primary paired saving is `(Q0+R0+T0)−(Q1+R1+T1)`. With S=R0−R1 and P=T1−T0, net is **S−P+(Q0−Q1)**. This charges both any slower shared critical tail and router interference; do not subtract the entire standalone shared slowdown if it stays hidden. Also retain shared-W13 start/end, complete-shared-end→join, ring-end→join, and shared-W13 duration, so a later shared join cannot masquerade as a removed stall. Compute per-pair quantities before aggregating; independent medians do not obey this algebra.
5. **Prove the mechanism separately from performance.** In diagnostic replays retain every shared/ring CTA's SM ID, start/end and resource identity. Require a nonempty **temporal overlap on the same SM**, not merely repeated SM IDs at different times; retain counts of overlapping shared + one/two ring CTAs and their durations for every planned pair. At least 18/20 candidate diagnostic replays must show actual same-SM overlap; baseline shared must be live at routes-ready in at least 18/20. Inspect whether two-ring residency occurs rather than inferring it from the budget. Missing/ambiguous rows, clocks, capture identities or changed diagnostic occupancy fail closed. No cross-epoch subtraction of CUPTI and globaltimer absolute timestamps. Same-SM overlap is necessary evidence, not by itself proof of the entire causal gain.
6. **Primary timing is unstamped/unprofiled full-graph replay**, independently of the diagnostic replays; retain raw graph-event samples and do not mix their times with stamped CUPTI phases. Diagnostic stamps are for attribution only. Require no unexplained whole-proxy regression outside the selected layer; time the full proxy too. This is still not serving/e2e speed evidence.
7. **Positive L decision:** on the 20 held-out paired net savings, report mean, median, all rows and a two-sided 95% paired bootstrap interval (10,000 resamples, fixed seed 31; resample whole pairs). Require its lower endpoint **>0**, plus correctness/resource/residency gates, to establish a positive statistical lower bound for this fixture. This does not rewrite the pre-run L=0. A mean <0 misses the prediction; CI crossing zero is inconclusive. Require ≥4.4 µs/layer net as well before promoting beyond a tiny-gain prototype (MODEL DAG ≈170.6 µs/step); positive-but-smaller is not the optimization bar. Re-evaluate this step transfer from measured branch timings before any serving proposal.

**Budget / fail-closed handoff.** MODEL cap 180 s on an already-authorized H200: setup/runtime gate 30 + warm/correctness/capture 50 + bounded tuning/confirmation/diagnostics 70 + hash/pullable report/cleanup 20 + reserve 10. Prebuild outside this budget; no on-node compile or hidden retry. If actual setup or diagnostic collection cannot fit, return BLOCKED with a revised budget before running, not a smaller denominator after timeout. This record is a spec, not an executed pack: local compilation, CPU parser tests, candidate accuracy, runtime occupancy, co-residency, H200 net saving, serving transfer and model eval are all **NOT RUN**. Only evidence review, arithmetic and CPU DAG replay were performed.

### 2026-11-02 N2 implementation addendum — before H200 candidate data

Coordinator amendments; record 4's net predictions and acceptance thresholds are unchanged.

- **Node cap becomes 480 s**, including setup, cleanup and manifests. Setup-only JIT compilation is allowed before timing, including serving's actual GateLinear CuteDSL path. Retain source hashes and produced artifact hashes; both arms must use the same router/routed artifacts. Build failure, arm mismatch or deadline exhaustion fails closed. Do not substitute cuBLAS for the serving router or compile inside a measured region.
- **Placement-only ring instrumentation may allocate 96 registers/thread**, while primary net timing remains unstamped at 88. Two diagnostic ring CTAs use 49,152 registers, leaving 16,384 for shared W13. Each admitted shared diagnostic configuration must fit this stricter joint budget, with no spills and the same shared memory, block/grid configuration, carveout and two-CTA ring residency. Actual temporal same-SM overlap remains mandatory. If these hold, observed coexistence in the higher-register diagnostic proves resource feasibility for the lower-register production ring (monotonic capacity argument). It does not guarantee identical scheduler decisions or negligible instrumentation effects; only the uninstrumented paired timing can establish net gain. Missing joint resource/runtime evidence still blocks the slice.
- **Accuracy is tolerance-based, not bitwise for shared W13.** Freeze relative L2 ≤0.01 and max absolute error divided by max reference magnitude ≤0.01, finite outputs, against both current Humming and an FP32 dequantized-weight oracle; require the missing-half mutant to fail. Shapes/dtypes are unchanged. Different Stream-K/tile reduction order can change BF16 rounding. MEASURED historical full-MoE reference repeat spread was 0.50–0.55% relative L2 (`/data/tmp/run8/pull/j1/reference-noise-smoke.json`); this is context, not a transferable measured noise floor for the new W13 fixture. Measure repeated baseline outputs in the slice too. Any later serving-default proposal requires gsm8k and long-context accuracy gates; these local/slice tolerances do not replace them.

### 2026-11-02 run 32 grading and N2 v2 admission addendum

**Run 32 v1: INVALID/BLOCKED (accuracy).** One H200 passed runtime resources and isolated shared-W13 accuracy, then stopped before timing on the primary `n64k32s2` complete middle-layer output. MEASURED relative L2 **0.008497425** passes; max absolute error/max reference **0.010650224** exceeds the unchanged **0.01** limit. All three routed outputs match bitwise. This is an observed complete-output tolerance miss, not a routed stand-in failure or a proven comparison defect. Diagnostic graph correctness, other configurations' complete outputs, residency and net savings were not reached. Do not infer that the other configurations pass or fail.

Source: `/data/tmp/run32/pull/out/out/n2/probe/graph-accuracy.json`, SHA256 `9053e41848be4bc9aca8526d26d90885c7f2385a33272a28ceba7765fd327bdc`; isolated checks: `probe/accuracy.json`, SHA256 `71db9052e68c8fb3cb658c1a4ac02e878d9d2db5e613c32d180b324b4cefe9c4`. The pulled files verify against `PULL_SHA256SUMS`. The same-graph baseline repeat's three layer outputs have MEASURED relative L2 **0.004743546–0.005365562** (middle: **0.004743546**) and scaled maximum error **0.006465517–0.007281553** (middle: **0.006726457**). This is one observed repeat across three layers, not a statistical noise bound. The candidate's middle-layer discrepancy exceeds that observed repeat; isolated W13 passing does not establish complete-layer accuracy. The GPU node was destroyed; no serving result.

**V2 protocol, frozen before new v2 data:** keep every numerical/resource/residency/performance gate unchanged. Run the complete graph accuracy gate for **each** configuration before any tuning; log and exclude configurations failing production or diagnostic accuracy. The search and held-out winner must use only passing configurations. If none pass, return **`N2 REJECTED-ACCURACY`**, a completed rejection rather than an invalid experiment. Missing evidence, broken baseline controls, nonfinite references, resource failures or incomplete collection remain INVALID/BLOCKED; do not turn infrastructure errors into candidate rejections. Isolated shared-W13 checks remain mandatory per admitted configuration. No retry-until-pass, input/seed substitution, tolerance widening or removal of a failing metric.

Retain each configuration's full-layer relative L2 and scaled maximum error against the same frozen baseline output. Report the run32 baseline-repeat range above as historical context and collect five new full-graph baseline repeats per primary/diagnostic path, all under the same unchanged checks. Report per-layer repeat ranges and candidate/reference-discrepancy ratios without subtracting noise from error or using those ratios for admission. Every candidate must still pass the absolute 0.01 gates. Local SM89 comparisons may guide diagnosis, but cannot establish H200 admission or serving accuracy.

### 2026-11-02 N2 v2 oracle-reference amendment — before revised-gate data

The coordinator withdraws the proposed ≤2× baseline-repeat criterion. This amendment follows local Stream-K-off diagnosis, **not** a blind preregistration relative to that diagnosis; it precedes collection under the revised full-FP32 oracle gate and all v2 H200 data. V1's INVALID/BLOCKED accuracy grade remains unchanged. V2 is not sealed or run on H200.

- At both the **shared chain and complete layer**, compare each configuration to the same FP32-dequantized-weight oracle. Each of relative L2 and max absolute error/max oracle magnitude must be **≤1.10 times the shipped baseline's error against that oracle**, and **≤0.01 absolute**. Candidate-vs-baseline discrepancies and five baseline repeats remain diagnostics, not admission criteria. Use the first frozen baseline sample for the 1.10 comparison; do not select a favorable repeat. Finite references and complete evidence remain mandatory.
- The complete-layer oracle must compute routed experts, shared experts, nonlinearities, route-weight reduction and final combine in FP32 from the same dequantized weights, using the fixture's actual route IDs/weights. No BF16 intermediate or baseline output may stand in for that oracle; disable TF32. If this cannot be built, explicitly retain the previous full-layer baseline gate and report the limitation rather than silently substituting an oracle.
- The candidate shortlist becomes Stream-K-off data-parallel tiles passing the revised gates locally, plus any Stream-K tiles that pass. Local qualification does not waive on-H200 admission. Data-parallel load imbalance at M6 may erase the resource benefit; only the unchanged full-proxy paired timing decides performance.
- All other resource, negative-control, routed bitwise, residency, paired timing, deadline and later serving/model-evaluation gates remain unchanged. No candidates passing yields REJECTED-ACCURACY before tuning; invalid controls/incomplete evidence still fail closed.

**MEASURED diagnosis, SM89 shared chain only:** five repeats, fixed input/weights, no timing or routed/full-layer claim. Baseline repeat relative L2 is 0.001264–0.001478; the four data-parallel tiles differ from baseline by 0.004629–0.004654 but are deterministic in this sample. Against the earlier oracle (FP32 matmuls with BF16 inter-stage boundaries), data-parallel chain relative L2 is 0.0000838 (K64) / 0.0004849 (K32), versus baseline 0.004620–0.004626. These are diagnostic results, **not** results against the new fully FP32 chain oracle. Source `/data/tmp/si-moe-n2-local-dp-v2/result.json`, SHA256 `1e196ca76103e595642cc53a5f7377db01798b5c0625b8f2fa2afc14be931def`; script `/data/tmp/si-moe-n2-local-dp-v2.py`, SHA256 `c6832aed8bc0f8d309306ffeae1fc8ecb4625fbb395c06f6d7ad8902e6671bd6`.

**MODEL scheduler audit:** including padded output tiles, mean Stream-K slices/tile on SM89 are baseline 3.10 versus N2 K32s2/K32s3/K64s2/K64s3 4.00/4.10/4.00/3.95; H200 baseline 5.00 versus 7.10/6.90/6.60/6.00. H200 baseline stages4 is inferred from the pinned heuristic and corroborated by measured shared memory, not recovered generated source. On SM89, 16/18 real baseline tiles use ordered BF16 additions, while 17–18/18 N2 tiles cross the >3-slice BF16-atomic threshold. Each CTA accumulates in FP32 but narrows its partial before inter-CTA reduction. Humming exposes no independent FP32 partial-sum dtype while retaining BF16 output; `use_f16_accum=False` controls the intra-CTA MMA accumulator only. Counts support, but do not alone prove, numerical causality. Exact K partitions, source hashes and assumptions: `/data/tmp/si-moe-n2-splits-v2/{splits.py,result.json}`.

**MEASURED v2 local shortlist (SM89, shared chain only, revised oracle gate).** Fixed H200-probe layer seeds (inputs 3100+i, W13 310+i, W2 610+i), five repeats per arm. The gate applies to every repeat and layer: each metric must be ≤ min(0.01, 1.10 × the frozen first baseline sample). Frozen baseline chain-vs-FP32-oracle relative L2 is 0.004258/0.004333/0.004622 by layer. All four Stream-K tiles **fail** (worst ratio relL2 1.15–1.19×, scaled max 1.25–1.40×). All four data-parallel tiles **pass** at worst 0.459× relL2 and 0.526× scaled max (0.00196–0.00198 relL2, deterministic across repeats). Source `/data/tmp/si-moe-n2-shortlist-v2/result.json`, SHA256 `f3b90938c1fc37e85b85e2e0c58459b51d59640515ac6af79a5aeaeec1867efd`. The local 4070 cannot run the shipped ring (102,960 B/CTA), so **there is no local full-layer result**; full-layer oracle admission happens on H200 before the search.

**Offline SM90a resources for the DP tiles** (`/data/tmp/si-moe-n2-compile-v3/compile-results.json`, SHA256 `7ee6ed2df9bbeaa7d21f5edf47e39ff363a1c9c88ba04badf65255dc92c15912`). All production cubins pass (≤10,240 allocated registers, payload ≤22,528 B, no spills). For `n64k32s2-dp` (72 vs 64 regs/thread) and `n64k64s3-dp` (96 vs 80), the stamped placement variant allocates more registers than production. The frozen shared-diagnostic equivalence gate therefore marks them BLOCKED; they are excluded from v2 rather than relaxing the gate. A placement variant at or above the production allocation would support only the same monotonic feasibility argument as the ring; admitting them needs a new dated coordinator ruling first. The v2 shortlist is `n64k32s3-dp` and `n64k64s2-dp`. Locally on SM89, the direct cubin launch of all four DP tiles matches `humming_forward` with the same config bitwise, including graph replay and placement rows. In DP mode, CTA i owns N tile i: CTAs 0–17 produce real output, 18–19 padding only, and 20–131 are idle (MODEL, scheduler source). Placement overlap is counted only over CTAs 0–17. Idle rows must still be written, unmigrated and nondecreasing, because a 1-tick tie between start and end is possible.

### 2026-11-02 run 33 grading and N2 v3 admission addendum

**Run 33 (v2 pack `a255655c`, 1×H200): INVALID/BLOCKED (baseline control).** A first attempt refused to start: the dry run had written `__pycache__` into the pack root, which the real run's exact-coverage check rejects. A second attempt from a fresh extraction passed runtime resources and every isolated W13 check (8/8; mutants rejected), then stopped before timing.

The stop was the shipped baseline's own complete-layer control. MEASURED: on layer 2, max abs error / max oracle magnitude is **0.01002** in 2 of 10 baseline repeats (primary repeat 1, diagnostic repeat 3), above the frozen 0.01. Baseline relL2 against the oracle stays at 0.0054–0.0060 on every layer and repeat, and routed outputs are bitwise in every row. Under the v2 rule this invalidates the run. It is not a candidate rejection, and no timing, residency or net result exists.

Both DP candidates' rows were collected before the stop. Their middle layer (the only one that changes) reads relL2 / scaled max 0.00258 / 0.00458 for the full layer and 0.00198 / 0.00293 for the shared chain, in both primary and diagnostic graphs. The baseline median is 0.00581 / 0.00629 and 0.00558 / 0.00624 in primary. These are recorded, not graded. Source: `/data/tmp/run33/pull/out/out/n2/probe/graph-accuracy.json`, SHA256 `262707ead2aaa58f7c3be8c3eb3365ce74251a33f76597fd15903a23229de8aa`; `PULL_SHA256SUMS` SHA256 `69fa362e26d63913c9a3e9fc26642aa3448b273b0815f94b5d79fcdc5981e92e`.

**V3 protocol (coordinator ruling; disclosed as post-hoc).** This amendment was written **after** seeing run 33's numbers, and those numbers already satisfy it. V3 therefore is not a blind test of them; admission and grading use only the fresh v3 run.

- **Baseline-control validity:** on every layer and in both oracle comparisons, finite and relL2 ≤ 0.01, plus routed bitwise. The absolute 0.01 max-error limit is dropped for baseline controls only, because production Humming (Stream-K) itself reaches 0.01002. In candidate graphs, layers 0 and 2 run baseline arithmetic and use this same control. A failure there invalidates the run; it does not exclude the candidate.
- **Candidate admission:** middle layer only, for the complete layer and the shared chain, primary and diagnostic separately. Each of relL2 and scaled max must be ≤ min(0.01, 1.10 × the **median** of that path's five baseline repeats). The median replaces v2's frozen first sample. The 0.01 absolute limit still applies to candidates.
- Isolated W13 checks, mutants, resources, residency, paired timing, the verdict ladder, the deadline and later serving/gsm8k/long-context gates are unchanged.
- **Pack hygiene:** every pack Python invocation runs with `-B`, so no bytecode is written. The exact-coverage check stays strict, and the seal step verifies that the dry run leaves the pack root unchanged.

### 2026-11-02 N2 v3.1 isolated-control addendum — before v3 data

Coordinator ruling, made before any v3 H200 run; v3 (`dc158fdb`) was never run. The isolated shared-W13 baseline controls now match the graph control. Both the baseline-vs-oracle check and the five baseline self-repeats gate on finite and relL2 ≤ 0.01; max error / max reference is reported but does not gate. The reason is the same as for the graph control: production Stream-K output cannot be held to a bound it does not itself meet. Isolated candidate checks are unchanged: both metrics ≤ 0.01 against both current Humming and the oracle, and the dropped-half mutant must fail. The graph-level rule from v3 is also unchanged: the candidate's middle layer must be ≤ min(0.01, 1.10 × the baseline median) on both metrics. Every other gate is unchanged. Pack: `n2-h200-v3.1`.

### 2026-11-02 run 34 grading — N2 STOP

**Run 34 (v3.1 pack `bf5cae25`, 1×H200): INVALID/BLOCKED overall by the frozen ladder.** The run stopped in the placement diagnostic, so no residency, two-ring or attribution gate was evaluated. Before that it passed the runtime resource gates (both phases) and v3.1 accuracy admission: both DP tiles pass the middle-layer oracle gate in primary and diagnostic graphs. Full layer: relL2 / scaled max 0.00258 / 0.00458 against limits 0.00621 / 0.00660. Shared chain: 0.00198 / 0.00293 against 0.00595 / 0.00610. Routed outputs are bitwise in every row. An independent grader (`reports/data/n2-shared-w13-runs32-34-2026-11-02/tools/grade.py`) recomputes admission, selection and the held-out bootstrap from raw rows and reproduces the probe's files exactly. Pull manifest SHA256 `911c4ee4376d1e93f4c6a7cad823c0247fcf5a8f7499947f7f7585f2b709d501`.

**MEASURED primary timing** (unprofiled, unstamped, CUDA events around the whole three-layer graph; only the middle layer changes; delta not divided by 3):

- Tuning, 5 pairs each: `n64k32s3-dp` −11.35 µs and `n64k64s2-dp` −16.79 µs mean saving; `n64k32s3-dp` was selected.
- Held-out 20 pairs: mean saving **−13.32 µs**, median −14.67, paired-bootstrap 95% CI **[−15.13, −11.43]**, 20/20 pairs negative (−4.80 to −20.51). Baseline proxy median 237.0 µs, candidate 250.6.
- Source: `run34/probe/confirmation-n64k32s3-dp.json`, SHA256 `5734aed6d30f8c70a0e688f7636c3b71c4f10d1e3903a9084140862a289c2151`.

Even with the run INVALID, these pairs support one claim: on this fixture the DP candidate makes the middle layer about 13 µs slower, entirely outside record 4's MODEL [0, 8.6] µs. That is a measured miss, with no positive bound and no promotion. No serving or tok/s claim.

**Attribution (diagnostic only):** one profiled pair from the stamped diagnostic graphs (ring 89 regs, stamped shared), CUPTI timestamps, n = 1. Use it for direction, not magnitude.

- **Shared W13 is 7.7× longer.** The candidate's middle-layer shared W13 runs 77.8 µs, against the baseline's 10.1 µs. In DP mode only 18 CTAs of 64 threads do real work at M6 (20 N tiles of 64, two padding). Moving the 6.08 MB of W13 weights and scales takes them about 78 GB/s in aggregate, roughly 4.3 GB/s per CTA. That is consistent with a per-CTA, latency-bound load: few bytes in flight per SM.
- **The shared chain becomes the critical path.** The candidate's shared W2 ends at 235.7 µs, after the routed chain (ends 227.8), and the join waits 7.9 µs for it. In the baseline the whole shared chain ended at 180.7, about 58 µs before the routed chain (238.9).
- **Co-running slows the routed ring instead of freeing it.**
    - Routes-ready to routed end takes 69.1 µs for the candidate, against 64.1 µs for the baseline.
    - The ring starts 5.1 µs after routes are ready for the candidate, against 4.7 µs for the baseline. That is no measurable residency gain at ring start in this proxy.
    - The baseline's shared W13 had already ended 7.2 µs before routes were ready. What co-ran with the ring start was the shared W2, not the W13 N2 targets. **This is a property of the proxy, not evidence against the serving stall.** In serving (§2 of this file, runs 24/27), Humming starts 7.7 µs before routes-ready, runs 19.6–19.9 µs beside the router, and ends 11.9–12.3 µs after routes-ready. Run 31's harness also had shared live at ring start in 20/20 replays (+9.5 µs). This proxy's baseline W13 ran 10.1 µs alone and finished early, so it had no ring-start stall to remove.
    - The candidate's routes were ready about 3.9 µs earlier relative to the input clamp: the small W13 interferes less with GateLinear/top-k. That is the only positive effect observed.

**Placement-order stop:** the run stopped on the phase parser's check `require(up.end <= activation.ts and activation.end <= down.ts, "invalid shared W13/activation/W2 order")`. In pair 0's candidate trace, middle layer, the activation spans 227.54–230.39 µs and the shared W2 starts at 229.82. The recorded overlap is 0.57 µs. Both kernels are on the same captured stream (17) with consecutive graph nodes. Neither uses programmatic dependent launch: SM90 Humming inherits `should_use_pdl_for_input → False`, and the generated source has `kUsePdl = false`. A real dependent kernel cannot start before its predecessor ends, so this is most likely CUPTI activity-timestamp skew under heavy concurrent load (hypothesis, not proven). It is not a dataflow error. The fail-closed rule worked as written; a sub-µs timestamp tolerance would be a new rule. This does not affect the primary timing, which uses separate unprofiled graphs.

**Recommendation: STOP the DP form of N2.** The small-tile forms tested here have no credible path to 4.4 µs/layer. This does not show the serving ring-start stall is absent; this proxy simply did not reproduce it.

- **Stream-K small tiles fail accuracy:** MEASURED on SM89 at 1.15–1.40× the baseline's oracle error, plus the run 32 miss.
- **DP small tiles lose:** MEASURED −13.3 µs on H200.
- **DP with more real-work CTAs** (block N 16 → 80 tiles, 72 real): this only shortens the W13 critical-path penalty. At the measured ~4.3 GB/s per CTA it is still ≈20 µs, against the baseline's 10.1 (MODEL, linear in CTAs, optimistic). It inherits the ring contention, and adds no source of gain.
- **Split-K with an FP32 workspace and about 132 CTAs:** this could match the baseline's W13 time and keep accuracy (MODEL). Its gain would come from removing the serving ring-start stall, which this proxy does not reproduce (see the caveat above). Its bound is therefore **unsized**: run 34 cannot set U, and an earlier draft of this record that used it (U = +4.7) is withdrawn. The run 34 cost side carries over as a lower-bound risk: routed +4.9 µs under co-running, plus the workspace reduction. Sizing it needs a serving-shaped proxy that reproduces the router co-run.

The next questions are N1 and fold-v2; neither is started. The code for this slice (`shared_w13*.py`, the opt-in `SI_CTA_PLACEMENT` placement stamps in `stream.cu`) stays unmerged. Its diff is retained as `reports/data/n2-shared-w13-runs32-34-2026-11-02/pack-v3.1/source.diff`; default device code was byte-identical to `1ff8ca67a`.

## 5. N1 shared-W13 ordering — STOP, frozen 2026-11-02 (CPU only, no H200 run)

**Scope.** Kernel order inside the V4.1 MoE layer: graph edges and event waits only, no kernel change, outputs bitwise. This replaces the N1 row of record 4 ("finish shared W13 inside the pre-routes window", U 10.6). Humming alone ends at 12.4–12.9 µs from a start ≥ 1.5, against routes ready at 9.15, so it cannot finish inside that window by scheduling (MEASURED, runs 24/27). Evidence: [`reports/data/n1-order-sizing-2026-11-02/`](../../reports/data/n1-order-sizing-2026-11-02/README.md).

**MEASURED natural orders** (runs 24/27 serving, 13,801 MoE layers, µs from MoE input ready). Usual order: Humming 1.47 → 21.38, beside `tf32_hc_prenorm_gemm` on `mhc_stream` (16 CTAs × 232,448 B, 1.25 → 9.63). The router is not the cause: Humming already starts before top-k (4.99). About 4% of layers run differently:

- **A:** Humming 9.8 µs while the prenorm co-runs over the same window; top-k starved until 17.3; layer's shared chain done before the ring. Same-layer paired routed end **−8.1 / −10.9** (run 24 / 27); ring end −2.0 / −4.1.
- **B:** Humming first, prenorm pushed to 4.0 → 24 µs. Routed end −1.3 / −3.6; ring end +1.1 / −0.2.

These layers self-select into their order. Same-layer pairing removes layer identity, not per-step conditions (routes, D); A's p90 is +0.7 / +0.9 µs.

**First freeze, withdrawn the same day.** N1-A ("force A: prenorm, then Humming to completion, ring after Humming") was frozen at [−1.1, +10.9] µs/layer, which is MODEL [+44, −386] µs/step on the run 27 DAG and e2e [0.9945, 1.051]× at run 29's 7.923 ms per draft. N1-B ("mhc_stream waits for Humming": [−1.1, +3.6]) was STOP. N1-R ("router after shared W13") was 0, already the case. U +10.9 is **withdrawn as unreachable by ordering**. A's prenorm runs in the same window as in normal order, so A is a launch-placement outcome, not a kernel order. MODEL: 16 of Humming's 132 one-per-SM CTAs wait for the 16 SMs that prenorm holds, so Humming ends at about prenorm end + 10 µs. Edges cannot pick SMs.

**Frozen verdicts (MODEL from MEASURED medians, unpaired; ring alone 32.1 µs and ring end → routed end 23.2 µs, both from A, optimistic for the edges):**

| ID | Forceable edge | Routed end, µs/layer saved | µs/step (DAG) | e2e (MODEL) | Verdict |
| --- | --- | --- | --- | --- | --- |
| F1 | routed experts wait for the shared gate_up end | ≈ +0.6 (ring end −3.4) | ≈ −24 | ≈ 1.003× | STOP: ≈ null, loss risk if shared act/W2 still overlap the ring |
| F2 | F1, plus Humming waits for the prenorm end | ≈ +2.6 (ring end −1.4) | ≈ −102 | ≈ 1.013× | STOP: below the 4.4 µs/layer bar |
| N1-B | `mhc_stream` waits for Humming | [−1.1, +3.6] | — | — | STOP (unchanged) |
| N1-R | router after shared W13 | 0 | 0 | 1 | already the case |

**Not run.** F1 exists as opt-in flag `SUPERINFER_MOE_RING_AFTER_SHARED_W13` on branch `si-moe/n1-order-flag` (`028fb4de6`, unmerged; diff in the evidence directory). A 4070 graph check through the real `SharedExperts` wrapper is bitwise-equal on vs off, with one added edge, and the mutant FAILs. A 4×H200 serving phase pack (SUMS `9db19bca…`) was sealed but is **never run**. Its order gate ("ring after Humming end in ≥95% of layers") would have passed by construction even with Humming still at ~20 µs. Any later order gate must classify A by Humming duration as well as by order. No tok/s or accuracy claim.

**Next.** The lever is placement: whether the prenorm GEMM can co-reside with a Humming CTA, or run on fewer SMs. A's −8.1 / −10.9 are the ceiling for that question, not a bound for it.

### 2026-11-02 placement addendum — A is mostly light routes; placement STOP

Placement is STOP as well. The question was whether the prenorm GEMM could co-reside with a Humming CTA, or use fewer or wider CTAs.

- **Co-residence is impossible on registers alone** (MEASURED, CUPTI kernel records, run 27). Humming uses 96 regs × 640 threads = 61,440 of the SM's 65,536 registers. The prenorm uses 255 × 256 = 65,280. On top of that, the vendored DeepGEMM host code (`sm90_tf32_hc_prenorm_gemm.hpp`) sets dynamic shared memory to the full 232,448 B whatever its stage count needs. The prenorm is DeepGEMM's JIT kernel, not ours.
- **A's −8.1 / −10.9 are withdrawn as a ceiling: they come from route size.** Same-layer paired, A's `w13_ring` is −10.27 / −11.27 µs and its `w2_ring` −8.00 / −8.46 (`sizing/dproxy.txt`). With the run 29a per-expert slopes (0.943 and 0.653 µs), both imply about 11–13 fewer distinct experts (MODEL). In normal-order layers, `w2_ring` stays at 29.4–33.3 µs across 0 to ≥9 µs of overlap with the shared W2, so co-running does not explain the shorter `w2_ring`. A is mostly light-route layers, not a schedule.
- **B is the unconfounded measure of "Humming not blocked".** Its paired `w13_ring` / `w2_ring` are −0.61 / +0.67 (run 24) and −2.38 / −0.40 (run 27). B runs Humming at 10.5 µs instead of 19.9, and its routed end moves only −1.3 / −3.6 µs. The ring end is ~50 µs in all three orders.
- So any placement or prenorm-split change that only makes Humming fast is bounded by B: **[0, 3.6] µs/layer** (MODEL from MEASURED B), below the 4.4 bar. Fewer prenorm CTAs lengthen the prenorm. More CTAs block more SMs, and Humming still ends about 10 µs after the prenorm. Neither beats B.

This also weakens record 5's F1/F2 MODEL. Those rows used A's ring and tail durations, which are light-route values, so they are more optimistic than labelled; at normal routes F1 is more likely a loss. The record 5 table stays as frozen.

### 2026-11-02 family close — run 31 reconciliation and N3 (fold-v2) STOP

**Run 31's co-running attribution does not transfer to serving.** Run 31 Part B (record 4) measured +9.54 µs of w13_ring context from a co-running shared W13. That is 83% of its 11.52 µs total. In serving (runs 24/27, this record), the ring ends at ~50 µs in all three natural orders. Order B cuts Humming's overlap with the ring from about 11.6 µs (9.76 → 21.38) to about 3.7 µs (9.12 → 12.86), and its routes match normal. Yet B's routed end moves only −1.3 / −3.6 µs, and its paired w13_ring −0.61 / −2.38. So in serving, the co-running shared W13 costs the layer at most 3.6 µs, not 9.5 (MEASURED bound, B self-selected). The likely causes are hypotheses, not attributed:

- the harness clamps its input and runs no next-layer work, which leaves a last-layer graph tail (run 31's own UNEXPLAINED caveat);
- in serving, the mHC prenorm already holds 16 SMs, so the harness's clean co-run is not the serving one.

**N3 (fold-v2): STOP (MODEL).** Folding the shared expert into the ring removes the Humming co-run, which B bounds at [0, 3.6]. It also removes the shared act/W2 co-run, which B still contains, so B alone does not cap N3. The act/W2 cost on the ring can't be identified from these traces: the ring and the shared tail (Humming end → shared W2 end, overlapping 20–32 µs of the ring) slow each other, so their overlap is not an independent variable. Instead, scale the whole-chain proxy cost by the serving/harness ratio for W13:

- Run 20 proxy fork 70.8 vs no-shared 58.2 gives 12.6 µs/layer for the full shared chain. Scaled by 3.6 / 9.54, that is ≈ 4.8 µs in serving.
- The fold still streams the shared weights inside the ring: W13 6.08 MB + W2 ≈ 3.04 MB at the run 29a marginal 3.32 TB/s is ≈ 2.75 µs.
- Net ≈ **[−1.25, +2.0] µs/layer**. L is fold-v1's MEASURED proxy result (run 19), U is this MODEL; both are below the 4.4 bar.
- **Reopen only if** a serving measurement shows the shared act/W2 co-run costing the routed path ≥ 3.6 µs/layer. That is what the fold needs, net of its 2.75 µs of bytes, to clear 4.4 together with B's 3.6. The cheapest such test is a diagnostic serving trace with the shared chain skipped (outputs wrong, timing only), compared with the same layers in a default trace.

**The shared-W13 family is closed.** N1 (ordering), placement and N3 are STOP; N2 was STOP in #43. Records 2–5 stay as frozen.

## 6. One pipelined expert kernel per MoE layer — PROTOTYPE-ONLY, frozen 2026-11-03 before any build

**Block** (optimization-rules.md §2): routed + shared MoE layers, verify forward.

- MEASURED run 27: routed chain 2754.1 µs/step, 68.85 µs/layer (work + launch gaps, `w13_ring` → `w2_sum`).
- 112.5 MB per layer at D = 22 (MODEL), so 1.63 TB/s: 40% of 4.04 and 2.47× the bytes floor.
- Nothing faster has been demonstrated, so the verdict is PROTOTYPE-ONLY.

**Change.** One launch replaces `w13_ring`, `w13_act`, `w2_ring`, `w2_sum`, the shared branch and the add. Design in [PIPELINE.md](PIPELINE.md):

- 132 one-layer persistent CTAs;
- a dynamic per-claim queue in topological order;
- per-expert `h_ready` flags;
- finisher warps for the act and the top-k combine;
- the shared expert folded in;
- 384 threads × 152 registers, which leaves room for `mhc_pre_big_fuse` (requirement R1).

**MODEL `[L, U]`**, frozen. DAG replay on run 27: `bench/dag_sim/pipeline_whatif.py`.

| Reading | L | U | Inputs |
| --- | ---: | ---: | --- |
| Kernel X at D = 22, real fold (graded in P1) | 52.0 µs | 40.9 µs | W13 0.943, W2 0.653 µs/expert (run 29a), S1 6.047 (run 30), shared 9.124 MB; L adds tail 3 + issue 3 + `S` residency 1, U tail 1 |
| Kernel X at D = 22, P0 MXFP4 stand-in (2 route-independent experts, 9.40 MB) | 51.4 µs | 41.0 µs | same formulas with 24 experts |
| Step delta, fold, R1 held | −722 µs/step | −1167 µs/step | per-instance offset (68.85 − X at D̄ 22.48) |

- **Pessimistic reading:** the run 18 G3 anchor gives X = 60.0 at D̄ 22.48, **−430 µs/step**. That is the outcome if the dynamic tail does no better than G3's static ranges, measured at a 9.9 µs tail.
- **Plan on L = −722.** The −1.1 ms estimate is the U end. In-kernel publish (P4) adds about −62 and is not counted. The −170 bar is at X = 66.5 µs/layer.
- **Required conditions** (MODEL sensitivity):
    - the shared fold: without it the DAG gives −548 / −878, optimistic, because the DAG has no residency model;
    - R1, big_fuse co-resident: if it is serialized, −66 / −512.

**P0 pass rule** (PIPELINE.md §5: 1×H200, recorded D22 routes, real `S` co-runners, arms A0 / A1 / A1-noS / A1-probe over 20 rounds):

- **HIT:** X ∈ [41.0, 51.4], and A1 beats A0 in 20/20 pairs.
- **KILL:**
    - paired saving < 4.4 µs/layer;
    - either R1 reading below 95%: probe co-resident by SM id and globaltimer, or real big_fuse ending before the kernel by CUPTI;
    - any correctness failure: FP32 oracle ≤ min(0.01, 1.10 × A0's), bitwise across replays, four mutants caught.
- **INVALID:** a resource-gate mismatch or missing raw evidence.

**Not claimed.** No kernel or measurement exists. The 4070 is used for correctness only. No e2e claim.

### 2026-11-03 addendum: static-schedule arm A1-static, before P0 data

**Why.** The coordinator relayed the user's question about Event Tensor (Jin et al., MLSys 2026, arXiv 2604.13327). This is EXTERNAL, as cited by the coordinator and not re-read here. At batch 1 the paper's dynamic scheduler lost (0.95× against an unfused megakernel) while its static schedule gained (1.03×), and the paper flags its centralized global-memory queue for contention. Record 6's dynamic arm is that pattern, so P0 tests a static schedule beside it.

**A1-static.** The kernel, events, finishers, tiles and queue order are the same as A1. Only the claim policy changes:

- after routing, the expert list (the union already built per CTA, equivalent to the paper's `exp_indptr` prefix sum) fixes the topological tile list;
- CTA c takes list positions c, c + 132, c + 264, …, in order;
- there are no queue atomics.

It is deadlock-free while all 132 CTAs eventually run, which holds because the grid equals the SM count and the co-runners finish.

**Frozen MODEL bands** (D = 22):

| Reading | L | U | Basis |
| --- | ---: | ---: | --- |
| X, P0 stand-in | 58.7 µs | 41.0 µs | U as A1: claims are prefetched, so atomics cost ≈ 0. L is the run 18 G3 static-range anchor (52.86 at D = 21 + 3 × 1.596 for one more routed and two stand-in experts + 1 act); static ranges measured a 9.9 µs tail there |
| X, real fold (P1) | 59.3 µs | 40.9 µs | record 6 G3 anchor |
| Paired A1-static − A1, per layer | +6.9 µs | −1.0 µs | +: G3's tail (9.9) minus A1's L tail (3). −: A1's claim atomics not hidden, ≤ 1 µs |

**Readings.**

- Per-CTA end spread, A1-static vs A1.
- Static end skew against each CTA's start delay, using the stamps. Prenorm's 16 SMs may start late, and a static list cannot shed their work.
- h-wait share. Under a static list, a slow SM holding W13 tiles of expert e delays every W2(e) claim.

**Decision rule.**

- If A1-static − A1 < −1.0 µs/layer in ≥ 15 of 20 rounds, P1 adopts the static policy.
- If it is > +1.0, the dynamic policy stays.
- Otherwise keep dynamic, the simpler-to-reason tail, and report the tie.
- All record 6 correctness, resource and R1 gates apply to A1-static too. Its band is diagnostic; record 6's HIT, KILL and INVALID rules are unchanged.

**Early push** (paper Appendix E). Record 6 already does the pull-side equivalent: producer warp 0 claims the next tile one claim ahead, while the current one streams. There is no push to hide, because dependencies are flags and the list order is fixed. Claim-ahead depth becomes a P0 parameter {1, 2}.

**Cost.** Under half a day. It is a claim-policy template parameter, with no new synchronization, so it fits P0.

### 2026-11-03 addendum: M1 layout changes (x per claim, 640-K W13 claims), before H200 data

The frozen bands above are **unchanged**. These are build-time layout decisions taken at M1 (commit 4480db58a, CPU only). Their MODEL cost is stated separately, so grading can attribute it.

**What changed.**

1. **x travels with each W13 claim.** Whole x per CTA in shared memory is 80 KB (8 token slots × 5120 × fp16 fragments), not the 61 KB the design assumed. With a 4-slot ring that overflows the 225 KB budget.
    - Instead, CTAs 0–31 stage x once per layer into an L2-resident fragment buffer: one warp per (token slot, 1280-K chunk), as `stage_token` does today. They then raise an `x_ready` event (target 32).
    - Each W13 claim bulk-copies its 10 KB x slice alongside its weights.
2. **W13 claims cover 640 K** (43.5 KB weights and scales + 10 KB x), not 512. Each claim then sits inside one 1280-K x-scaling chunk, so partials keep the ring's per-chunk token scaling. There are 72 claims per expert instead of 90.

**MODEL cost per layer (D = 22), not added to the band.**

| Term | Arithmetic | µs/layer |
| --- | --- | ---: |
| Extra L2 reads | x slices for (22 + 2 stand-in) × 72 claims × 10,240 B = 17.7 MB, against 8.1 MB for per-CTA staging, so +9.6 MB. L2 traffic rises from ~144.5 MB (112.5 DRAM fills + 32 L2 hits) to ~154 MB, +7%. | 0 if DRAM-bound (the design premise); ≤ +1.9 if the kernel were L2-throughput-bound at an assumed 5 TB/s sustained (+9.6 MB ÷ 5 TB/s). **No H200 L2 rate is MEASURED in this repo.** |
| `x_ready` wait | Staging takes two L2/DRAM passes over x plus a fence and atomic, MODEL ~2–3 µs. The first claims' weights (stand-in W13, route-independent) start loading at once, about 1.5–2 µs to fill a slot. Only the remainder waits, once per layer. Per-CTA x staging already sits in the 6.047 µs fixed cost (A4: 1.5–3.0), so this replaces rather than adds to it. | 0 to +1.5 |
| 640-K claims | Same bytes; 20% fewer claims and atomics; a coarser last W13 claim (1.73 µs on one SM vs 1.38). The tail is set by single-block W2 claims at the end, not by W13. | ≈ 0 |
| **Total delta** | | **[0, +3.4]** |

If the full worst case applied, L would move from 52.0 to 55.4 at D = 22. The band stays frozen. P0 reports this delta from two readings:

- per-claim stamps: the first claim's full-barrier wait relative to the `x_ready` time, stamped by CTAs 0–31;
- NCU: `lts__t_sectors_op_read.sum` against DRAM bytes, on the other provider.

### 2026-11-03 addendum: correctness gate ruling, set after the 4070 M2 data and before any H200 data

**Why.** The frozen per-layer gate, oracle error ≤ min(0.01, 1.10 × A0's), was taken from N2, where errors were about 5e-3 (Stream-K). On the 4070 M2 check (reduced sm_89 build, recorded D22 rows 0–3), A1 and A0 both sit at 1e-5 to 4e-4, so the per-layer ratio is decided by one or two bf16 flips:

| Layer | A0 vs oracle | A1 vs oracle | Elements differing from the oracle (A0 / A1) |
| --- | --- | --- | --- |
| 0 | 1.01e-5 | 1.45e-5 | 1 / 3 |
| 1 | 3.94e-4 | 3.87e-4 | 168 / 157 |
| 2 | 2.08e-5 | 2.94e-5 | 1 / 2 |
| 3 | 1.55e-4 | 1.48e-4 | 66 / 56 |

A1 vs A0 differs in 1–11 of 30,720 outputs, at most 8 bf16 ulp. The cause is fp32 summation order: in-CTA split-K of W13 claims and whole-K W2, as this record stated ("not bitwise to the ring").

**Ruling** (coordinator, 2026-11-03), replacing the per-layer ratio:

- **Primary:** relL2 vs the oracle over all checked layers concatenated (≥ 8 layers, the same rows for A0 and A1) ≤ min(0.01, 1.10 × A0's concatenated relL2).
- **Per-layer guard,** against a localized bug that concatenation could dilute: each layer ≤ min(0.01, A0_layer + 1e-4), with every output finite.
- **Unchanged:** the bitwise-across-replays and bitwise-across-policies checks, the four mutants, and the per-layer table and differing-element counts, which are reported as diagnostics.

### 2026-11-03 addendum: P0 fixture rulings (replays, router stand-in), before any H200 data

Two coordinator rulings, set after 4070 plumbing and before any H200 data. The bands, HIT, MISS and KILL rules above are **unchanged**.

**Replays and races** (ruling after the M2 mutants: two of them passed launch 1).

- The eager gate runs every policy (dynamic ahead 1, dynamic ahead 2, static) × 3 stamped replays + 1 unstamped, with scratch 0xFF and NaN out before each launch.
- Then 50 back-to-back dynamic launches (one poisoning, one sync).
- All outputs must be bitwise equal. A failure is a correctness failure, so KILL.
- In the timed graphs, A1-family outputs must be bitwise equal across arms and to the eager gate, and unchanged in every one of the 20 rounds (NaN-filled before each replay).

**Router stand-in, ruling (b).**

- **Why.** The DeepGEMM prenorm GEMM fills its SMs (65,280 registers and the full 232,448 B of smem per CTA, 16 CTAs; optimization-log 11-02), so no persistent CTA can sit beside it.
    - In serving it takes its SMs first. Serving medians from MoE input ready, the fork (si-moe, runs 24/27, `/data/tmp/si-moe-n1-sizing/`, PR #44):
        - prenorm 1.25 → 9.63 µs;
        - shared W13 1.47 → 21.38;
        - GateLinear + top-k 4.99 → 9.15 (routes ready);
        - ring start 9.76.
    - The frozen fixture's bare route copy made routes ready 1–2 µs after the fork, so the MoE kernel launched while the prenorm still held, or had not yet taken, its 16 SMs.
- **Change, in every graded arm, A0 included.**
    - A main-stream `router_proxy` (6 CTAs × 32 threads, a globaltimer spin read from device memory) runs between the fork and the route producer.
    - Pilot replays of the five graded arms, taken exactly as timed samples (256 MB flush, one profiled replay), tune the spin. The target is a median routes-ready − fork of 9.15 µs, where the fork is the layer's first kernel start.
    - Pilots are not graded. X still starts at routes-ready.
- **Fixture gates. Failing either is INVALID, not KILL: a fixture failure, not a kernel failure.**
    - Every graded sample's median routes-ready − fork is within 9.15 ± 1 µs (MEASURED per replay and reported).
    - The prenorm starts before the MoE work (A0: the first `w13_ring`) in ≥ 95% of layers of each graded arm with `S`.
- **Reported as a fidelity diagnostic:** prenorm end relative to routes-ready (serving +0.48 µs).

**4070 plumbing (reduced sm_89 build, correctness venue only).**

- It runs end to end: 120/120 samples parsed, 0 errors.
- The probe's observed launch matches `mhc_pre_big_fuse_with_norm_tilelang_kernel`: grid 6, block 96, 56 registers, 96 B (probe 128 B).
- Its R1 shares (6.6% / 2.4%) and timings mean nothing for the H200:
    - the 4070 has no DeepGEMM, and its multi-wave cuBLAS fallback cannot co-reside;
    - its clocks fell about 2.8× over the rounds.

## 7. Run 37 grading of record 6 (P0) — KILL

**Sources.** Run 37, 1×H200 (driver 595.91.07), pack `/data/tmp/si-gemm-p0.tgz`, SHA256 `572ccd13ac407acd491d948ab6361c2464400f195df522a159a557390e7e7de5`. Executed source: branch `si-gemm/moe-pipeline-p0` at `ba7fb290f` on amd; the harness is `reports/data/p0-moe-pipeline-2026-11-03/harness/` there. The node-built `.so` SHA256 is `7addac46…` (`sass_gate.json`).

- Raw pull, both `PULL_SHA256SUMS` verified: `/data/tmp/si-gemm-run37/`, archived as `/data/tmp/si-gemm-run37.tgz`, SHA256 `e110226aeec71af871e78ac853d4257ee02703f109b5a120fa957cd90bb1afb7` (99 MB, not committed).
- Retained here: [reports/data/run37-p0-2026-11-02/](../../reports/data/run37-p0-2026-11-02/) — `result.json`, the correctness rows, resources, the node SASS gate, every sample's readings, and the stamp analyses.
- All times are µs; MEASURED unless marked.

**Verdict: KILL.** Three frozen KILL conditions hold independently.

| Rule | Frozen | MEASURED run 37 | Grade |
| --- | --- | --- | --- |
| Resource gate | 152 regs, LOCAL 0, ≤ 230,400 B, 1 CTA/SM, ≥ 5,376 regs / 1 KB left | 152 / 0 / 215,040 + 2,048 / 1 / 7,168 regs, 15,360 B left; CUPTI launch args match | PASS |
| SASS gate | REG 152, no LDGSTS, inner HMMA loops ≤ 181 | 152, 0, loops 144 / 153 on the node build | PASS |
| Correctness, ruled gate | concat ≤ min(0.01, 1.10 × A0); each layer ≤ A0 + 1e-4 | concat A1 1.382e-4 vs bound 6.92e-5 (A0 6.29e-5); layer 0: 1.258e-4 vs 1.051e-4; layer 30: 3.253e-4 vs 1.434e-4 | **KILL** |
| Replays | bitwise, finite | 62 launches per layer (3 policies × 3 + 3 unstamped + 50 burst) bitwise and finite; graph outputs equal across arms, vs eager, in all 20 rounds | PASS |
| X, P0 band | [41.0, 51.4] | A1 139.0 (A1-noS 138.8, A1-probe 139.8, A1-static 133.9, A1-ahead2 139.5) | MISS, 2.7× L |
| Paired saving | ≥ 4.4 /layer, A1 < A0 in 20/20 | A0 − A1 = −75.2 per layer; A1 slower in 20/20 | **KILL** |
| R1 (1), probe co-residency | ≥ 95% of layers | 0/800 | **KILL** |
| R1 (2), big_fuse ends before the kernel | ≥ 95% | 800/800, trivially: `S` finishes before routes-ready (see below) | PASS, not informative |

**Speed: the consumer is latency-bound, not DRAM-bound.** Stamps, A1, 20 rounds × layers 1–39: 1,347,840 W13 claims, 655,200 two-block W2, 187,200 single-block W2. That is exactly the claim list.

| Claim class | K groups per consumer warp | Consume, full barrier → end, median |
| --- | ---: | ---: |
| W13 (640 K, gate + up) | 5 | 4.77 |
| W2, two blocks | 4.5 | 5.31 |
| W2, one block (tail) | 2.25 | 2.82 |

- The wait between claims (full barrier) is median 0.42, and the act-load wait is median 0. Data is in shared memory before the consumers want it.
- A fit on the three class medians (MODEL on MEASURED) gives **≈ 1.05 per claim fixed + ≈ 0.83 per K group per warp**. A1-noS and A1-static agree within 0.15.
    - The fixed term is the epilogue: three consumer `bar.sync`s, the smem warp reduction, fp32 partial stores to `part13` / `ybuf`, `__threadfence` and the acq_rel counter atomic on thread 0.
    - 0.83 µs is ≈ 1,640 cycles at 1.98 GHz for a 144-instruction loop body with 8 HMMA, ≈ 0.09 instructions per cycle per warp. That is a dependent chain (LDS → e8m0/MXFP4 dequant → HMMA into one accumulator set) with 2 consumer warps per scheduler to hide it.
- Today's `w13_ring` runs about the same per-warp rate: 0.943 µs per expert over 2,112 warps is ≈ 0.69 per K group per warp (MODEL from run 29a's slope). But it has 16 warps per SM, against the pipeline's 8 consumer warps.
- So record 6's L band, which assumed streaming at the ring's bandwidth plus "issue 3", undercounted by about 3.5× in consume time per claim.
    - Per CTA: Σ consume + waits ≈ 110 of the 136 span.
    - The rest: end skew 17.3 (frozen ≤ 3), x_ready at 4.6 after the first start, h-wait 11.9% of consumer time (frozen ≤ 5%).
- Not separated without NCU: smem bank conflicts on the x/h fragment loads, versus pure dependency latency. `smsp__average_warp_latency_issue_stalled_*` and `l1tex__data_bank_conflicts_pipe_lsu_mem_shared` on a Vast VM would split them. No NCU was run.

**R1: our CTA cannot start on an SM that holds the probe or big_fuse.** `analysis/probe_check.r05.txt`.

- On H200 the prenorm GEMM ends 1.2 before routes-ready (serving: +0.48). So the probe, or big_fuse, starts about 1 µs **before** the MoE kernel, the opposite of the order the design assumed.
- On each of the probe's 6 SMs, our CTA starts within 0.1 of the probe's end, in every layer checked: 11.9 late with the 12 µs probe.
- With the real big_fuse (4.4 on H200, not run 27's 12), the same 6 CTAs start a median 3.4 late (`analysis/late.txt`). A1-noS has none late.
- Registers and shared memory fit by arithmetic: 58,368 + 5,376 ≤ 65,536, and 219,264 ≤ 233,472. So the arithmetic R1 proof was necessary, not sufficient.
- Hypothesis, not tested: the carveout mismatch seen on the 4070 on 10-30. An SM holding a default-carveout CTA (tilelang big_fuse, the probe) cannot take a MaxShared-carveout CTA until it drains.
- Cost here: X(A1) − X(A1-noS) = +0.27, because big_fuse is short and the kernel is slow. In a fast kernel it would be a per-layer start delay on 6 SMs.

**Correctness.**

- Layers 0 and 30 fail with 46 and 159 of 30,720 outputs differing from the oracle, against A0's 1 and 6. The other six layers are within the guard.
- Hypothesis: the full build's 640-K partial order flips rare bf16 roundings of gate_up or h, which W2 spreads over a token's 5,120 outputs. The bitwise evidence rules out a race.
- The 4070's reduced build (320-K claims) had 3 on layer 0. The H200's A0 (node ring defaults 8/7 stages) is about 2.4× more accurate than the 4070's (5/5). So the M2 margin did not transfer, as record 6 required ("4070 correctness only").

**Fixture** (ruling (b): the addendum headed "2026-11-03", committed 2026-11-02 before any H200 data).

- Pilots tuned the spin to 6,018 ns. The graded-arm median was 9.12, but A0 sat at 12.9 there and 12.3–13.0 in all 20 rounds. The A1 arms were 8.4–9.2.
- A0's fork-time shared Humming W13 slows the main-stream stand-in path by about 3.7. One spin cannot hold both, so A0's paired reading is fixture-INVALID.
- That does not change the speed KILL: X(A1) alone is 2.7× the band's L and 2.2× A0's 63.8. A0's X is also outside 70.9 ± 10%, so the harness-only flag applies.
- The prenorm started before the MoE work in 800/800 layers of every `S` arm.

**Other readings.**

- A1-static − A1 = −5.1 per layer, below −1.0 in 20/20 rounds: the decision rule's static branch, moot after KILL.
- Claim-ahead 2: +0.42, 20/20 positive.
- M1 addendum: x_ready 4.6 after the first CTA start, and the first W13 claim's x wait 2.27, inside the frozen [0, +3.4] delta.
- 132 SM ids. Clocks after the run: 1,980 MHz SM, no throttle reasons.

**Pack lessons.**

1. The vLLM image has no `nvdisasm`, so `cuobjdump --dump-sass` exits 1. Try 1 was INVALID at the build; the coordinator installed cuda-nvdisasm-13-0 on the node. Packs must check for or install it, and the dry run must use the node's tools, not the build host's.
2. A rerun refuses an existing work dir. Use a fresh work dir per attempt.
3. A single router-proxy spin cannot calibrate arms with different fork-time side work. Calibrate per arm, or gate the gap on A1 arms only.

**Before any P0-v2** (coordinator review; nothing is built). A new frozen record and the user's go are required. It must answer:

- the consumer rate: more consumer warps or ILP per warp, and an amortized epilogue;
- R1 by measurement, the carveout of every co-runner;
- bounded spins (`pipeline.cu` act-loader and finisher waits), with a globaltimer bound, a diagnostic record and a trap in gate builds;
- which serving kernels can be co-resident with static x staging (CTAs 0–31) and A1-static, and confirmed full residency;
- an L2 evict_first hint on the weight bulk loads.

**Not claimed.** No e2e or tok/s measurement. The −722 / −1167 µs/step DAG band is withdrawn for this design as built.
