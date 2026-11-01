# Route replay r2: result and serving-vs-harness decomposition (si-moe, 2026-11-01, no GPU)

The CLAIMS file `/data/tmp/si-moe-route-replay/CLAIMS.md` (bundle SHA256SUMS `2e0ed2a6…`) stays frozen and unchanged. This file records the result against it.

## 1. Result against the frozen CLAIMS (MEASURED, run 27, 1×H200)

Source: `/data/tmp/run27/pull/final/out/out/route-replay-r2/{result.json,replay.log}`.

| | Value |
| --- | --- |
| Synthetic 36:21, median of 10 block medians | 71.00 µs/layer; control ok (run 23: 71.07 / 71.01) |
| Recorded run-26 routes (D̄ 22.48) | 73.63 µs/layer |
| Recorded − synthetic | +2.53 ± 0.32 µs/layer |
| G = 40 × (77.826 − R) | **170.5 µs/step, 95% CI [157.4, 183.5]** |
| CLAIMS interval [70, 270] | consistent |
| Verdict by the frozen rule | **INCONCLUSIVE** (the CI straddles 170) |

The verdict stays INCONCLUSIVE. Section 2 below is post-hoc analysis, not a pre-registered test, so it does not change that verdict.

## 2. What the 4.2 µs/layer (S − R) is made of

Inputs, all nsys `--cuda-graph-trace=node` traces read with `-I`:
- serving run 24: `/data/tmp/si-moe-run24-raw-8y77x3oz/sbdn.sqlite`, graph 3086, 60 launches × 4 ranks. This is the source of S;
- serving run 27: `/data/tmp/run27/topo-offline/capture.sqlite`, graph 3086, 27 launches × 4 ranks, AL 3.02, 66-token request;
- harness run 23: `/data/tmp/run23/pull/out/out/earlyh/n0.sqlite`, graph 2, mode 0, `--shared`, synthetic 36:21, 10 replays.

Scripts are in this directory:
- `moe_overlap.py` / `moe_overlap_phase.py`: the run-24 full-name priority rule split by co-runner and by phase;
- `moe_chain.py`: per-layer chain deltas;
- `ring_overlap.py`: per-kernel co-runners.

Outputs are `overlap-*.json`, `chain-*.json`, `harness.json` and `serving27.json`.

**(a) S is occupancy and includes work done before the routes exist (MEASURED, run 24 dev 0).**

S = 77.826 µs/layer splits by phase as:
- **7.876 µs before the routes are ready**, i.e. between the previous join add and the `_dsv4_topk_kernel` end. This is mostly the shared-expert humming. It starts after the hc_prenorm GEMM and runs alongside the router GEMM and top-k. The priority rule credits it to MoE because MoE ranks above routers and AR+mHC.
- **69.949 µs from routes ready to the join add end.**

The same split by co-runner: 58.165 µs MoE alone, plus 19.66 µs co-running with mHC-pre / hc_prenorm / router kernels.

Run 27 gives the same picture: 7.811 + 70.846.

**(b) The chain from routes ready to the join, matched kernel by kernel (MEASURED medians, µs/layer).**

| Segment (end − previous end) | serving run 24, 4 ranks | serving run 27, 4 ranks | harness run 23 (D=21) |
| --- | --- | --- | --- |
| launch gap: routes ready → w13_ring start | 0.61 | 0.61 | 1.95 |
| w13_ring end − routes ready | 40.53–40.78 | 41.23–41.47 | 40.77 |
| w13_act | 6.40–6.43 | 6.43–6.53 | 7.15 |
| w2_ring | 15.55–15.71 | 16.06–16.16 | 14.61 |
| w2_sum | 4.48–4.51 | 4.48–4.51 | 4.51 |
| join add | 1.92–1.95 | 1.89–1.92 | 1.66 |
| **routes ready → add end** | **69.60–69.79** | **70.74–71.06** | **69.06** |

- The harness under node tracing spans 72.06 µs/layer (median of 10 launches). Under events it is 71.07, so the trace adds about 1 µs/layer.
- So 3.0 µs/layer of the harness R is outside this chain: the route-write adds, plus the 1.95 µs launch gap that serving avoids by starting w13_ring 0.61 µs after top-k through PDL.
- Run 27's chain credits agree with this column: w13_ring 1650.3/39.9 = 41.4, w2_ring 16.4, w13_act 7.1, w2_sum 4.5. That is the same chain.

**(c) Matched at the same routes (MODEL).**

The harness chain on recorded routes is 69.06 + 2.53 = 71.59 µs/layer. This assumes the whole recorded − synthetic increase lands in the ring chain and that the trace adds the same in both arms.

Serving run 24 chain: 69.68. Then:
- G_chain = 40 × (69.68 − 71.59) = **−76 µs/step**: serving is not slower.
- Worst case, if run 24's own routes had D = 21 (run 24 D is unknown; run 26 measured 22.48): 40 × (69.68 − 69.06) = **+25 µs/step**.

Reconciliation, exact by construction: S − R_rec = 4.20 = 7.88 (S credits pre-routes shared-expert time) − 1.91 (serving chain shorter than harness chain at recorded routes, MODEL) − 1.77 (harness R outside its chain, mixed event/trace sources).

## 3. The three candidates

- **Cross-rank wait inside the ring: no.**
  - The ring kernels have no cross-rank synchronisation (stream.cu has no peer/Lamport flags).
  - The serving ring segments are within about 1.5 µs/layer of the D=21 harness. That is less than the measured D effect (+2.53 µs/layer at D̄ 22.48).
  - The critical path credits in CRITICAL-PATH.md include cross-rank waits in general, but those sit in back_half and the AR kernels, not here.
- **L2 state from attention: not visible.**
  - The serving w13_ring duration is 39.9–40.2 µs (run 24) against 38.82 harness at D=21.
  - D-matched, the harness would be about 40.4 µs (MODEL: the replay slope split by weight bytes, w13 ≈ 1.05 µs per distinct expert × 1.48), so there is no excess.
- **PDL overlap with the attention tail: helps serving.**
  - No MoE time is hidden under attention or the indexer (that row is 0 in `overlap-run24.json`).
  - PDL shortens the routes → w13_ring gap from 1.95 to 0.61 µs.
  - The mHC-pre big-fuse kernel co-runs with w13_ring for 13.3 µs/call (run 27) and and the shared act_and_mul runs 11.2 µs (run 24) / 10.4 µs (run 27) against 4.48 in the harness (MEASURED dev-0 medians). Both are off the chain: in the inspected run-27 layer the shared path ends 34 µs before w2_sum (one-layer sample).

## 4. Named change that recovers ≥170 µs/step?

**None.**
- 170 µs/step needs at least 4.25 µs/layer off the routes→join chain.
- The chain is at or below the harness for the same work (−76 µs/step MODEL, +25 worst case).
- The 7.88 µs/layer pre-routes term is shared-expert work that overlaps the router chain. Removing it from S would not shorten the chain.

The row stays INCONCLUSIVE, with no build.

The decomposition says the INCONCLUSIVE reading comes from mismatched accounting (occupancy S versus full-graph R), not from a serving slowdown.

- If a future gap test is needed, compare **routes-ready → join** in both traces, not S against R.
- For the optimization-log row, tok/s per user p50: not run e2e; defaults 431.6 (run 27).

## Not established

- Run 24's own route unions (its D̄ is unknown).
- Whether the trace inflation is equal in the serving and harness arms.
- Any end-to-end effect.
- Every serving number here is node-traced, and run 27 is a single short-context request.
