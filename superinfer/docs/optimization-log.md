# Optimization log

DeepSeek-V4.1-Flash on vLLM v0.32.0, 4xH200 TP4, DSpark k=5, batch 1.

This is a log of every lever that was built, measured or sized, filed under the three parts of
[optimization-rules.md](optimization-rules.md) §1: verification, drafting and acceptance.
Numbers are MEASURED (run and source), MODEL (formula) or EXTERNAL, following
[verification-protocol.md](verification-protocol.md).

PR numbers:

- `#4xx`: the earlier cklxx/superinfer PRs.
- `amd #N`: metalopscloud/superinfer, where PRs have gone since 2026-10-31.

Runs are rented nodes: run 10 = 2026-10-29, run 24 = 2026-11-01.

**How to add an entry.** Add a row when a lever is measured, sized or closed. Never delete a row; supersede it with a new one. Every row records the achieved tok/s per user (p50, synthetic gate unless the load is named): the lever's own end-to-end result when it was measured end to end, otherwise the defaults' tok/s on that date with its run, marked "not run e2e". A row never claims a tok/s change it did not measure. The status values are:

- **default:** on in today's defaults.
- **opt-in:** merged behind a flag.
- **parked:** built, no gain; branch kept.
- **closed:** measured loss, or its premise is falsified.
- **sized:** MODEL bound below 2% (about 170 µs per step), not built.
- **open:** being measured.

## Current state (MEASURED)

| Load | tok/s per user, p50 | Source |
| --- | --- | --- |
| Synthetic gate (cc-traces, agentx conc1, synthetic AL 3.51), stock vLLM | 315.2 | run 10 baseline |
| Synthetic gate, today's defaults | 431.0 / 430.0 / 431.6 (avg 417.7, AL 3.51) | runs 23 / 24 / 27 |
| Synthetic gate, defaults with layer-20 decode top-k on (amd #29) | 431.6 (avg 418.6, AL 3.51) | run 28 |
| Real agent trace (SWE-smith prefixes, 862 requests), defaults | 458.7 / 457.7 / 454.2 / 464.2 (AL 3.86) | run 23 / run 24 (two arms) / run 29 |
| Real sampling on cc-traces, defaults | 381.7 (AL 3.48) | run 21 |
| SGLang nightly, same node, paired | 225.0 vs our 383.9 | run 22 |

Accuracy at defaults:

- gsm8k 0.980;
- long-context retrieval 0.9974, including 0.990 at 300K tokens.

Both are from runs 23 and 24. Step time (run 24 graph trace, MEASURED): p50 8196.1 µs.

- The verify graph is 7086.1 µs (86%).
- The draft graph, which includes the draft-prep work, is 1077.3 µs.
- Outside both graphs: 22.3 µs (node trace).

Verify rows in µs per step (node trace, rows sum to the 7154.4 span):

- MoE ring + shared expert: 2700.6
- regular attention: 1800.4
- exposed dense: 745.0
- indexer kernels: 602.7
- indexer-layer attention: 323.7
- all-reduce + mHC: 380.3
- idle in graph: 208.8
- router: 184.1
- glue: 162.5

## Verification (target forward)

| Date | Lever | PR | Result | tok/s per user, p50 | Status |
| --- | --- | --- | --- | --- | --- |
| 10-29 | Attention back half in one launch | #448, #435, #451 | 315.2 → 359.1 tok/s (+13.9%), run 10 | 359.1 (run 10) | default |
| 10-29 | Attention front half v1 / v2 | #462 | 360.2 / 365.4 tok/s, run 10 | 360.2 / 365.4 (run 10) | default |
| 10-29 | MoE dock: expert GEMM reads Humming's layout in place | #460 | 365.4 → 391.3 tok/s, run 11 | 391.3 (run 11) | default |
| 10-29 | Fused all-reduce + mHC at layer boundaries | #464, #485 | 391.3 → 401.6 tok/s (+2.6%), run 12; default since #485 (413.2, run 15) | 401.6 (run 12); 413.2 as default (run 15) | default |
| 10-30 | Ring expert kernel | #481 | 415.1 tok/s, run 12 | 415.1 (run 12) | default |
| 10-31 | mHC coefficients computed inside the attention launch | #497, #498, #500 | +1.90% p50 paired, run 19; default 429.85 | +1.90% paired; defaults 429.85 (run 19) | default |
| 11-01 | Layer-20 decode top-k with `top_k_per_row_decode` | amd #8, #29 | per-request median +1.7% / +1.9% (run 23), +0.8% / +1.7% (run 24, two ABBA pairs); time per draft −1.0 to −1.5% in all four vs base-to-base noise 0.3%; 300K gate PASS | per-request +0.8 to +1.9% paired on the real trace (runs 23 / 24); synthetic gate unpaired 431.6 with it (run 28) vs 431.6 without (run 27): no measurable change, avg 418.6 vs 417.7; run 29 paired real trace, 862 requests: per-request median 1.0045 (p25 0.9215, p75 1.0894), p50 464.2 vs 463.0, wall per draft 7.923 vs 8.002 ms (−79 µs, −1.0%), AL 3.863 vs 3.866 | default (amd #29) |
| 10-30 | In-launch indexer for the candidate layers | #463, #478, amd #6, #7 | 401.2 vs 401.6, flat, run 12 | 401.2 vs 401.6 (run 12) | parked |
| 11-01 | GPU-side short/long pick for the indexer launch | amd #14 | run 23: capture crash; run 24 (fixed): +0.8% time per draft, ratio 0.982 | 425.4 vs base 430.0 (run 24) | parked |
| 10-29 | Fused router v1 / v2 | — | v1 slower than stock (7.1 vs 6.1 µs at 1 row); v2 ≈ stock e2e | not run e2e; defaults 391.3 (run 11) | parked |
| 10-30 | Cooperative router | — | 11.5 vs 9.85 µs, run 18 | not run e2e; defaults 413.93 (run 17) | closed |
| 10-29 | Router-gate prefetch during attention | — | net loss; gate cold 4.31 vs warm 3.69 µs, run 11 | not run e2e; defaults 391.3 (run 11) | closed |
| 10-30 | Expert kernel: start right after top-k / x-first / dynamic ring | — | measured losses, runs 12–18 | not run e2e; defaults 401.6–413.93 (runs 12–17) | closed |
| 10-30 | Fused whole-MoE-layer kernel | — | no-go, run 18 | not run e2e; defaults 413.93 (run 17) | closed |
| 10-30 | Shared expert after W13 | — | 75.0 vs 70.8 µs per layer, run 20 | not run e2e; defaults 429.85 (run 19) | closed |
| 10-30 | Shared expert on its own SMs (SM partition) | — | 70.7–72.8 µs per layer, no gain, run 19 | not run e2e; defaults 429.85 (run 19) | closed |
| 10-30 | Shared-expert FP8 kernel | — | 16.8 µs alone > 9.85 µs router window | not run e2e; defaults 413.2–429.85 (runs 15–19) | closed |
| 10-30 | Persistent pipeline (resident expert ring) | — | +23.6 µs per layer, run 19 | not run e2e; defaults 429.85 (run 19) | closed |
| 10-31 | Early W2 start in the ring chain | — | −16.3 µs per layer, run 23 (`kernels/moe_gemm/CLAIMS.md` §1) | not run e2e; defaults 431.0 (run 23) | closed |
| 10-30 | Indexer side-stream split | — | 149 vs 121 µs, H200 job 22 | not run e2e; defaults 413.2–429.85 (runs 15–19) | closed |
| 10-30 | Dense rewrite of indexer stage 2 | — | 76 µs vs 26 µs target at 150K, job 23 | not run e2e; defaults 413.2–429.85 (runs 15–19) | parked |
| 11-01 | Attention weight-issue reordering (rows B+C+D) | amd #23 | B+C+D −0.96 / −1.60 µs but wo_b stage +1.28 / +2.18; launch span +0.0–0.5 µs (run 24, 4 ranks); the launch is a serial chain, not weight-bound | not run e2e; defaults 430.0 (run 24) | closed |
| 11-01 | Regular attention, verify-headroom row | — | 1758.5 µs, 0.72 logical TB/s, 5.6x bytes floor; nothing faster demonstrated; falsifier: a shorter serial chain in a complete layer | not run e2e; defaults 430.0 (run 24) | open (prototype-only) |
| 11-01 | Indexer layers, verify-headroom row | — | 1324.8 µs, 4.6–9.7x bytes floor (context-inclusive MODEL) | not run e2e; defaults 430.0 (run 24) | open (prototype-only) |
| 11-01 | Indexer: reuse and V4.1 alignment audit | — | Cross-layer reuse matches the reference: 30 layers reuse the previous top-512; C1i alias layer 20's KV and index K; candidates built once per step. Set semantics match; vLLM is more precise (fp32 scores, FP8 index) than upstream FP4/bf16, so near-ties can differ. `/data/tmp/si-briefs/vllm/indexer-v41-alignment.md` | not run e2e; defaults 430.0 (run 24) | done |
| 11-01 | C1i scoring candidates only, instead of all L then mask | amd #24 | run 25 H200: candidate-only kernel flat ~67 µs vs today's chain 53 / 60 / 69 / 94 µs at 70K / 100K / 161K / 360K; step-weighted saving 4.4 µs/layer = 17.6 µs/step vs 180 MODEL (MEASURED) | not run e2e; defaults 430.0 (run 24) | closed |
| 11-01 | Index logits reading K once per row (6×) | — | logits 290.5 µs/step; if DRAM bytes are 6× logical, a next_n split saves ≤194 µs (MODEL); run 25 Nsight Compute checks the bytes | not run e2e; defaults 430.0 (run 24) | open (prototype-only); run 25 Nsight Compute blocked (no counter permission on Vast) |
| 11-01 | Indexer key length per layer (in-graph probe) | — | Run 26 length phase, 1473 six-row steps, one conversation in the >256K band: layers 20–36 p50 338,454 keys, layers 2/8/14 p50 169,227 (already halved). 17 request segments give L = ISL + generated within 8 tokens, so step tables built from ISL/OSL hold: synthetic p50 161K / mean 190K, real trace p50 76K / mean 82K (MODEL). `reports/data/indexer-key-lengths-2026-11-01/` | not run e2e; defaults 430.0 (run 24) | done |
| 11-01 | Index logits reading K once per row, re-scored at measured L (supersedes the 6× row above) | — | Run 24 logits per layer: 23.5–24.3 µs at ~175K keys (ratio 2), 43.4–44.0 µs at ~350K (ratio 1), so 4.40 µs + 0.112 µs per 1K keys (MODEL). Six K reads would need 7.31 TB/s, above the 4.8 TB/s peak, so DRAM reads are ≤ 3.88×. Reading K once at the 4.04 TB/s floor saves ≤ 90 µs/step at the synthetic step mean and ≤ 39 µs on the real trace (MODEL) | not run e2e; defaults 430.0 (run 24) | sized (STOP) |
| 11-02 | Regular attention launch, stage shares at serving shapes (CLAIMS record 4) | — | Run 29a harness, read flush, mHC on, 6 points. Front half 17.7–18.9 µs (36–39% of the 48.4–50.2 µs marked span), MLA 12.3–14.1, combine 4.6–4.9, wo_a 5.6–5.9, wo_b 6.9–7.2. Context 32K → 340K adds ≤ 1.0 µs. Unmarked graph launch 54.7–55.8 µs; the 5.0–7.1 µs gap is the launch edge. A shorter chain must cut the front half (bar: 5.3 µs a launch). `reports/data/attn-stages-run29a-2026-11-02/` | not run e2e; defaults 431.6 (run 28) | done |
| 11-02 | Decode index logits and top 512 against key length (CLAIMS record 5; replaces the two-point fit) | — | Run 29a harness, read flush. Logits 8.75 µs + 0.100 µs per 1K keys (32-key pages), 8.19 µs + 0.111 µs per 1K keys (64-key pages); top-k 9.4 → 27.7 µs over 8K → 400K. Gap (d) bound with these lines: 86.6 µs/step (MODEL), still STOP | not run e2e; defaults 431.6 (run 28) | done |
| 11-02 | Attention launch: early K gather (G1 + T1 + I1) | — | MODEL [187, 357] µs/step ([5.5, 10.5] µs a launch × 34.0 µs/step per µs, 35 front launches); CLAIMS record 6 frozen before the H200 slice. Run 24 serving per-CTA marks: the MLA K gather starts after the front (16.9 µs) and lands at 26.6, while Q is ready at 18.43, so the gather/front coupling is the lever. The front-stage PROTOTYPE-ONLY and MLA STOP verdicts in si-gemm's run 29a what-ifs removed whole stages; they did not price this coupling. `/data/tmp/si-briefs/vllm/attn-front-design.md` | not run e2e; defaults 431.6 (run 28) | prototype |
| 11-01 | C1i candidate flags rebuilt per layer; index projection fusions | — | ≤28 µs and ≤16–24 µs per step (MODEL) | not run e2e; defaults 430.0 (run 24) | sized |
| 11-01 | Rank skew at all-reduce / mHC boundaries | — | entry spread summed over 88 boundaries: 304 µs/step (MEASURED, run 24); not proven wait. Run 25 H200 stamp check: injected 5 / 20 µs read back as 7.0 / 22.0 µs, overhead −0.18 µs/boundary, but GPU clocks drift 0.6–3.4 ppm, so offsets must be fitted per 20 ms window (CPU-validated fix, amd #25 branch); serving wait still unmeasured | not run e2e; defaults 430.0 (run 24) | open |
| 11-01 | Boundary wait at the Lamport mHC collector (in-kernel poll stamps) | amd #25 | Run 26, probes-on graph: poll wait 207.8 µs/step, CI [204.4, 211.2], record 1 [150, 330] held; floor 57.9 + excess 150.0; excess is per-rank segment jitter (~3% of each segment, late rank near-uniform), systematic imbalance 18.6. Named changes bound ≤ 76.5 µs/step; jitter has no named change. `superinfer/kernels/boundary_wait/CLAIMS.md` | not run e2e; defaults 430.0 (run 24) | sized (STOP) |
| 11-01 | Post-forward graph for temperature ≠ 0/1 requests (temperature as a graph input) | — | such requests fall back every decode step (post_forward.py:954, :529); our pinned load and V4.1 defaults run at 1.0, so benchmarks are unaffected; a 0.6 client loses 1.7–2.4% at fixed AL (MODEL from run 17 pair +2.43%, run 15 −1.7% step); AL at 0.6 unmeasured. `/data/tmp/si-briefs/vllm/temperature-post-forward.md` | not run e2e; defaults 430.0 (run 24) | sized |
| 11-01 | MoE distinct experts per verify step (MRV2 route probe) | — | Run 26, 561 steps, 4 ranks identical (MEASURED, probes on): D per layer mean 22.48 (p10/p50/p90 17/22/28), ΣD over 40 layers mean 899; with run 24 timings, 1.49 TB/s logical, 2.7× bytes floor (MODEL): MoE row is PROTOTYPE-ONLY. `/data/tmp/si-briefs/vllm/verify-headroom.md` §4 | not run e2e; defaults 430.0 (run 24) | done |
| 11-01 | MoE serving vs harness at matched D (route replay) | — | serving 77.8 vs harness 71.1 µs/layer; gap 70–270 µs/step (MODEL); falsifier slice /data/tmp/si-moe-route-replay (1 GPU, ≤10 min) queued | not run e2e; defaults 430.0 (run 24) | open |
| 11-01 | MoE serving vs harness at matched D, measured (route replay on recorded run-26 routes) | — | Run 27 H200 harness, 40 layers, full graph: synthetic 36:21 71.00, recorded routes (D 22.48) 73.63 µs/layer (MEASURED); G = 40 × (77.83 serving − 73.63) = 170.5 µs/step, 95% CI [157.4, 183.5]: INCONCLUSIVE at the 170 bar (CLAIMS [70, 270] held); no named change yet | not run e2e; defaults 431.6 (run 27) | open |
| 11-01 | MoE serving-vs-harness gap decomposed (supersedes the route-replay INCONCLUSIVE row) | — | The 77.8 µs serving figure counts 7.8 µs/layer of shared-expert work before routes are ready; routes-ready → join is 69.6–71.1 serving vs 71.6 harness at the same routes (MEASURED traces runs 23/24/27); matched-chain gap −76 to +25 µs/step (MODEL); no cross-rank wait in the ring, no L2 excess, PDL helps serving. The gap is accounting, not a slower MoE; no named change. `/data/tmp/si-moe-gap-analysis/ROUTE-REPLAY-R2-RESULT.md` | not run e2e; defaults 431.6 (run 27) | closed |
| 11-01 | Critical path from captured graph topology | — | runs 25/26: no data. Roles classified correctly; the CUPTI node-id join fails because torch's and nsys's libcupti are both mapped | not run e2e; defaults 430.0 (run 24) | open |
| 11-01 | Critical path from captured graph topology, run 27 | — | nsys node trace (MEASURED, 104 launches per rank): step 7.90 ms; target span 6788 µs, chain 626 of 878 nodes, 2.74 ms off-chain busy hidden; chain credit back_half 2038 (30.0%), w13_ring 1650 (24.3%), w2_ring 654 (9.6%), cutlass 376, humming 341, w13_act 285, top-k 216, w2_sum 181 µs; no slack claim (PDL release and events untraced). `/data/tmp/run27/topo-offline/CRITICAL-PATH.md` | not run e2e; defaults 431.6 (run 27) | done |
| 11-01 | Padding rows enlarging the ring's expert union | — | none at batch 1: FULL graphs are captured at multiples of 6 (8/8 graphs); run 24 trace shows 6-row grids in all 40 layers | not run e2e; defaults 430.0 (run 24) | closed |
| 10-31 | Shared-expert add folded into W2 | — | MODEL 1.1% | not run e2e; defaults 431.0 (run 23) | sized |
| 10-31 | Router weight prefetch (revisited) | — | MODEL 0.29% | not run e2e; defaults 431.0 (run 23) | sized |
| 11-01 | Verify headroom table, per kernel type | — | run 24, all 4 ranks: MoE 3113, regular attention 1758, indexer layers 1325, boundaries 501, kernel-free 221, router 103, Engram 95 µs; no CONTINUE row; `/data/tmp/si-briefs/vllm/verify-headroom.md` | not run e2e; defaults 430.0 (run 24) | done |
| 11-01 | DAG what-if simulator (run 27 verify + post-forward graphs) | amd #33 | replays the node trace through the captured topology, collectives synced across ranks; identity exact; out-of-sample spans within 19.1 µs (run 27 per launch) and 17.4 µs (run 24 on run 27 topology) vs chain-linear 89–90 µs. MODEL step deltas: −170 µs needs back_half 7.7%, w13_ring 10.7%, w2_ring 26.4%, humming 44.5%; routed MoE path capped at −1024.6 µs/step by the shared-expert branch. `superinfer/bench/dag_sim/` | not run e2e; defaults 431.6 (run 27) | done |
| 11-02 | Regular attention launch, front-half stage (DAG what-if on run 29a stages) | amd #35 | Bar 5.00 µs a launch (34.0 µs/step per µs on 32 regular verify + 3 draft launches; 4.05 µs if the 8 indexer-layer launches share it). Front 18.94 / 18.43 µs (32K / 136K), cut needed 26–27%; about 1.0 TB/s and 3.9× its bytes floor (MODEL 19.4 MB); nothing faster demonstrated; the chunked F1 MODEL −4.5 µs a launch gives −153 µs/step (−189 if all 43). `superinfer/bench/dag_sim/run29a_whatif.txt` | not run e2e; defaults 431.6 (run 28) | open (prototype-only) |
| 11-02 | Regular attention launch, MLA / combine / wo_a / wo_b stages (DAG what-if on run 29a stages) | amd #35 | Each stage removed: MLA −418 / −470, combine −165 / −157, wo_a −191 / −200, wo_b −235 / −244 µs/step (MODEL). MLA gap to demonstrated 2.3 µs × 34 = 78 (serving lands the gather by Q-ready, LATENCY.md §5 row C); combine under 170 even removed; wo_a / wo_b at the DRAM floor 118 / 147, prefetch and issue order closed | not run e2e; defaults 431.6 (run 28) | sized |
| 11-02 | w13_ring fixed cost (run 29a recorded-route fit intercept) | amd #35 | Fit 21.53 µs + 0.943 µs per expert (3.32 TB/s marginal, 82% of 4.04); at D̄ 22.48 w13_ring is 42.73 µs vs a 17.44 µs bytes floor (41% of 4.04, 2.45×). DAG: fixed cost −25% −206, −50% −382, removed −711 µs/step (shared-expert cap); 170 needs −4.4 µs a layer. Not yet attributed; stamps pack at D = 1/2/4 queued | not run e2e; defaults 431.6 (run 28) | open (prototype-only) |
| 11-02 | w2_ring per expert at w13_ring's rate; one fewer distinct expert per layer | amd #35 | w2_ring 0.653 → 0.472 µs per expert (−4.08 µs a layer): −159 µs/step; D −1 a layer: −64 µs/step, 170 needs D̄ −2.7, set by routing, not a kernel (MODEL, DAG) | not run e2e; defaults 431.6 (run 28) | sized |
| 11-02 | w13_ring fixed cost: shared-W13 residency stall | — | MODEL resource incompatibility on the same SM: shared W13 CTA 61,440 regs / 152,576 B smem vs ring CTA 22,528 / 102,960. MEASURED routes ready → Humming end 11.0–11.2 µs harness, 11.9–12.3 serving; Humming end → ring end 28.6–29.5 (runs 18/23 harness, 24/27 serving). MODEL removable 8.2 harness / 10.6 serving; intrinsic fixed 9.7, unexplained remainder 2.6–5.9. N1–N3 MODEL [0, 8.6–10.6] µs/layer; N4–N6 combined [0.6, 4.1] (stop). Pre-H200 gate: shared-minus-alone edge + wave grows ≥ 7 µs at D22, D1 also reported; edge and wave reported separately. Run 29a full-graph control failed; attribution remains a hypothesis. Updates the earlier unattributed row; `kernels/moe_gemm/CLAIMS.md` §2 | not run e2e; defaults 431.6 (run 28) | open |
| 11-02 | N2 small-tile shared W13 (co-reside with two ring CTAs) | — | Runs 32–34 (1×H200) all INVALID/BLOCKED by the frozen ladder. Small Stream-K tiles fail the FP32-oracle accuracy gate: more K slices, BF16 atomic reduce. Stream-K-off tiles pass accuracy but lose: run 34 held-out 20 pairs −13.32 µs per changed layer, CI [−15.13, −11.43], 20/20 negative (MODEL [0, 8.6]). Diagnostic n = 1: W13 77.8 vs 10.1 µs with 18 working CTAs, shared chain on the critical path, ring slowed 4.9 µs, no ring-start gain in this proxy (its baseline W13 finished before routes-ready, unlike serving). STOP the DP form; split-K FP32 form unsized; N1 / fold-v2 next. `reports/data/n2-shared-w13-runs32-34-2026-11-02/` | not run e2e; defaults 464.2 real trace (run 29) | stopped |
| 11-02 | N1 shared-W13 ordering (graph edges only) | — | Serving natural orders (runs 24/27, 13,801 layers): usual Humming 19.9 µs beside the mHC prenorm GEMM; the fast order A (Humming 9.8, routed end −8.1 / −10.9 same-layer) has the prenorm in the same window, so it is a launch-placement outcome edges cannot force. First-freeze N1-A U +10.9 withdrawn. Forceable: F1 ring after shared gate_up ≈ +0.6 µs/layer, F2 + Humming after prenorm ≈ +2.6 (MODEL, below 4.4); N1-B STOP, N1-R already the case. F1 flag built (4070 graph check bitwise, one edge), serving pack sealed, never run. Next: prenorm/Humming placement. `reports/data/n1-order-sizing-2026-11-02/` | not run e2e; defaults 464.2 real trace (run 29) | stopped |
| 11-02 | N1 follow-up: prenorm / Humming placement | — | STOP. Humming (61,440 regs) and the DeepGEMM prenorm (65,280 regs, full 232,448 B smem) each fill the register file, so they cannot co-reside. A's gain is mostly route size: paired w13_ring −10.3 / −11.3 µs and w2_ring −8.0 / −8.5 ≈ 11–13 fewer experts (MODEL); w2_ring does not depend on its shared-W2 overlap. The unconfounded B bounds a Humming-fast change at [0, 3.6] µs/layer (CLAIMS §5 addendum) | not run e2e; defaults 464.2 real trace (run 29) | stopped |
| 11-02 | Shared-W13 family close: N3 fold-v2 and run 31 reconciliation | — | Serving bounds the co-running shared W13's cost at ≤ 3.6 µs/layer (order B: Humming–ring overlap 11.6 → 3.7 µs, routed end −1.3 / −3.6, ring end ~50 in every order), against run 31's harness +9.54. N3 MODEL [−1.25, +2.0] µs/layer: the run 20 full-chain proxy cost of 12.6, scaled by 3.6 / 9.54 to ≈ 4.8, minus ≈ 2.75 µs of shared bytes in the ring; L is fold-v1 (run 19). STOP; reopen only on a serving measurement of the act/W2 co-run ≥ 3.6 µs/layer. **Family closed:** N1, placement, N2 and N3 all STOP (CLAIMS §5 family-close addendum) | not run e2e; defaults 464.2 real trace (run 29) | stopped |
| 11-02 | Indexer layers redesign: (a) split keys over TP4 + exact merge, (b) fused scoring/select, (c) side SMs | — | CPU design, frozen before GPU. Real-trace (gate) MODEL µs/step: (a) gross 74 at p50, net [−95, +16] after 9 merges of [7, 20] µs (+13.7% KV capacity); (b) [42, 114] alone; (c) [−40, +72] on top of (a). None reaches 158 (2%); (a) is [+85, +196] at the run 26 p50 336K. Exact merge = vLLM's DCP stable merge (score desc, id asc), CPU check 16/16; equal to today's top-512 except on threshold ties, where cooperative_topk's tie rule is undefined. `reports/indexer-redesign-2026-11-02.md` | not run e2e; defaults 464.2 real trace (run 29) | parked |
| 11-02 | Indexer (a) TP4 key split: merge micro-bench, run 36 | — | MEASURED 4×H200, max-rank p50 after the floor: symm one-shot full 21.79 µs/layer (exchange 12.51, merge 6.40), NCCL 29.09; layer 20 (6×2560) +33.73; correctness PASS all variants; bench ~18 s. + skew 2.6 = 24.39, above frozen [7, 20]. (a) MODEL net real-trace p50 −154.5, 336K +25.0 µs/step; an idealized 5 µs exchange gives −71 / +108, still below 158. STOP; (c) STOP with it. `reports/indexer-redesign-2026-11-02.md` §run 36 | not run e2e; defaults 464.2 real trace (run 29) | stopped |
| 11-02 | Temperature 0.6 vs 1.0 serving cost (post-forward fallback) | — | MODEL 1.7–2.4% for a 0.6 client; run 29 phase C SKIPPED (30 min left < 31 + 6 needed after phase B), not re-run: our load and V4.1 defaults use 1.0 | not run e2e; defaults 464.2 real trace (run 29) | sized |
| 11-02 | Ring D22 read-flush falsifier, run 30 | — | MEASURED graph no-flush / flush / flush+sync 73.76 / 73.68 / 73.77 µs/layer; paired flush effect −0.05 [−0.50, +0.28] block range. R29F-FLUSH INVALID: 78.36 ± 2.5 did not reproduce. Flush does not explain the run-29a-only offset here; route plans, profiling cadence and runtime context remain unmatched. Earlier slope-validity inference withdrawn; [report and original output logs](../reports/r29f-run30-2026-11-02.md) | not run e2e; defaults 464.2 real trace (run 29) | flush explanation rejected; historical offset open |
| 11-02 | W13 small-D intercept versus graph-context intercept, run 30 | — | MEASURED cold D1/2/4 fit 6.047 + 1.788·D µs, D22 alone 30.944. MODEL on old slope: effective intercept 10.275; 19.270 − 6.047 = 4.228 fit-regime difference + 8.996 unmatched context, not a measured 13.223 µs shared stall. Segment adds 2.251 µs. S1 misses; S7 edge+wave −0.273 at D22 misses, overlap not recorded, no family admission. [Report](../reports/r29f-run30-2026-11-02.md) | not run e2e; defaults 464.2 real trace (run 29) | diagnostic; no gain claim |
| 11-02 | Attention launch: early K gather (G1 + T1 + I1), run 30 result; supersedes prototype row | — | MEASURED record 6 REJECTED: full arm loses 6.912–7.168 µs/verify launch (frozen marked span), 6.768–7.232 unmarked; draft loses 12.544 / 12.592. All equality checks PASS, slot-repair mutant rejected. Non-G1 experimental arms already lose; exact binary/resource cause unisolated. Same-binary G1 increment v3−v2 adds 1.856–2.432 µs verify, 6.352 draft (unmarked). Teardown 0.992–1.184 µs holds MODEL [0.8, 2.2]. No demonstrated residual gain; chunked F1/E1 untested. `reports/data/attn-front-run30-2026-11-02/` | not run e2e; defaults 464.2 real trace (run 29) | closed (STOP) |
| 11-02 | Shared-W13 net-gain sizing after run 31 | — | Sizing only, not S7 pass: Part B MEASURED co-running context +9.5355 µs, edge+wave +9.151, live 20/20; exact stamped-resource contract misses (89 vs frozen 92 regs, both round 96). Rank N2 small-tile co-resident shared W13, N1 finish before routes, N3 templated fold-v2. MODEL signed net [0,8.6]/[0,10.6]/[0,8.6] µs/layer; run27 DAG endpoint savings 314.068/376.603/314.068 µs/step, not 40× or e2e. N2 payload ≤24,480 B plus reserve, ≤20,480 regs; resource-equivalent ≤88-reg ring placement probe required. Freeze complete-layer paired test, runtime/resource and temporal same-SM proof gates in `kernels/moe_gemm/CLAIMS.md` §4. No candidate built. | not run e2e; defaults 464.2 real trace (run 29) | sizing only; L=0 |
| 11-02 | Attention launch rebuilt on FlashAttention-3's warp-specialized pattern (TMA producer + MMA consumer warpgroups, setmaxnreg) | — | MODEL [−6.0, +8.8] µs a launch = [−204, +299] µs/step. Run 30 v0 marks (MEASURED): every stage waits on a grid-wide counter; weights already land early except wo_b (2.5–3.4 µs after z on the last-ending 3-tile CTA); about 64% of the span is latency on grid dependencies. A 384-thread layout needs setmaxnreg to launch (≤ 168 registers vs 177); run 30's larger binary cost +4.1 to +6.0 µs at the same semantics. `/data/tmp/si-briefs/vllm/attn-fa3-ws-design.md`; `reports/data/attn-fa3-design-2026-11-02/` | not run e2e; defaults 464.2 real trace (run 29) | sized (STOP) |
| 11-02 | Attention launch: wo_b weights staged in smem (A), quiet gather window (B), per-warp wo_a activation slices (C) | — | CLAIMS record 7 frozen before GPU: A + B + C MODEL [−0.3, +5.9] µs a launch = [−10, +201] µs/step; bar 5.0. Separate TU per arm, two output mutants, gather sub-stamps (S) to decide whether a gather lever opens. Rides on the next node already up; no rental of its own | not run e2e; defaults 464.2 real trace (run 29) | prototype |
| 11-02 | Attention launch: record 7 result, run 35 (supersedes the prototype row) | — | MEASURED REJECTED: A + B + C −2.160 / −1.120 µs a launch at ratio 2 / ratio 1 136K (CI upper −2.000 / −1.024), A and A + B slower, C +0.24 to +0.70 (held, 8–24 µs/step, below the bar). Equality PASS, mutants rejected. Arm S split of the MLA gather step: gather + convert 6.1–6.2 µs at verify (6.9 draft); insert wait 0.45–0.86; all-Q wait 0.26. No gather lever opens on stamps: lever 3 closed, lever 1 not met, lever 2 waits on NCU DRAM in the gather window. In-kernel attention work closed pending NCU. `reports/data/attn-rec7-run35-2026-11-02/` | not run e2e; defaults 464.2 real trace (run 29) | closed (pending NCU) |
| 11-02 | W13 controlled graph context, run 31 Part B | — | MEASURED paired P 1.7765 / C 9.5355 / T 11.5205 µs at D22/top6; co-running shared arm accounts for 82.77% (about83%) of T, edge+wave +9.151, prologue +3.072; shared live at ring start20/20. Frozen **UNEXPLAINED**: T misses [7,11] despite co-running dominance/residual/opportunity components holding. Last layer, clamped input, SI_STAMPS89 observed vs92 frozen registers (resource mismatch); off-probe producer-order anomalies retained; numerical grading is not unconditional acceptance or removable-time proof. Part A skipped INVALID/BLOCKED, not S7 admission. [Report and full raw evidence](../reports/r31-w13-context-2026-11-02.md) | not run e2e; defaults 464.2 real trace (run 29) | attribution supports separate sizing; frozen total prediction missed |
| 11-03 | MoE layer as one pipelined expert kernel (dynamic claims, per-expert h_ready, finisher warps, shared fold) | — | CPU design, CLAIMS record 6 frozen before build. MODEL kernel X [40.9, 52.0] µs/layer at D22; DAG on run 27 [−722, −1167] µs/step (plan on L); run 18 G3 anchor −430. Requires the shared fold and room for `mhc_pre_big_fuse` (R1: serialized → −66 / −512). P0: 1×H200 with real `S` co-runners and an SM-id co-residency probe. `kernels/moe_gemm/PIPELINE.md` | not run e2e; defaults 464.2 real trace (run 29) | prototype-only |

## Drafting (draft graph and its preparation)

| Date | Lever | PR | Result | tok/s per user, p50 | Status |
| --- | --- | --- | --- | --- | --- |
| 10-30 | Draft-prep CUDA graph (next step's prep inside the post-forward graph) | #475, #496 | 413.93 → 423.98 tok/s (+2.43%), run 17 | 413.93 → 423.98 (run 17) | default |
| 10-29 | DSpark post-forward graph alone | #458, #465 | 315.3 vs 315.2: correct, flat on its own | 315.3 vs 315.2 (run 10) | default (part of draft-prep) |
| 10-31 | Draft-prep fallback fix (unprepared steps) | — | MODEL 0.30–0.37% | not run e2e; defaults 431.0 (run 23) | sized |
| 10-31 | Fused draft boundaries | — | MODEL ≤ 1.15% | not run e2e; defaults 431.0 (run 23) | sized |
| 10-31 | Markov chain in one kernel | — | MODEL ≤ 1.38%; SGLang's version 85.1 → 34.2 µs is about 0.6% (EXTERNAL) | not run e2e; defaults 431.0 (run 23) | sized |
| 11-01 | Draft attention launch 46.9 (run 19) → 51.6 µs (run 24) | — | Run 24 matches the cold-L2 harness for the same work (50.7 in-kernel, run 17); mHC-in-attention adds +0.26 µs; target launches unchanged (54.7 vs 55.0). Run 19 was likely warm-L2 or different draft work; its trace wasn't kept | not run e2e; defaults 430.0 (run 24) | closed (no lever) |
| 11-01 | Draft headroom table | — | No gap to best demonstrated ≥170 µs; heads at 96–99% of 4.04 TB/s; graph 174 also holds target head + rejection (140.6 µs) and next-verify prep (107.8 µs). `/data/tmp/si-briefs/vllm/draft-headroom.md` | not run e2e; defaults 430.0 (run 24) | STOP except Markov loop |
| 11-01 | TP-sharded Markov head with fused Gumbel-argmax | — | Markov loop 239.3 µs (73.9 idle, 5 memsets + 5 memcpys); MODEL bound ~200 µs per step, undemonstrated | not run e2e; defaults 430.0 (run 24) | open (local stage) |
| 11-01 | TP-sharded Markov head, bitwise arm (cuBLAS shard GEMV) | — | Run 25 1×H200 slice: stock 173.8 vs sharded 55.7 µs per loop; saving +98.6 µs net of 19.5 µs exchange (MODEL), CI [98.4, 98.8]; meets record 2 [85, 233] but < 170; ≤ 164 µs even if all serving idle went. `superinfer/kernels/draft_markov/CLAIMS.md` | not run e2e; defaults 430.0 (run 24) | closed |
| 11-01 | Whole step as one CUDA graph | — | outside both graphs only 22.3 µs per step (MEASURED, run 24 node trace), at most 0.3% | not run e2e; defaults 430.0 (run 24) | sized |

## Acceptance (AL)

| Date | Lever | PR | Result | tok/s per user, p50 | Status |
| --- | --- | --- | --- | --- | --- |
| 10-28 | Chain vs tree drafts, k sweep | — | conditional acceptance ~0.7 flat; chain k = 3–4 best, trees never pay | pre-vLLM study; vLLM stock baseline 315.2 (run 10) | closed |
| 10-30 | Adaptive verification | — | about +1 ms per step | not run e2e; defaults 413.2 (run 15) | closed |
| 10-30 | n-gram / prompt-lookup drafts | — | AL −8 to −21% vs DSpark, run 15 replay | not run e2e; defaults 413.2 (run 15) | closed |
| 10-31 | Top-k grid / prefix-match sampling | — | bounded by Σ min(p, q) | not run e2e; defaults 431.0 (run 23) | closed |
| 10-31 | DSpark drafter fine-tune | — | no ready V4.1 trainer; needs AL +0.078 for 2% | not run e2e; defaults 431.0 (run 23) | open (feasibility) |
| 11-01 | Draft-prep graph's effect on AL | — | standard rejection with the graph off: AL 3.9042 vs 3.8621 / 3.8676 with it on (+0.042, about 1.1%; one run each, run 24). The arm disabled the whole post-forward graph, so this isn't isolated to prep; code audit found no stale-input mechanism; gates at defaults pass | real trace 457.7 / 454.2 (run 24 arms) | closed (below 0.078, unattributed) |
| 11-01 | Real-load acceptance profile | — | conditional p = .858 / .822 / .785 / .780 / .769, AL 3.881, run 23 | real trace 458.7 (run 23) | reference |
| 11-01 | Block verification (`rejection_sample_method=block`) | — | run 24, 862 paired: exact counter AL 3.9169 vs 3.9042 for standard with the same graph state (+0.0127, < 0.078 threshold; shipped repeat spread 0.0056); it turns off the draft-prep graph (+2.7% time per draft), net ratio 0.987 vs default | block arm tok/s not extracted; real trace defaults 457.7 / 454.2 (run 24) | closed |

## Measurement and process

| Date | Change | PR | Effect | tok/s per user, p50 |
| --- | --- | --- | --- | --- |
| 10-31 | Verification protocol | amd #17 | MODEL → harness → serving → e2e chain, predeclared intervals | defaults 431.0 (run 23) |
| 10-31 | Trace parser: process-qualified joins | amd #18 | withdrew the "host 6–8 ms ahead" claim and the run 15 category split | defaults 431.0 (run 23) |
| 10-31 | Long-context gate up to 300K | amd #10, #15 | gates decode changes at operating length | defaults 431.0 (run 23) |
| 10-31 | Real agent-trace replay kit | amd #13 | the AL 3.88 load | defaults 431.0 (run 23) |
| 10-31 | Optimization rules | amd #20 | three-part framework, verdicts, six CUDA principles | defaults 431.0 (run 23) |
| 11-01 | Run 25 measurement limits | — | Vast containers cannot read GPU counters (ERR_NVGPUCTRPERM: RmProfilingAdminOnly=1, no CAP_SYS_ADMIN); a request with temperature ≠ 0 or 1 sets needs_logits_processing, so the DSpark post-forward graph falls back (warm probes at temperature 1.0); the MoE route probe targets the old model runner, not the one serving uses | not run e2e; defaults 430.0 (run 24) |
