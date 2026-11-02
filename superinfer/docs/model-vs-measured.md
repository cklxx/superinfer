# MODEL vs MEASURED ledger

This file lists every prediction that an H200 measurement later confirmed or refuted, and why the prediction missed. Add a row whenever a MODEL, harness or proxy number meets an H200 serving or end-to-end number. Never delete a row. The rules behind the predictions are in [optimization-rules.md](optimization-rules.md) and [verification-protocol.md](verification-protocol.md). The full outcome for each lever is in the [optimization log](optimization-log.md).

## Held

| Date | Prediction | Measured | Source |
| --- | --- | --- | --- |
| 11-01 | Boundary poll wait [150, 330] µs/step (record 1) | 207.8 µs/step, CI [204.4, 211.2] | run 26; `kernels/boundary_wait/CLAIMS.md` |
| 11-01 | Sharded Markov head saves [106, 194] µs/step (record 2) | +98.6 net, CI [98.4, 98.8], just below L | run 25; `kernels/draft_markov/CLAIMS.md` |
| 11-01 | Serving-vs-harness MoE gap at matched routes, [70, 270] µs/step | 170.5, CI [157.4, 183.5] | run 27 route replay |
| 11-01 | No padding experts at batch 1 (FULL graphs at multiples of 6) | raw D = valid D on all 561 steps | run 26 route probe |
| 11-01 | Indexer key length L = ISL + generated | within 8 tokens on 17 request segments | run 26 length probe |
| 11-01 | DAG what-if replay predicts verify-graph spans out of sample (launch latencies at run 27 medians) | median error 19.1 µs on run 27 launches, 17.4 µs on run 24 spans (≤0.3%) | runs 27/24; `bench/dag_sim/validate.txt` |
| 11-02 | Regular attention launch: the front half is the largest stage, at 33–45% of the span (record 4 P1, front part) | 35.7–38.9% at all 6 points | run 29a; `kernels/attn_layer/CLAIMS.md` §4 |
| 11-02 | Regular attention span grows 0–3 µs from 32K to 340K context (record 4 P2) | +1.02 µs at ratio 2 (carried by MLA), 0.00 at ratio 1 | run 29a |
| 11-02 | Ratio-1 and ratio-2 regular-layer spans within 2 µs (record 4 P3) | 0.00–1.02 µs | run 29a |
| 11-02 | Decode index-logits slope 0.08–0.14 µs per 1K keys, both page layouts within 15% (record 5 P1) | 0.100 (32-key pages) and 0.111 (64-key pages), 11% apart | run 29a; `kernels/attn_layer/CLAIMS.md` §5 |
| 11-02 | Index logits linear in key count, R² ≥ 0.98 over 32K–400K (record 5 P2) | R² 0.987 / 0.992; the 400K point is 2.5 µs below the line | run 29a |
| 11-02 | MODEL teardown [0.8, 2.2] µs/launch (record 6) | MEASURED baseline-tail medians 0.992 / 0.992 / 1.184 / 1.184 µs at ratio2/ratio1 136K, ratio2 32K, ratio0 | run 30; `kernels/attn_layer/CLAIMS.md` §6; not an epoch-counter speedup |
| 11-02 | Run 31 B co-running components: C ≥ 70% of T, absolute P ≤ 2 µs, shared live at ring start ≥18/20 | C 9.5355 ≥ 8.06435 µs (82.77% of T); P 1.7765 µs; live 20/20 | [Run 31 report](../reports/r31-w13-context-2026-11-02.md); components held numerically, **joint verdict still UNEXPLAINED** because total range missed; observed89 vs frozen92 registers and off-probe ordering anomalies remain; not Part A/S7 admission |

## Missed

| Date | Prediction | Measured | Cause of the miss | Cause class |
| --- | --- | --- | --- | --- |
| 10-29 | Fused all-reduce + mHC: MODEL e2e gain | +2.6% e2e, about 37% of MODEL | the MODEL priced the boundary as removable bandwidth; the real cost is per-boundary latency and rank wait (later MEASURED at 207.8 µs/step, run 26) | latency not bandwidth |
| 10-29 | V4.1 TP4 step floor 2.61 ms (bytes bound, 4.04 TB/s) | 8.2 ms step | every block is serial latency or partial bandwidth; the floor was a roofline, not an achievable target, and was retired as a target | latency not bandwidth |
| 10-28 | Task timings from warm harnesses | MoE/linear weight latency hidden | warm L2 hid the weight fetch; harnesses now flush L2 (96 MB) before each timed launch | cache state |
| 10-29 | 4070 SM-starved proxy ranks variants like H200 | ratio reproduced (1.56 vs 1.59), ranking inverted | different SM count, L2 and clocks; the proxy is plumbing only | proxy hardware |
| 10-30 | Indexer select fix saves 9–16 µs (4070) | +7 µs slower on H200 | issue-bound on H200, not on the 4070 | proxy hardware |
| 10-30 | In-launch indexer (#478) faster in the harness | e2e flat, 401.2 vs 401.6 | it loses below 262K ISL; the load's length mix cancels the long-context gain | workload mix |
| 10-30 | Persistent pipeline: a resident ring removes launch cost | +23.6 µs/layer | the resident ring holds SMs that other phases need | co-residency |
| 10-30 | Shared expert after W13 overlaps | 75.0 vs 70.8 µs/layer, a loss | w2_ring holds the SMs, so the shared expert serializes | co-residency |
| 10-30 | Cooperative router faster than stock | 11.5 vs 9.85 µs | grid-wide sync cost at 1 row | latency not bandwidth |
| 10-30 | Real-trace tok/s should match synthetic | 367 vs 413 p50 | per-request AL variance on short requests; step time was equal | workload mix |
| 10-30 | TP4 step is host-bound ("host 6–8 ms ahead") | withdrawn | trace parser joined CUDA correlation ids across processes | tool bug |
| 10-30 | Ring stream bytes TB/s | 1.11× low before the fix | double padding discount in the stamps tool | tool bug |
| 10-31 | Early W2 start: W2 co-resides with act CTAs | −16.3 µs/layer, outside [L, U] | act CTAs (576 × 80 regs) block W2 residency under PDL; co-residency was computed, not measured | co-residency |
| 10-31 | Indexer device pick: step gain carries to e2e | miss at step → e2e (+0.8% time per draft, ratio 0.982) | the gain did not survive serving; parked | serving ≠ harness |
| 11-01 | C1i candidate-only scoring saves ~180 µs/step | 17.6 µs/step | kernel time taken from a memset-flushed, older-select harness (43 vs 67 µs); chain priced from serving at an unrecorded length (88.7 vs 53–94 µs) | wrong inputs |
| 11-01 | Index logits read K 6× (≤194 µs saving) | impossible: 6× would need 7.31 TB/s | the hypothesis was never checked against peak bandwidth | missing sanity check |
| 11-01 | Serving MoE 4.2 µs/layer slower than the harness at the same routes | accounting: 7.8 µs/layer of pre-route shared-expert time counted in serving | the occupancy rule credited co-running work to MoE; routes-ready → join matches the harness | accounting |
| 11-01 | Layer-20 decode top-k visible on the synthetic gate (~1.1%, MODEL from 93 µs/step) | 431.6 vs 431.6 unpaired (runs 27/28); run 29 paired real trace: per-request 1.0045, wall per draft −79 µs (−1.0%) | step saving held (−79 vs 93 µs MODEL); the tok/s ratio is smaller than the step ratio because per-request AL variance dominates at this size, and the unpaired synthetic comparison could not resolve 1% | workload mix |
| 11-01 | Probe/warm-up behaviour from source reading | runs 25–26 lost phases | temperature 0.6 disables the post-forward graph; agentx requires ≥900 s; MRV1 vs MRV2 runner; two CUPTI copies; `info_once` prints on one rank | platform facts |
| 11-02 | Regular attention launch span 44.7 µs + 0.3–0.8 for mHC, with MLA at 18–28% of it (record 4 MODEL and P1, MLA part) | span 48.4–50.2 µs; MLA 25.3–28.4%, 0.4 pp over at ratio 2, 340K | the MODEL came from run 17's harness: a 1,280-entry cache (0.75 MB) and no mHC. Serving shapes gather 512 keys a row from a 9.6–199 MB cache with mHC on: MLA +1.9–3.7 µs, front +0.4–1.6 µs. The two causes are not separated | wrong inputs |
| 11-02 | Decode top 512 at 8–25 µs a call at every key length (record 5 P3) | 25.6–27.7 µs at 340K–400K keys | the band came from run 24's serving mean of 19.0 µs. That mean mixed ratio-2 calls at L/2 with ratio-1 calls at L, and its logits were L2-warm. The harness reads them after a read flush; chained after the logits, top-k is about 3 µs cheaper | cache state |
| 11-02 | Ring D sweep control: synthetic D=22 full graph 72.6 ± 2.5 µs/layer (run 23/27 route replay 71.0 at D=21 + 1.58) | 78.36 µs/layer (run 29a); run 30 r29f: no flush 73.76, flush 73.68, flush + sync 73.77 | Not the read flush in this harness: paired flush − none −0.05 µs/layer, block range [−0.50, +0.28]. Frozen R29F-FLUSH verdict remains INVALID because 78.36 ± 2.5 did not reproduce. The run-29a-only offset remains open: route plans and profiling cadence differ; raw timelines were discarded, so scheduling/cache/runtime state and event-vs-profile accounting are not separated. Prior “so the slopes hold” inference withdrawn; old fits remain diagnostic, not independently validated. [Run 30 report](../reports/r29f-run30-2026-11-02.md) | open; flush explanation rejected for r29f |
| 11-02 | MODEL T1 and I1 each save [−0.5, 1.0] µs/launch (record 6) | MEASURED frozen-span savings T1 −4.096 to −4.864; I1 −4.096 to −4.608 at the three verify points | experimental binary plus scheduling changes already loses without early gather. v4 per-CTA 9→10 grows about 3.3–3.7 µs; registers 177→190, dynamic shared 205984→209072 B, code layout/branches all co-vary. No same-binary zero-bit control; specific register/shared/code cause unproven; blocks/SM stays 1 | unisolated binary/scheduling cost |
| 11-02 | MODEL G1 [2.5, 6.5], G1+T1 [4.0, 8.5], G1+T1+I1 [5.5, 10.5] µs/launch verify; last arm [1.5, 7.0] draft (record 6) | MEASURED frozen-span verify savings: G1 −6.400 to −6.912; G1+T1 −6.400 to −6.912; full arm −6.912 to −7.168, draft −12.544; REJECTED | beyond the common experimental-build loss, matched-binary G1 increment v3−v2 costs +1.856/+2.432 µs unmarked at 136K, +2.176 at 32K, +6.352 draft. Mark9 lands later; 9→10 does not shrink. Early-copy issue/staging/repair does not realize the assumed overlap; individual costs not isolated. `reports/data/attn-front-run30-2026-11-02/` | missing implementation cost / overlap not realized |
| 11-02 | Run 31 B total W13 context T in [7, 11] µs; frozen joint attribution rules | T 11.5205 µs, 0.5205 above U; numerical verdict **UNEXPLAINED**. P 1.7765, C 9.5355 (83% of T); C edge+wave 9.151, prologue 3.072 | Co-running shared arm dominates this controlled harness, but the transferred total-context band misses; exact extra 0.5205 cause not isolated. Last layer, clamped input, stamped89 observed vs92 frozen registers (resource mismatch); earlier producer timestamp anomalies not calibrated; no removable-time inference. Part A skipped INVALID/BLOCKED. [Report](../reports/r31-w13-context-2026-11-02.md) | transfer-band miss; mechanism not isolated |
| 11-02 | Run 31 pre-H200 stamped W13 resource reference: 92 registers/thread | Node binary and all 1,620 W13 events: 89 registers/thread | Exact-resource gate mismatched; B's numerical classifier omitted A's resource check. Both counts round to96 allocated/thread, but unstamped87/88 rounds to88; same2-CTA solo ceiling is not identical co-residency capacity. Build divergence unisolated; [report](../reports/r31-w13-context-2026-11-02.md) | build/resource mismatch |
| 11-02 | N2 small-tile shared W13 saves [0, 8.6] µs/layer by co-residing with the ring (record 4) | −13.32 µs, CI [−15.13, −11.43] (run 34 primary pairs; run INVALID at the placement diagnostic) | small Stream-K tiles fail accuracy; the accurate DP form leaves 18 of 132 SMs doing W13 at M6, so the shared chain becomes critical; co-running slowed the ring. The proxy's baseline W13 finished before routes-ready (n = 1 diagnostic), unlike serving, so it does not test the serving stall | co-residency |
| 11-02 | N1 (record 4): shared W13 can finish inside the pre-routes window by scheduling, U 10.6 µs/layer | Serving: Humming alone ends 12.4–12.9 µs vs routes ready 9.15 (natural orders A/B, runs 24/27) | U assumed an unimpeded start before routes plus no residency loss; Humming's standalone 9.6–10.6 µs from a ≥1.5 µs start cannot land by 9.15. The fast order A came from CTA placement beside the mHC prenorm GEMM, not order; `kernels/moe_gemm/CLAIMS.md` §5 | co-residency |
| 11-02 | Run 31 B interpretation: the co-running shared W13 is the main w13_ring cost in serving (C 9.54 µs, 83% of T) | Serving runs 24/27: order B cuts the Humming–ring overlap from ≈ 11.6 to ≈ 3.7 µs with matched routes; routed end only −1.3 / −3.6 µs, paired w13_ring −0.61 / −2.38, ring end ~50 in all orders, so ≤ 3.6 µs/layer | Components still hold numerically in the harness (Held row); the attribution doesn't transfer. Hypotheses: the harness input clamp and last-layer tail with no next-layer work; serving's prenorm already holding 16 SMs; B self-selected. `kernels/moe_gemm/CLAIMS.md` §5 family close | co-residency |

## Why the machine is still needed

The misses fall into a few classes:

- **Cache and memory state.** L2 hits, cold vs warm weights, and how much of one kernel's working set survives the previous kernel. These depend on the exact sequence on the device.
- **Co-residency.** Which CTAs fit on an SM alongside which others, under PDL and carveouts. Register and shared-memory arithmetic got this wrong twice.
- **Latency, not bandwidth.** Serial chains, grid syncs and per-boundary polls. A bytes model bounds them from below, but it cannot price them.
- **Workload mix.** Distinct experts, context lengths and per-request AL come from the real load, not from formulas.
- **Proxy hardware.** The 4070 reproduces ratios but inverts rankings.
- **Tool bugs and platform facts.** These are found only by running.

The estimates still do the screening. Every lever is sized first, and nothing under 2% is built. The machine is used for the inputs a model can't know and for the final check.
