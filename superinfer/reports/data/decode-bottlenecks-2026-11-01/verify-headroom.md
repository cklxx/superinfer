# Verification-forward headroom — run24

2026-11-01, revised after mechanical-rule review. **No demonstrated ≥170µs CONTINUE gap; regular attention and context-qualified indexer are PROTOTYPE-ONLY. Their credible savings remain unknown.** MEASURED: pinned TP4 H200, six target rows, syntheticAL3.51, overlay39f8d99e5. MODEL: all bytes/FLOPs, ratios and throughput. `?`=unknown, not zero; S=serving, H=harness. No GPU execution/rental.

## 1. Verification occupancy and admission

MEASURED node capture: **60verify replays on each of devices0–3**; table uses device0 means. Full-name priority occupancy—not causal latency—assigns overlap once; all240replays reconcile exactly, independently checked. Rank-local verify means7167.165–7176.907µs; no distributed-maximum claim. Generic helper ownership remains callsite-based [1].

| Block | MEASURED µs/verify | MODEL MB/rank; logical TB/s¹ | Best complete same-work H200; relevant partial evidence | Gap; reference ratio¹ | Verdict / branch |
| --- | ---: | --- | --- | --- | --- |
| Regular attention×32 |1758.475|1271.661packed weights;0.723|Complete ?; inline-mHC H last-CTA49.15/51.46per call, not full wrapper [3]|?;5.59|**PROTOTYPE-ONLY**: no faster complete result;BW<60%,ratio≥2. Weight-issue **closed:0µs/step** (run24wi_eval,4-rank bootstrap [3])|
| Indexer source+consumer×8 |1324.791|551.912–1177.193context scenarios incl keys/KV/logits;0.417–0.889|Complete ?; H source20=259.936, consumer24=151.968 at context308936; not all8/current work [3]|?;9.70–4.55|**PROTOTYPE-ONLY** under stated traffic scenarios: source-layer path not exhausted; consumer closures stay closed|
| Routed+shared MoE×40 |3113.027|`4.700160ΣD_i+405.504` = **4631.794** at run26 MEASURED mean ΣD_i 899.18 (p10–p90 827–973: 4292.5–4978.8); **1.488** (1.379–1.599)|H71.07/layer, repeat71.01, fixed36assignments/21distinct; serving route/overlap unmatched [3]|?;**2.715** (2.930–2.526)|**PROTOTYPE-ONLY by the mechanical rule** (ratio≥2, BW<2.424, no faster complete result); listed approaches stay closed. Serving-vs-harness gap MODEL 70–270µs/step, see §4|
| Routers×40 |103.386|157.409release weights;1.523|Complete ?; gate-only reference is incomplete|?;2.65|**STOP exposed size<170**; excludes unpriced interference|
| All-reduce+mHC |500.958|Complete traffic/hosted placement ?;BW N/A|Complete ?; old sleep-subtracted/pure collective references incompatible [3]|?;N/A|**UNCLASSIFIED**: missing same-work best/traffic|
| Engram |94.878|81.101packed projection;0.855; offload excluded|Complete ?|?;4.73|**STOP exposed size<170**|
| Embedding/prologue |32.514|Lookup/activation traffic ?|Complete ?|?;?|**STOP exposed size<170**|
| Other/glue |18.060|?|Complete ?|?;?|**STOP exposed size<170**|
| Internal kernel-free gaps |221.076|N/A; includes memory activity|Removable amount ?|?;N/A|**UNCLASSIFIED**: no demonstrated dependency intervention|
| **Verify span** |**7167.165**|No disjoint full-traffic total|Complete attainable best ?|?|Exact sum before rounding|
| Head/logits |**Outside verify**|Head matrix330.957; remaining work ?|Historical S81.9GEMV; raw run10kernel81.536, not complete head [3]|N/A|Included in post-forward denominator below|

¹Accounting diagnostic `BW=B/(allocated_us×10⁶)` and ratio=`allocated_us/(B/4.04×10⁶)`: **not physical achieved HBM bandwidth**, nor a causal subtraction basis. Indexer node-window UTC matches one retained request: prompt349191/output2868; MODEL context349191–352065. Scenarios add archived KV, index-key records and logits outputs, with unique-key versus six-row key reads; valid L_i now device-validated: L=ISL+generated within 8 tokens (run26 probe [6]); cache traffic remains unknown [2]. vLLM C1i score **all** L (MEASURED consumer logits 43.4–43.5µs = layer20 44.0µs), so the current-path key records are `3⌊L/2⌋+5L`, not `+4min(L,16384)`; the six-row scenario is not physical for logits [6]. Regular reference excludes KV/hosted mHC, so its floor/slack screen is optimistic. MoE D_i is **not in timing-only dock_calls/moe_timeline**; fixed launch grids cannot reveal device-side unions. Unions are now MEASURED (run 26, §4): ΣD_i mean 899.18. All steps were padded=6, so raw_D=valid_D, as si-gemm's audit predicted; there is no padding saving. Run-26 unions and run-24 timings are paired in MODEL cells.

## 2. Kernel types, not launch counts

MEASURED device0: summed kernel durations**11452.109µs/verify**, overlapping within7167.165µs span. All11types≥2% appear below; same threshold set on all4ranks. `O/G`=other-stream overlap / **same-stream successor-gap proxy**, summed µs/verify. **Actual dependent gaps remain unknown**; G is not idle or a saving, and zero may hide PDL dependencies. MODEL MB/FLOPs are per call; bandwidth uses raw type duration. Special functions/dequantization/issued-padding work are additional [2].

| Type (calls) | MEASURED raw µs | MODEL MB/call; logical TB/s | MODEL matrix/ordinary MFLOPs/call | MEASURED O / G µs | MEASURED hardware counters |
| --- | ---: | --- | --- | ---: | --- |
| back_half (40) |2082.53|19.464/39.739weights;0.685aggregate|226.492/462.422 + key/norm/mHC work ?|15.25 /2440.42| Pending H200; isolated cold node replay queued [5] |
| w13_ring (40) |1601.86|`3.133440D+.061440+.002048P13` ≥ **73.814** at D̄22.480 (P13≥72D); ≥**1.843**|70.779D matrix|1253.37 /0| Pending H200; isolated cold node replay queued [5] |
| Humming (106) |1396.51|Six shapes3.379–40.550;0.351–1.776 [2]|39.322–471.859matrix|1179.65 /4700.75| Pending H200; isolated cold node replay queued [5] |
| w13_act (40) |1357.83|`.001536P13+.006912D` ≥ **2.641**; ≥**0.078**|Reduction formula [2]+.013824D; exp additional|765.24 /0| Pending H200; isolated cold node replay queued [5] |
| w2_ring (40) |1235.23|`1.566720D+.006912D+.002048P2` ≥ **39.058** at D̄22.480 (P2≥80D); ≥**1.265**|35.389D matrix|217.21 /0| Pending H200; isolated cold node replay queued [5] |
| mHC pre-fuse (53) |527.56|Mode-dependent.010284/.317536/.327820 atS16; aggregateBW ?|.013548/.368652/.382200; mode mix ?|512.37 /3457.66| Pending H200; isolated cold node replay queued [5] |
| w2_sum (40) |497.49|`.000256A2+.061440` ≥ **0.799** (A2≥2880); ≥**0.064**|Reduction formula [2]+.368640|14.83 /8578.57| Pending H200; isolated cold node replay queued [5] |
| TF32 prenorm (50) |442.44|49×2.221440+1×.562560;aggregateBW.247|49calls6.144,1call1.536|423.62 /245.89| Pending H200; isolated cold node replay queued [5] |
| Shared act_and_mul (40) |427.80|.023040;.00215|.011520 +.003840M exp|427.80 /298.76| Pending H200; isolated cold node replay queued [5] |
| LamportMHC collector (77) |360.01|1.055296;.226logical;polls extra|1.597452 +rsqrt|0 /16.65| Pending H200; separate bounded communication attempt, unsupported/no data if replay fails |
| Index logits (8) |290.47|`156L_i`key+output bytes at 1×: 1.40TB/s marginal; 6×=7.31TB/s, impossible [6]|`.049152L_i`matrix; L_i device-validated [6]|0 /2.60| Counters blocked on Vast (run26 preflight CAP_SYS_ADMIN=no); time-vs-L_i slope bounds K reads ≤3.88× [6] |
| Other types (337) |1232.39|Heterogeneous; ?|?|453.80 /25156.88| Not requested; heterogeneous remainder |

`D,P13,P2,A2` depend on unretained routes/warp ranges; `L_i` is actual valid key count. Full definitions and six separate Humming shapes are in [2]. mHC's unmangled name does not resolve stats/input/fused modes. Shared FP8 intermediate pads globally2304→2560 then shards640; do not confuse it with routed FP4 padding or assume576useful values/rank.

## 3. Admitted headroom and throughput MODEL

Mechanical admission: CONTINUE requires compatible demonstrated gap≥170µs plus a named change. PROTOTYPE-ONLY requires no faster demonstration, ratio≥2 and BW<2.424TB/s; an already-named open candidate is **not** a prerequisite. Cheapest falsifiers:
- **Regular attention — §3.4/§3.5 critical-chain latency/issue:** cold read-flush, ratio2, six-row front+inline-mHC harness must test a **shorter complete serial chain** front→MLA→combine→wo_a→wo_b, same weights/math/valid keys—not another weight-byte reordering. Compare stage readiness/completion stamps, median last-CTA end, issue-active/instructions per result, active warps and §3.6 handoff/combine waits; faster stages do not count unless the full span falls. MEASURED run24wi_eval (4-rank bootstrap): weight issue saves **0µs/step**. Target layers10/30: B+C+D Δ−0.96µs each, E+F Δ+1.28 each; full-span Δ+0.16 [−0.06,+0.32] and +0.32 [+0.19,+0.51]µs (95% intervals). Draft40 is separate; exact table in [3]. SUPPORTED refers only to the substage test. Low logical BW is not proof of a weight-traffic bottleneck. Admission needs applicability-weighted≥170µs/step; MODEL170/32=5.3125µs/call if only32regular verification calls benefit, not an unproved43-call multiplier. Serving full-span confirmation precedes end-to-end claims. MODEL floor314.767µs; **upper screen1443.707µs**, not expected saving.
- **Indexer sources — §3.1 necessary traffic, §3.5 issue, §3.6 dependency chain:** cold six-row source-layer harness at measured-request context, isolate key-logit/projection/selection and their full dependency chain; measure logical-vs-DRAM bytes, issue-active and resolved stage gaps. Keep valid keys/masks/output equal. Consumer launch paths remain closed. MODEL floors136.612–291.384µs; **upper screening slack1033.406–1188.179µs**, not a credible prototype estimate.

Use **299matched API-qualified graph periods**, not sums/differences of independent medians [4]: MEASURED means **7094.020709verify +1077.482963post-forward +43.628107outside =8215.131779µs/step**. Node occupancy is a separate capture, not rescaled. Any following subtraction assumes absolute node-sized savings transfer unchanged to graph timing.

| MODEL at fixed post-forward and outside cost | Verify µs | AL3.881real-load transport tok/s | AL3.511synthetic tok/s |
| --- | ---: | ---: | ---: |
| Close every CONTINUE gap (none) |7094.021|472.421|427.382|
| Plus credible PROTOTYPE-ONLY savings |**Unknown**|**Unknown**|**Unknown**|
| Floor-only screening endpoints: undemonstrated2477.114–2631.886µs removal, **not achievable targets** |4462.135–4616.907|676.366–695.115|611.884–628.846|

Formula `AL×10⁶/(verify_candidate+1077.482963+43.628107)`. Last row is only a reference sensitivity; floors exclude work/traffic and no implementation realizes them. These are **not measured request-p50 speed, credible forecasts or achievable ceilings**. Real acceptance changes context/routes.

**Evidence:** [1] `/data/tmp/si-moe-run24-blocks.{py,json,log}`; `/data/tmp/si-moe-run24-types-dev{0,1,2,3}.{csv,log}`. [2] `/data/tmp/si-moe-run24-formulas.md` (source-line ledger, modes, dependency limitations); `/data/tmp/si-moe-run24-math.{py,json}` (evaluated arithmetic/hashes); `/data/tmp/si-moe-verify-bytes.{py,json}` (release inventory). [3] Best-demonstrated/closure scope and exact weight-issue layer/95% interval table in formula ledger; evaluator output `/data/tmp/si-attn-scratch/cond/wi2_eval.txt`, raw `/data/tmp/run24/pull/out/out/wi/{wi0,wi2}/layer{10,30,40}_pid*.npy`. [4] `/data/tmp/budget-run24-paired-graph.{py,csv,json}`, `/data/tmp/budget-run24-window-audit.{py,json}`; raw retained `/data/tmp/run24/pull/out/out/sbd/`, gzip hashes in ledger.

**[5] Hardware-counter plan:** `/data/tmp/si-moe-ncu/README.md`, source-able `block.sh`. All counters will be labelled **isolated cold replay** (`--cache-control all`), not unperturbed serving overlap/BW. Local4070 CUDA-graph CLI/NVTX/parser validation PASS (`/data/tmp/si-moe-ncu-local/manifest.json`); no H200 counters yet. The draft Markov GEMV (`nvjet_sm90_tst_128x8_64x12_2x1_v_bz_TNT`) is also queued, outside verification. Exact sampled index-logits layer/step may be unknown; use only the conservative valid-key-length range recorded in that NCU server, never padded grid or an unrelated request.

## 4. Route unions, run 26 (added 2026-11-01)

MEASURED, run 26 shared probe server v4 (`/data/tmp/run26/pull/out/out/shared-probes/`, outputs.sha256 verified): route validator PASS, **561 eligible k5 verify steps per rank**, all TP ranks byte-identical (steps jsonl sha `a24a1653…` ×4), 0 rank disagreements, 0 overflow, 0 unsupported padding. Every step was captured at padded=6, so **raw_D = valid_D** on every layer and step (mean raw−valid 0): no padding experts. Same pinned synthetic cc-traces load at concurrency 1, one request at a time.

**Probes-on perturbation.** Routes come from a server with route record kernels, length probes and boundary stamps captured into the graphs. These add kernels and change timing, but do not change router inputs or math; we assume the route IDs equal an unprobed server's for the same tokens. That was not verified bitwise, and H200 vLLM is nondeterministic run to run (Humming stream-K). The steps (executions 141–703) are a different time window and trajectories from run 24's timing capture. **Every BW/ratio cell above pairs run-26 unions with run-24 timings: MODEL, not a same-run measurement.**

| Distinct experts per layer per verify step (MEASURED, 561 steps × 40 layers) | Value |
| --- | --- |
| D_i, all layers | mean **22.480**, p10/p50/p90 17/22/28, min 10, max 36 (bound 6..36) |
| ΣD_i over 40 layers per step | mean **899.18**, p10/p50/p90 827/898/973, min 713, max 1101 |
| Highest-mean layers | 0: 30.98, 19: 28.36, 23: 27.29, 1: 26.92, 15: 26.76, 3: 26.48 |
| Lowest-mean layers | 14: 18.19, 25: 18.29, 9: 18.81, 17: 19.00, 10: 19.23 |

Per-layer p10/p50/p90/min/max: `/data/tmp/si-moe-run26-analysis/route_stats.json` (script `route_stats.py`).

MODEL bytes (formula ledger [2], 4,700,160 B weights+scales per expert per rank):
- Routed weights per verify = 4.700160 × 899.18 = **4226.290 MB/rank**.
- Plus shared 405.504 MB gives **4631.794 MB/rank**.
- Ring kernels (w13_ring + w2_ring raw 2837.09 µs, run 24): **1.490 TB/s** logical, floor 1046.111 µs at 4.04 TB/s, **ratio 2.712**.
- Per-type cells above use the lower bound c≥1 warp range per work unit: P13≥72D, P2≥80D, A2≥2880. So BW cells are lower bounds and ratio cells are upper bounds. The real P/A needs warp-range counts, which are still not retained.
- None of this is physical DRAM bandwidth.

Serving-vs-harness MODEL:
- Serving MoE block 3113.027/40 = **77.826 µs/layer** at D̄ 22.48.
- Best demonstrated harness: 71.07 µs/layer at 21 distinct experts.
- If harness time does not depend on D, the gap is 6.76 µs/layer = **270 µs/step**. If it is fully proportional to D (71.07 × 22.48/21 = 76.08), the gap is 1.75 µs/layer = **70 µs/step**.
- The truth lies between, so whether this clears the 170 µs CONTINUE bar is **unknown**.
- Cheapest falsifier: rerun the run-23 `earlyh` harness on the **recorded run-26 route IDs**. Packets keep all 36 IDs per layer per step, so the harness can replay them, giving same-work versus serving at matched D. Queued as a ≤10 min 1×GPU slice: `/data/tmp/si-moe-route-replay` (SHA256SUMS `2e0ed2a6…` r2: private site-packages, pack root on PYTHONPATH; run 27 r1 failed on a missing superinfer import, no data, CLAIMS frozen: G∈[70,270], gate 170, synthetic control ±2 µs/layer of run 23). CPU stub tests only; the GPU path has not run.
- **Result, run 27 r2 (MEASURED 1×H200, 2026-11-01):** synthetic 71.00 (control ok), recorded 73.63 µs/layer, recorded−synthetic +2.53±0.32; G = **170.5 µs/step, CI [157.4, 183.5] → INCONCLUSIVE** by the frozen rule, CLAIMS-consistent.
- **Decomposition (post-hoc, node traces, no GPU; `/data/tmp/si-moe-gap-analysis/ROUTE-REPLAY-R2-RESULT.md`):** S is occupancy: 77.826 = **7.876 µs/layer before routes are ready** (shared-expert humming beside the router, credited to MoE by priority) + **69.949 routes-ready→join**. MEASURED routes-ready→join medians: serving run 24 69.60–69.79, run 27 70.74–71.06, harness run 23 (D=21) 69.06. MODEL at recorded routes the harness chain is 71.59, so G_chain = **−76 µs/step** (+25 if run 24's D were 21). No ring cross-rank wait, no L2 excess, PDL saves 1.34 µs/layer. **No named change recovers ≥170; row stays INCONCLUSIVE, no build.** Future gap tests compare routes-ready→join, not S vs R.

**[6] Measured indexer key lengths and the index-logits re-score (si-attn, 2026-11-01, no GPU).** Scripts and outputs: amd #28, `superinfer/reports/data/indexer-key-lengths-2026-11-01/` (also `/data/tmp/si-attn-scratch/r26li/`).
- **Units.** Probe values are key entries, already divided by the layer's ratio (V4.1 report p22: layers 2/8/14 m=2, layers 20–39 m=1; `compressor.py:196` accepts only 1 and 2). Within one six-row step the rows differ by 5 at m=1 and by 2–3 at m=2, as expected. So `132×L_i` uses the probe value directly.
- **MEASURED run26, length phase** (agentx turns 94–101; `length/len/`, 1473 six-row steps; all 4 TP workers identical; per-step max over the six rows):

  | Layers | Ratio | p10 | p50 | p90 | max | mean |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: |
  | 2/8/14 | 2 | 167578 | 169227 | 170913 | 171174 | 168988 |
  | 20/24/28/32/36 | 1 | 335156 | 338454 | 341826 | 342348 | 337976 |

  Only 2 steps are below 100K (L=10). This window is one conversation in the >256K band, not the whole load.
- **Device validation (MEASURED).** Layer 20 splits into 17 request segments across the route, length and boundary phases. Each one matches an aiperf request: first L = ISL+6, last L = ISL+OSL+4..7 (against that phase's own request). The six rows are always the contiguous range L−5..L. So **L = ISL + generated is correct within 8 tokens**. The run24 context envelope 349191–352065 above is therefore the right L for the run24 trace window.
- **Trace-wide step-weighted L_i (MODEL from aiperf ISL/OSL, weight OSL−1 per request, method validated above).** Ratio-2 layers are half these values.

  | Load | p10 | p25 | p50 | p75 | p90 | mean | <64K / 64–128K / 128–192K / >256K |
  | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
  | Synthetic, run24 synbase (113 requests) | 70087 | 100213 | 161252 | 338834 | 383963 | 190133 | 4.6 / 35.8 / 31.9 / 27.7% |
  | Real trace, run24 nxbase (862 requests) | 67175 | 70164 | 76010 | 87241 | 113258 | 82135 | 2.7 / 92.7 / 4.6 / 0% |

- **Per-layer logits time (MEASURED run24 sbdn, verify graph 3086, device 0, 60 replays, medians).** Layers 2/8/14: 23.52 / 24.16 / 24.27 µs. Layers 20/24/28/32/36: 43.97 / 43.52 / 43.36 / 43.54 / 43.46 µs. Sum 289.8.
- **Fit (MODEL from those two points at L_i = 175.3K and 350.6K): 4.40 µs + 0.1117 µs per 1000 key entries per call.**
  - The marginal logical rate is 156 B/entry (132 key + 24 output) = **1.40 TB/s with K read once**.
  - Reading K six times would need 7.31 TB/s, above the 4.8 TB/s H200 HBM peak (EXTERNAL). So DRAM K reads are **≤3.88×** at peak, or ≤3.24× at 4.04 TB/s.
  - The old "6× → ≤194 µs" branch is **withdrawn**.
- **Gap (d) re-score (MODEL bound, bytes floor at 4.04 TB/s; the floor is generous, not achievable).**
  - Saving from K read once per step = (0.1117 − 0.0386 µs) × (3⌊L/2⌋+5L)/1000.
    - At the run24 window (L 350.6K, about p81 of synthetic steps): 166.6 µs.
    - At the run26 p50 (L 336K): 159.6 µs.
    - Step-weighted mean: **90.3 µs synthetic, 39.0 real**.
    - It passes 170 only above L ≈ 358K, between p75 and p90 of synthetic steps (182.4 at p90).
  - A 4+2 next_n split (2× reads) bounds to 92.1 µs at the window and 50.0 / 21.6 µs mean.
  - Even if all 8 × 4.40 µs of fixed time were also removed, the mean is 125.5 µs synthetic.
  - **Verdict: STOP** (below 170 at every load mean). The index-logits K bytes are not a lever.
- **Indexer row scenarios with dense consumers (MODEL, same formulas as [2] otherwise):**

  | Scenario | MB | Floor µs | Slack µs |
  | --- | ---: | ---: | ---: |
  | Unique keys, L 349191 | 759.583 | 188.016 | 1136.775 |
  | Unique keys, L 352065 | 762.497 | 188.737 | 1136.054 |
  | K at the ≤3.24× cap, L 352065 | 1439.138 | 356.222 | 968.569 |

  - [2]'s candidate-only lower scenario (551.912 MB) is the necessary traffic only through candidate-only consumer scoring, which is closed (amd #24/#27: 17.6 µs/step).
  - Row verdict unchanged: **PROTOTYPE-ONLY**, with the source-layer falsifier in §3. Of the 1324.8 µs, logits K bytes can return at most ~90 µs at the load mean. The rest of the slack is outside the logits: selection 152.0, mask 64.0, flags 37.4 and the 8 indexer-layer attention launches (run24 trace).
