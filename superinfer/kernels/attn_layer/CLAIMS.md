# Attention-layer claim records (verification-protocol.md)

One record per open lever. Each is frozen before its H200 run. A later change creates a new record and keeps the old one.

## 1. Indexer layers: the one launch past 131K, picked on the device (#7 + #14)

**Question.** On cc-traces at batch 1, does `SUPERINFER_ATTN_INDEXER=1` with the device pick beat today's default stack end to end, without a loss below 131,072 tokens?

**Arms.**

- **Run 23 pack:** `si-attn-run23.tgz`, fd4494dc6 = main c54a23d5e + #7 + #14 + #8 + #15.
- **Base:** pack defaults. **Candidate:** `SUPERINFER_ATTN_INDEXER=1`, the only changed switch.
- **Setup:** image vllm-openai v0.32.0 (befccf0e), checkpoint revision 314113f8, 4×H200 TP4, DSpark k = 5, synthetic acceptance 3.51 (speed only).
- **Load:** cc-traces through agentx, concurrency 1, 900 s, ordered `request_keys.json`.

**MODEL per complete target step.** The draft has no indexer layer.

| Context | Per indexer layer: back-half fallback − launch (run 12 harness, MEASURED, layers 24 / 28) | Four layers |
| --- | --- | --- |
| 131K | 6.1–6.3 µs | 24–25 µs |
| 196K | 13.0–15.3 µs | 52–61 µs |
| 262K | 30.2–32.2 µs | 121–129 µs |
| below 131K | 0, the fallback runs | 0 |

- **Pick overhead:** 3 flag kernels plus 8 IF nodes per step, on every step: [2, 13] µs. This is a MODEL; no harness has measured it yet.
- **Load mix:** request shares from run 19's cc-traces ISL bands (`itl_isl.py`, 112 requests) are 48% under 131K, 21% at 131–196K, 0 at 196–262K, and 31% above 262K. The 262K row stands in for the >262K band: the run 12 300K row timed a different fallback.
- **Expected mean saving:** [29, 51] µs per target step, MODEL, about [0.3, 0.6]% of the 8,503 µs step.
- **Below 131K:** expected [−13, −2] µs per step, the pick's overhead.

**Crossover not used.** The launch is flat (146–152 µs) while the fallback grows with context. A linear MODEL between run 12's 4K and 131K rows puts the crossover at 61–96K. 131K is the shortest measured point, not the crossover. A lower threshold needs its own record and arm.

**Links and stop rules.**

| Link | Observable | Status before run 23 |
| --- | --- | --- |
| MODEL → harness | per-layer launch vs fallback | MEASURED, run 12, inside the rows above. The pick overhead has no harness: **unknown**. |
| harness → serving marks | indexer-layer marks on the launch and on the fallback | not planned on run 23: **unknown** |
| serving marks → step | graph step durations without nsys per-node tracing | not on run 23: **unknown** |
| step → e2e | `synbase` vs `synidx`: per-request tok/s ratio, ISL bands | run 23, one paired block. That makes it a pilot (§7: three or more blocks), so the e2e link stays **inconclusive** at any result. |

**Path proof** (§3). In the gate run, `SUPERINFER_ATTN_PICK_COUNT=1` counts each branch's replays per indexer layer on the device. It logs `long` / `short` totals.

- Pass: `long` > 0 and `short` > 0 on all four layers, and both grow across the gate's 32K / 128K and 257K / 301K items.
- The `info_once` capture markers are not proof of replay.
- The speed arms run without the counters.

**Correctness** (§6).

- Long-context gate: 32K / 128K run the fallback body; 257K / 301K run the launch.
- gsm8k gate.
- 4070 `check_back_half` device branch: bitwise per body, the `>=` mutant fails.
- **Known gap:** the retrieval gate saturates at 1.000. It proves only that easy cases still work; a harder variant with distractors and headroom is not built.

**`ab_real.py`'s first column** is wall time per draft call, a proxy (§2), not GPU step time. Reports quote it as such.

**Result (runs 23–24, 2026-10-31): MISS at step → e2e. Parked: #6, #7, #14.**

- **Capture:** run 23 died at FULL capture (cudaErrorStreamCaptureMerge). The fallback body forked to the layers' shared aux streams, which the outer capture had already joined. #14's amend 93afdaf9e gives the IF bodies their own streams. Run 24 then captured with 0 merge errors.
- **Correctness (run 24, MEASURED):** long-context gate PASS. off_a, on and off_b are all 0.9974 (n=384, 0 flips), and the drop20 mutant is rejected.
- **Path proof (run 24 pick block, MEASURED, node log `ix/pick/serve.log`, 48 counter lines):** sampled, no swap.
    - On all 4 ranks, layers 24 / 28 / 32 / 36 each pass through three states: `long=0 short=0` (baseline), then `long=0 short=1` (32K phase), then `long=1 short=0` (307K phase).
    - **Caveat, re-zero defect** (MEASURED on the 4070, 5 replays read `[1, 0]`): `pick_counter` allocates its counters inside the first capture, so the `torch.zeros` is captured and every replay re-zeroes them. Each logged value is therefore the branch of the last replay, not a count.
    - **Caveat, parser miss:** the block's parser reported `PICK-PATH FAIL: 0 counters`. Most likely cause (mechanism reproduced locally, not checked on the node log): its phase marks were `wc -l` counts, but Python's `splitlines()` also splits on the progress bars' `\r`, so `lines[:n]` stopped before the counter lines.
    - Run 24's gate arm stopped before its 300 s logger delay.
- **e2e (run 24, one paired block, 112 requests, MEASURED, `ab_real.py`):** synidx vs synbase.
    - wall/draft 8697.8 vs 8629.0 µs (+0.80%, proxy). Per-request tok/s ratio median 0.982. AL 3.511 in both arms.
    - Per ISL band, decode ms/token base → idx (proxy):

    | ISL | n | ratio median | decode ms/token |
    | --- | --- | --- | --- |
    | below 64K | 11 | 0.980 | 2.888 → 2.981 (+3.2%) |
    | 64–128K | 43 | 0.977 | 2.563 → 2.669 (+4.1%) |
    | 128–192K | 23 | 0.990 | 2.270 → 2.301 (+1.4%) |
    | above 256K | 35 | 1.002 | 2.354 → 2.346 (−0.3%) |

- **Against the MODEL:**
    - **Below 131K:** expected [−13, −2] µs per step. The proxy shows about +300–370 µs per step, roughly 80–90 µs per consumer layer. This is outside the interval, so the chain stops here (§1).
    - **Above 262K:** expected about −125 µs per step. The proxy shows about −30.
    - **The MODEL's error:** "below 131K: 0, the fallback runs" assumed the short body costs what base costs. It does not. The short body is `_layer_body(md=None)`: vLLM's projections plus the back half, inline mHC coefficients on the main stream, a copy, and the IF nodes. Base runs stock `forward` with mHC on its side stream. No harness ever timed the short body against base.
- **Why parked, not fixed:** with a zero-cost short body, the record's best case is [29, 51] µs per step (0.3–0.6%). That is below the 2% bar for new items. Run 10 (launch at all lengths) was also flat: 401.2 vs 401.6 tok/s.

**Open (not a lever):** the short body's extra ~80 µs per consumer layer over base is unmeasured, and its cause is unknown. Candidates: work inside conditional bodies (lost overlap, PDL across the body edge), the serialized mHC coefficients, or the body itself. Any future IF-node design on these layers must time its fallback body against base first.

## 2. Regular layer launch: weight-copy timing (diagnostic, LATENCY.md §5 rows B + C + D)

**Diagnostic only, no speed credit.**

**Question.** In serving, do the wo_a / wo_b weight copies explain the stretch of B + C + D? That window is the last q tile → median "combine tasks done"; serving takes about 5.6 µs a launch more than the harness. The copies are issued at the MLA hand-off.

**Arms.**

- `si-attn-wissue.tgz`, 6453aec64 = main 6780c7a56 + the serving PROF hook + `SUPERINFER_ATTN_WEIGHT_ISSUE` + `wi_eval.py`.
- Variants 0 (base) / 2 (wo_b L2 prefetch after the combine) / 6 (wo_a copy too).
- Default stack, TRACE=graph, marks on layers 10 / 24 / 30 / 40, 400 launches per rank.

**MODEL if the hypothesis holds.**

- **Variant 2:** B + C + D shrink by [0.5, 3.0] µs a launch. The 10.5 MB prefetch burst occupies HBM for 2.2–3.0 µs at 3.5–4.8 TB/s.
- **E + F:** grow by [0, 3.0] µs, because wo_b then streams from HBM at its stage.
- **Net:** [−2.5, +3.0] µs. That interval includes no gain, so no speed claim can come from this run (§2).

**Predeclared test** (`wi_eval.py`, layers 10 and 30, candidate − base medians per rank, 95% bootstrap over launches):

- **SUPPORTED:** B + C + D shrink by 0.5 µs or more, with the interval below 0, on both layers.
- **REJECTED:** the interval excludes a 0.5 µs shrink.
- **INCONCLUSIVE:** otherwise.
- Marked runs are compared only with marked runs. The marks perturb timing, so step-level timing needs unmarked runs, and those run only after SUPPORTED.

**Next link only if SUPPORTED:** a lever that schedules the copies into idle HBM time, with its own record. That record needs a harness (`check_back_half --weight-issue --flush read` on H200), an unmarked step delta and three or more paired e2e blocks.

**Raw evidence kept:** the marks (`.npy`), each run's `nsys-rep` / sqlite, and the hashes of `prof_report.py`, `wi_eval.py` and `prof-flag2.sh`.

**Result (run 24, 2026-11-01): SUPPORTED on the predeclared test, rejected as a lever. 0 µs/step admissible.**

Evidence: `../../reports/data/attn-weight-issue-2026-11-01/`. Candidate − base, µs per launch, 4 ranks, 95% bootstrap, MEASURED:

| Variant | Layer | B + C + D | E + F | Span |
| --- | --- | --- | --- | --- |
| 2 | 10 | −0.96 | +1.28 | +0.16 [−0.06, +0.32] |
| 2 | 30 | −0.96 | +1.28 | +0.32 [+0.19, +0.51] |
| 2 | 40 (draft) | −1.02 | +0.96 | −0.06 [−0.26, +0.06] |
| 6 | 10 | −1.60 | +2.18 | +0.26 [+0.13, +0.38] |
| 6 | 30 | −1.47 | +2.50 | +0.51 [+0.38, +0.70] |
| 6 | 40 (draft) | −1.60 | +1.79 | +0.00 [−0.19, +0.10] |

- **Where the shrink goes:** moving the copies past the combine shortens B + C + D, as the hypothesis said. But wo_a / wo_b then wait for those bytes at their own stages, so E + F grows by as much or more, and the span stays flat or gets longer.
- **The launch is not bandwidth bound:** about 39.7 MB in about 48 µs is about 0.8 TB/s (MODEL). Its end is set by the serial chain front → MLA → combine → wo_a → wo_b, not by when the weights are issued.
- LATENCY §5's keep rule fails too: B + C + D shrinks by less than E grows.
- Layer 24 (an indexer layer) has no B + C + D marks, so `wi_eval.py` drops it.
- **Closed:**
    - Weight-issue variants stay measurement-only on si-attn/serve-prof-main.
    - No unmarked step or e2e run follows.
- **Bound for any further regular-layer lever:** the counter hand-offs are untested. A serial-chain change would need ≥ 170 / 32 = 5.3 µs per regular target launch off the span, in a cold-L2 complete-layer harness with equal outputs. The read-flush harness gap to serving is 1.7–2.7 µs, so no demonstrated change reaches that.

## 3. Consumer indexer layers: candidate-only scoring as its own kernel (frozen 2026-11-01, before run 25)

**Question.** At decode on H200, does the standalone candidate-only indexer kernel (`indexer.launch`, from #463, on branch si-attn/c1i-scoring-bench 741ea6155) produce one consumer layer's top 512 faster than vLLM's default chain? The chain is: clear, DeepGEMM `fp8_fp4_paged_mqa_logits` over every position, `apply_candidate_mask`, `auto` top-k. To clear the bar the kernel must be faster by ≥ 42.5 µs a layer: 170 µs/step over the 4 consumer layers (24/28/32/36).

**Why this is not record 1 again.** Record 1 put the scoring inside the layer launch, where it sat on the shared-CTA critical path. That launch was 146–152 µs flat, and the saving it could show was only fallback − launch: 6–32 µs a layer, about 56 µs/step MODEL, with a loss below 131K. This record times the scoring kernel alone, in the place vLLM's chain runs. The layer launch and IF nodes are untouched.

**Arms** (`bench_c1i_scoring.py`):

- One layer, 6 flattened rows of one request (lengths L−5..L), 2048 candidate blocks per row, the same inputs for both arms.
- Each arm is captured alone as a CUDA graph on its own stream, with a 96 MB read flush before each of 200 replays. p50.
- L = 70K / 100K / 161K / 360K stand for the run 24 cc-traces decode-step bands: under 64K 5.1%, 64–128K 35.6%, 128–192K 31.7%, over 256K 27.7%. These shares are MODEL, from ISL/OSL. The probe in si-attn/len-probe measures the real ones.

**MODEL per layer, chain − kernel** (inputs MEASURED):

- Kernel: 42.6–44.4 µs (run 14, job 21, memset flush). Read flush is expected to add 0–4 → [43, 48].
- Chain: 88.7 µs in the run 24 serving window (logits 43.1 + mask 16.0 + flags 9.3 + top-k 20.3, at unrecorded L). The logits are taken to scale with L.
- Expected: [16, 25] µs at 70–100K, [35, 50] at 161K, [80, 110] at 360K. Step-weighted [30, 65] µs a layer, i.e. [120, 260] µs/step.
- The interval straddles the bar, so the harness decides.

**Pass rule:**

- **SUPPORTED:** the step-weighted p50 saving is ≥ 42.5 µs a layer, and both arms' sets pass check_indexer's fp64 reference rule at every L.
- **REJECTED** otherwise.
- **Mutant:** `--mutant` (chain without the mask) must fail the set check.

**Principles (optimization-rules §3):**

- §3.1: the chain reads every position's K, about 132 × L B a row (whether once or 6× through L2 is si-moe's NCU question). The kernel reads only the candidates, about 2048 × 8 × 132 B ≈ 2.2 MB a row.
- §3.6: the chain is 5 launches, the kernel 1.
- Both are recorded from the harness and the run 24 trace; no NCU is needed for the verdict.

**Next links, only if SUPPORTED:**

1. A flag that runs the kernel in place of the chain on consumer layers at decode, at every length (no IF nodes, since the MODEL saving is positive in every band).
2. The serving graph's consumer-layer kernel time from a graph-level trace, which must keep ≥ 42.5 µs a layer.
3. Three or more paired e2e blocks, plus the long-context gate.

On REJECTED, the alignment gap (a) in `indexer-v41-alignment.md` closes as STOP.

**Raw evidence to keep:** `bench.log`, `mutant.log`, the pack sha (a13c040a) and the 4070 plumbing logs (`../../reports/data/c1i-scoring-2026-11-01/`, `--logits torch`, no timing claim).

**Result (run 25, 1×H200, 2026-11-01): REJECTED. A step-weighted 4.4 µs a layer (17.6 µs/step), against the 42.5 bound. Gap (a) closes as STOP.**

Evidence: `../../reports/data/c1i-scoring-2026-11-01/h200_run25_{bench,mutant}.log`. p50 µs, MEASURED:

| L | Chain | Kernel | Saved |
| --- | --- | --- | --- |
| 70K | 53.12 | 66.59 | −13.47 |
| 100K | 60.06 | 67.55 | −7.49 |
| 161K | 69.09 | 67.49 | +1.60 |
| 360K | 94.21 | 68.03 | +26.18 |

- **Where the MODEL missed:** both inputs were wrong.
    - The kernel is about 67 µs with a read flush, not the 43–48 assumed from run 14's memset-flushed M1. That M1 was also an older select (job 22 measured that select fix +7 µs slower on H200).
    - The chain alone is 53–94 µs, below run 24's in-serving 88.7, which was at an unrecorded L.
    - The crossover is about 155K, so only the over-256K band (27.7% of steps) gains.
- **Mutant:** rejected (`--mutant`, no mask: non-candidate picks in every row).
- **Set check at 70K, chain row 0, "set differs beyond the band":** most likely near-tie noise in DeepGEMM's FP8 logits, not a semantic difference.
    - The failure is not a non-candidate, a future position or wrong padding. It is 1 row of 24 in the run. All other lengths and rows pass.
    - The band (1e-5 × the row's max |logit|) was set for our kernel's exact f16-MMA sums. FP8 tensor-core sums are inexact: 3e-4 × the row max for e4m3 `mma.sync` (MEASURED on the 4070, #463). Hopper's FP8 accumulation is also documented as limited, about 14 bits (EXTERNAL, DeepSeek-V3 report, §3.3.2).
    - Not proven: the log does not print the boundary margin.
- **Why no lever follows:** the chain's step-weighted cost is about 72 µs a layer. To clear the bound, a replacement must do the 6-row candidate top 512 in ≤ 30 µs. Ours takes about 67, and its select alone takes 18–20 (run 14). No demonstrated or named change gets there, so this is STOP (optimization-rules §2.5).

## 4. Regular layer launch: where the span goes, stage by stage (diagnostic, frozen 2026-11-01, before run 29)

**Diagnostic only, no speed credit.** Record 2 closed weight issue and left one bound: a serial-chain change must take ≥ 5.3 µs off each regular target launch (170 / 32). This record names the stage such a change must cut.

**Arm** (`stage_marks.py`, si-attn/run29-stages 827f2d448, 1×H200):

- The complete launch: front half + MLA + combine + wo_a + wo_b + the mHC coefficients (today's default stack).
- 6 rows, each with 512 live compressed keys spread over a cache of ctx / ratio positions, plus the 128-key SWA window.
- Ratio 2 and ratio 1, at ctx = 32K / 136K / 340K.
- Read flush before each launch. 200 marked launches, plus 200 unmarked graph replays.
- Each launch's span is cut at the last CTA's completion of each stage, so the stages add up to the span:
    - front: to the last "q tiles done";
    - MLA: to the last "MLA tasks done";
    - combine: to the last "combine tasks done";
    - wo_a: to the last "wo_a tile done";
    - wo_b: to the last "end".

**MODEL, from run 17's ratio-2 read-flush harness marks** (`../../reports/data/attn-plan-2026-10-31/run17_pred.log`, no mHC, small cache), same cut:

| Stage | µs | Share |
| --- | ---: | ---: |
| front | 17.3 | 39% |
| MLA | 10.4 | 23% |
| combine | 4.1 | 9% |
| wo_a | 5.6 | 13% |
| wo_b | 7.3 | 16% |
| span | 44.7 | |

- mHC-in-attention adds +0.3 to +0.8 µs (run 17).
- The top 512 gathers 512 rows a token whatever the context, so context changes only where those rows sit in HBM.

**Predictions:**

- **P1:** the front half is the largest stage at all 6 points, with a share in [33, 45]%. MLA comes second, in [18, 28]%.
- **P2:** span(340K) − span(32K) is in [0, 3] µs for each ratio, and most of it is in MLA.
- **P3:** ratio 1 and ratio 2 spans differ by ≤ 2 µs at the same ctx.

**Test:** the medians and 95% bootstrap share intervals that `stage_marks.py` prints. A prediction holds if every point meets it. The MLA output must match the reference at every point. `--mutant` (one dropped key in the reference) must fail.

**What follows:**

- If P1 holds: a shorter-chain prototype must cut the front half; the other stages are too short to give 5.3 µs alone. Candidates are I2's chunked F1 (LATENCY.md) and the gap from the median to the last "q tiles done" (3.5 µs in run 17).
- If MLA dominates instead, or P2 fails with a large context term: the cut is in MLA's gather.
- In both cases, no lever starts without its own record.

**Result (run 29a, 1×H200, 2026-11-02): P2 and P3 held. P1 held for the front half, but MLA's share broke its band at one point by 0.4 pp, so P1 counts as missed.**

Evidence: `../../reports/data/attn-stages-run29a-2026-11-02/` (`attn-stages-main.log`, `grade.txt`). MEASURED medians over 200 marked launches, µs (share of span):

| Ratio, ctx | front | MLA | combine | wo_a | wo_b | Span (marked) | Unmarked graph p50 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2, 32K | 18.94 (38.9%) | 12.29 (25.3%) | 4.86 | 5.63 | 6.91 | 48.64 | 55.78 |
| 2, 136K | 18.43 (36.7%) | 13.82 (27.5%) | 4.61 | 5.89 | 7.17 | 50.18 | 54.91 |
| 2, 340K | 17.92 (36.1%) | 14.08 (28.4%) | 4.61 | 5.89 | 7.17 | 49.66 | 54.91 |
| 1, 32K | 17.92 (36.1%) | 13.82 (27.8%) | 4.61 | 5.89 | 7.17 | 49.66 | 54.88 |
| 1, 136K | 17.66 (35.7%) | 13.82 (28.0%) | 4.61 | 5.89 | 7.17 | 49.41 | 54.66 |
| 1, 340K | 18.94 (38.1%) | 12.80 (25.8%) | 4.61 | 5.89 | 6.91 | 49.66 | 55.17 |

- **P1.** The front half is the largest stage at all 6 points: 35.7–38.9%, inside [33, 45]. MLA is second at all 6 points, but its share reaches 28.4% at ratio 2, 340K. That is 0.4 pp over the 28% bound and about one mark tick (0.26 µs ≈ 0.5 pp). By the record's rule, P1 is missed.
- **P2 held.** span(340K) − span(32K) is +1.02 µs at ratio 2, which MLA carries (+1.79 µs), and 0.00 at ratio 1.
- **P3 held.** At the same ctx, ratio 1 and ratio 2 spans differ by 0.00–1.02 µs.
- **Outputs and mutant.** MLA output matches the reference at every point (8.0e-5 to 1.7e-4). The mutant was rejected (1.0e-2).
- **Where the MODEL missed.** The span is 48.4–50.2, against 44.7 + 0.3–0.8 (mHC). MLA is +1.9–3.7 µs and the front +0.4–1.6 µs. The MODEL came from run 17's harness, which has a 1,280-entry cache (0.75 MB) and no mHC. Here, 512 keys a row are gathered from a 9.6–199 MB cache, with mHC on. This run cannot separate the two causes.
- **Marked span vs unmarked launch (55.78 vs 48.64 at ratio 2, 32K).** The gap is 5.0–7.1 µs, and it is the launch edge, not marking cost.
    - The unmarked number is a graph replay between two CUDA events: launch, CTA ramp-up before the first CTA starts, drain after the last CTA ends, and the in-kernel span.
    - The marked span is in-kernel only, from first CTA start to last CTA end.
    - Marks can only lengthen the in-kernel span, so edge = gap + mark cost ≥ 5.0–7.1 µs.
    - The cold edge measured on the J10 harness was 5.7 µs (LATENCY.md §5 row H). That puts the mark cost at about 0–0.7 µs (MODEL); it was not measured directly.
    - Use the marked stages for shares, and the unmarked graph time (54.7–55.8) for launch cost.
- **What follows (P1's branch):**
    - A shorter-chain prototype must cut the front half: 17.7–18.9 µs, the largest stage.
    - MLA is a close second at 12.3–14.1 µs.
    - The bar is 5.3 µs a regular target launch, which is about 30% of the front half.
    - No lever starts without its own record.

## 5. Decode index logits and top 512 against key length (diagnostic, frozen 2026-11-01, before run 29)

**Diagnostic only.** This record replaces the two-point fit in verify-headroom.md [6] (amd #28) with a measured line.

**Arm** (`bench_index_logits.py`, same branch):

- DeepGEMM `fp8_fp4_paged_mqa_logits` alone, the `auto` top 512 alone, and the two together.
- 6 flattened rows (L−5..L), at L = 8K, 16K, 32K, 64K, 100K, 136K, 170K, 256K, 340K and 400K keys.
- Pages of 32 keys (ratio-2 layers) and of 64 keys (ratio-1 layers).
- Read flush; 200 graph replays per point; p50.
- A least-squares line t = a + b·L per op and layout, with residuals.

**MODEL** (run 24 serving, two points, amd #28): logits = 4.40 µs + 0.112 µs per 1K keys. Top-k averaged 19.0 µs a call in run 24 (152.0 / 8).

**Predictions:**

- **P1:** logits slope b in [0.08, 0.14] µs per 1K keys for both layouts, and the two slopes within 15% of each other.
- **P2:** the logits line has R² ≥ 0.98 over 32K–400K. Points below 32K may sit above the line.
- **P3:** top-k is in [8, 25] µs at every L, with slope ≤ 0.04 µs per 1K keys.

**Test:** the fitted lines and residuals the script prints. The logits must pass the fp64 check, and the top-512 values must equal `torch.topk`'s at every point. `--mutant` (logits over a shifted block table) must fail.

**What follows:**

- verify-headroom.md [6] is recomputed with the measured line.
- Gap (d) (reading K once) stays STOP unless the measured slope is ≥ 0.176 µs per 1K keys; that is where its step-mean bound reaches 170 µs.
- A harness slope is a cold-L2 number; serving's two points remain the in-graph check.

**Result (run 29a, 1×H200, 2026-11-02): P1 and P2 held. P3 missed: top-k exceeds 25 µs at 340K and 400K.**

Evidence: `../../reports/data/attn-stages-run29a-2026-11-02/` (`index-logits-main.log`, `grade.txt`). MEASURED p50 over 200 graph replays, read flush.

| Layout | Logits line, 8K–400K | Fit over 32K–400K | Fit over 32K–340K | Top-k, 8K → 400K |
| --- | --- | --- | --- | --- |
| 32 keys a page (ratio 2) | 8.75 µs + 0.1002 µs per 1K keys | R² 0.9874 | 0.1054, R² 0.9979 | 9.4 → 27.7 µs, slope 0.038 |
| 64 keys a page (ratio 1) | 8.19 µs + 0.1112 µs per 1K keys | R² 0.9916 | 0.1183, R² 0.9988 | 10.1 → 27.6 µs, slope 0.039 |

- **P1 held.** The slopes are 0.100 and 0.111, inside [0.08, 0.14], and 11% apart.
- **P2 held.** R² is ≥ 0.987 over 32K–400K. The 400K point sits 2.4–2.6 µs below the line: logits grow only 1.9 µs from 340K to 400K. The cause is not known; through 340K the line fits with R² ≥ 0.998.
- **P3 missed.**
    - Top-k is 25.6 / 26.3 µs at 340K and 27.7 / 27.6 µs at 400K, above the 25 µs bound. Its slope (0.038–0.039) is inside the bound.
    - Cause: the band was anchored on run 24's serving mean of 19.0 µs a call. That mean averaged ratio-2 calls at L/2 with ratio-1 calls at L, and in serving the logits were still in L2 from the logits kernel. The harness reads them after a read flush.
    - In the chained graph, logits + top-k − logits = 22.8–23.6 µs at 340K, about 3 µs less than top-k alone.
- **Harness vs serving at run 24's window.** The harness is 11–14% above serving: about 27.3 µs at 175K (32-key pages) and about 48.5 µs at 350K (64-key pages), against serving's 23.98 and 43.57. Serving's two-point slope (0.1117, across both layouts) is close to the harness line for 64-key pages.
- **Gap (d) with the measured lines** (MODEL; 4.04 TB/s floor; synthetic step mean): (0.1002 − 0.0386) × 285.2K + (0.1112 − 0.0386) × 950.7K = 86.6 µs/step. Below 170, so it stays STOP.
- **Mutant:** rejected; logits err 1.0–1.3 on every row.

## 6. Regular layer launch: the MLA K gather issued at launch, plus the q-tail and F1-order fixes (frozen 2026-11-02, before any GPU)

**Question.** Records 4 and 5 left the front half as the only attention stage worth prototyping. The run 24 serving per-CTA marks show that the front half is not what sets the launch's critical path. The MLA K gather is, and it waits for the front. Does taking the gather off the front's path clear the bar?

Design note: `/data/tmp/si-briefs/vllm/attn-front-design.md`. Per-CTA marks are from run 24, layers 10 and 30, 1600 launches, 4 ranks (MEASURED):

- Each MLA CTA starts its gather only after its own front work: mark 9 at 16.9 µs.
- The gather then takes about 8.5 µs (MODEL from the marks), so "KV gathered" lands at 26.6.
- Q is complete at 18.43, about 8 µs earlier.
- The front's last CTA is 131 (mHC task + SWA insert + wq_b tiles; last in 78% of launches), and it is off the path. This is why job 15's q-tail fix (−1.7 µs on the last wq_b tile) left the layer flat.
- The F1 last tile (9.73) comes from CTAs 0–59, which resolve their MLA key indices before they issue their F1 copy (+2.05 µs against the F1-only CTAs).

**Arms** (one build on si-attn/front-g1; a runtime `front_variant` bitmask, where 0 is today's code):

- **G1 (bit 1):**
    - Each MLA CTA issues its task's 64 K records (`cp.async`) into a 37.3 KB staging buffer at launch.
    - After the step's SWA insert, it re-loads only the keys whose slot is one of this step's insert slots.
    - It converts from staging at task start.
- **T1 (bit 2):** `kv_insert_task` moves to a CTA with no F1 tile and no mHC task, and wq_b tiles go only to CTAs without the mHC task.
- **I1 (bit 4):** CTAs 0–59 issue their F1 copy before `mla_keys`.
- **Mark 17:** after the end-of-launch done-counter block. Variant 0 only, to time the teardown.
- **Harness:** `stage_marks.py`, 6 rows, 512 live keys a row, read flush, mHC coefficients on.
- **Points:** ratio 2 at 136K, ratio 1 at 136K, ratio 2 at 32K, ratio 0 (draft shape).
- **Per variant and point:** 200 marked launches and 200 unmarked graph replays.

**Predictions** (MODEL; Δ against variant 0 in the same job, in-kernel marked span, µs a launch; the unmarked graph p50 Δ is expected within ±0.5 µs of it):

| Arm | Ratio 2 and ratio 1, 136K | Ratio 2, 32K | Ratio 0 |
| --- | --- | --- | --- |
| G1 | [2.5, 6.5] | [2.5, 6.5] | — |
| T1 | [−0.5, 1.0] | [−0.5, 1.0] | — |
| I1 | [−0.5, 1.0] | [−0.5, 1.0] | — |
| G1 + T1 | [4.0, 8.5] | [4.0, 8.5] | — |
| **G1 + T1 + I1** | **[5.5, 10.5]** | [5.5, 10.5] | [1.5, 7.0] |
| Chunked F1 on top of G1 + T1 + I1 (second slice) | [1.5, 4.0] more | | |
| Teardown, mark 17 − last mark 8, variant 0 | [0.8, 2.2] | | |
| E1, epoch counters instead of the end-of-launch fence + reset (unmarked graph time, all 43 launches) | [0.8, 2.2] | | |

How the G1 MODEL is built:

- KV gathered = max(task start + convert, Q ready) + Q load and RoPE.
- Convert is 0.4–1.5 µs, Q ready is the last q tile + 0.3 µs, and load and RoPE are 0.8–2.0 µs.
- L also allows the early gather to slow F1 by up to 1.0 µs.

**Bar.** The front runs in 35 launches a step: the 32 regular verify layers plus 3 draft layers.

- The 8 indexer-layer launches have no front half (`vllm/models/deepseek_v41/nvidia/flashmla.py:74–76`). In run 24 they take 39.6–42.0 µs, against 53.6–57.2 µs for the others.
- si-gemm prices one µs a launch at 34.0 µs/step, so the bar is 170 / 34.0 = 5.00 µs a launch.
- G1 + T1 + I1 at [5.5, 10.5] is MODEL [187, 357] µs/step.

**Pass rule:**

- **SUPPORTED:**
    - G1 + T1 + I1 saves ≥ 5.0 µs a launch at ratio 2 and ratio 1 (136K), with each 95% bootstrap interval above 3.0.
    - Every variant's `out`, `z`, `orot` and SWA records are bitwise equal to variant 0's at every point.
- **REJECTED:** both intervals are entirely below 5.0.
- **INCONCLUSIVE** otherwise.
- Each other arm is graded against its own interval in the ledger.
- **Mutant:** G1 without the slot re-load must fail the equality check. The harness puts each step's insert slots (all earlier tokens' and the token's own) into every SWA window, so the re-load is on the path.
- **Variant 0 must stay SASS-identical to main's build:** no new STL/LDL, and the same code size for the untouched paths.

**Principles (optimization-rules §3):**

- 3.1 bytes: the same loads, issued earlier.
- 3.2 L2: unchanged.
- 3.3 bank conflicts: the conversion reads staging with today's per-thread pattern.
- 3.4 residency: one CTA a SM; shared memory goes from 205,984 to 207,968 B, under the 232,448 limit.
- 3.5 issue: the gather's issue moves into the F1 window.
- 3.6 serialization: the gather leaves the critical chain. That is the lever.

**Next links, only if SUPPORTED:**

1. A paired e2e A/B on 4×H200, together with the gsm8k gate and the long-context gate.
2. A graph-level trace of unmarked serving launches.

Chunked F1 and E1 need their own slices.

**Raw evidence to keep:**

- the slice logs and per-CTA `.npy` dumps;
- the pack sha;
- the 4070 equality and mutant logs;
- the variant-0 SASS comparison.

### Record 6 result — run 30, 1×H200, 2026-11-02: REJECTED; STOP

Evidence: [raw logs and CPU attribution](../../reports/data/attn-front-run30-2026-11-02/README.md).
Source `4dbf340968d3022bd74eadb281b188d344a5373f`; frozen by amd #36.
The four points each completed 200 interleaved read-flushed marked launches
and 200 unmarked graph replays per arm. The table retains the frozen grader's
span estimator. All values below are **MEASURED µs/launch savings** against v0;
negative means slower. Predictions above are unchanged.

| Point | I1 (v4) | T1 (v2) | G1 (v1) | G1+T1 (v3) | G1+T1+I1 (v7), 95% CI | v7 unmarked, 95% CI |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Ratio 2, 136K | −4.608 | −4.352 | −6.400 | −6.400 | −7.168 [−7.168, −6.912] | −6.896 [−7.104, −6.704] |
| Ratio 1, 136K | −4.096 | −4.096 | −6.912 | −6.912 | −6.912 [−7.168, −6.656] | −6.768 [−6.976, −6.608] |
| Ratio 2, 32K | −4.352 | −4.864 | −6.400 | −6.912 | −6.912 [−7.168, −6.656] | −7.232 [−7.456, −7.104] |
| Ratio 0 | −5.120 | −6.016 | −12.032 | −12.800 | −12.544 [−12.800, −12.544] | −12.592 [−12.800, −12.416] |

Both 136K span CI upper bounds are below the frozen 5.0 µs bar: **REJECTED**.
Every implemented gain arm misses its predicted interval. The v7 unmarked
medians agree with the marked savings within the predicted ±0.5 µs at every
point. Teardown **held**: isolated baseline-tail medians are 0.992 / 0.992 /
1.184 / 1.184 µs in table order, inside MODEL [0.8, 2.2]. This is not a
measurement of an epoch-counter implementation or of the entire serving edge.

**Correctness and implementation checks:** all arms and the baseline-tail
build pass fresh-cache `torch.equal` for output, `orot`, `z`, SWA cache and
mHC outputs at every point. All causal insert slots are live. Disabling slot
repair (v9) produces a completed equality failure, not a crash: mutant rejected.
The loaded paths are `sm90-shared-bulk` for v1/v3/v7 and normal gather for v4/v2;
T1 is active where requested. These are synthetic kernel checks, not model evals.

**Binary-associated cost is not the G1 increment.** To preserve baseline SASS,
the delivered build uses separate baseline, experimental and tail translation
units, rather than the frozen one-build plan. Runtime attributes are:

| Build | Registers | Dynamic shared B | Static shared B | Blocks/SM | Local B |
| --- | ---: | ---: | ---: | ---: | ---: |
| v0 and v0-tail | 177 | 205984 | 128 | 1 | 0 |
| v4/v2/v1/v3/v7 | 190 | 209072 | 128 | 1 | 0 |

The experimental allocation exceeds the predicted 207968 B but still fits.
Local SM90 disassembly preserved v0 byte-for-byte, with no spills; experimental
code grew from 9272 to 11096 instructions. Register pressure, shared layout,
code layout and runtime branches change together. There is **no timed
experimental-binary zero-bit control**. Thus the v4/v2 cost is associated with
the experimental build plus those scheduling changes; a pure binary tax, a
register cause, a shared-memory cause or an instruction-cache cause is **not
isolated**. Both builds report one CTA/SM, so no occupancy drop was measured.

Per-CTA integer-timestamp analysis localizes much of the non-G1 loss to mark
9→10, which includes gather/conversion, Q waits/load and RoPE, not just HBM:
ratio-2 136K v0/v4 medians are 9.264/12.976 µs; ratio-1 9.344/12.768.
QK and subsequent phases change much less. This is a real local-duration
increase, not merely the stage-cut effect where an earlier last q tile makes
`MLA = last(mark1) − last(mark16)` longer.

**G1 itself loses in the same binary.** Unmarked v3−v2 costs, adding only G1
with T1 fixed, are +1.856 [1.696, 2.016] and +2.432 [2.288, 2.576] µs at the
two 136K points, +2.176 at 32K and +6.352 at ratio 0 (MEASURED; 95% bootstrap
CIs). At ratio-2 136K the last mark9 moves from 17.856 to 19.744 µs, while
per-CTA 9→10 is 12.032→12.224: the gather lands later, not earlier. At ratio0,
9→10 itself grows 13.600→20.016. Against v4, v7 adds +2.576 µs at both 136K
points, +2.688 at 32K and +7.216 at ratio0. That is a **G1+T1 composite**,
not a pure G1 ablation; v1−v4 also swaps I1 rather than isolating G1.

**Estimator caveat:** the on-node grader converted absolute globaltimer values
to float before subtraction, quantizing these spans at about 0.256 µs. CPU
integer-first recomputation gives v7 savings −7.088 / −6.992 / −6.992 / −12.608
µs; the verdict remains REJECTED, including both CI upper bounds. Unmarked
events and integer-first teardown are unaffected. `grade.txt` distinguishes
the estimators; no frozen interval was changed after seeing the result.

**Next: STOP.** Removing an unisolated binary-associated penalty would at best
remove a measured regression; it does not demonstrate a positive gather gain.
G1 adds cost even in the matched binary. No supported positive [L,U] clears the
5.0 µs bar, so no further gather/front slice or e2e arm is justified by this
run. Chunked F1 and E1 were not tested and are not graded as rejected. No serving
code/default changed; no e2e, gsm8k or long-context evaluation was run.

## 7. Regular layer launch: wo_b weights staged in smem, a quiet gather window, and per-warp wo_a activations (frozen 2026-11-02, before any GPU)

**Question.** The brief asked to rebuild the launch on FlashAttention-3's
warp-specialized pattern. Can the copy and load waits that such a rebuild
could overlap clear the bar, without the grid-wide dependencies moving?

Design note: `/data/tmp/si-briefs/vllm/attn-fa3-ws-design.md`.
Evidence: [run 30 v0 marks analysis](../../reports/data/attn-fa3-design-2026-11-02/README.md).

**The whole-kernel rebuild is not proposed.**

- MODEL [−6.0, +8.8] µs a launch, so [−204, +299] µs/step.
- Every stage waits on a grid-wide counter.
- Each CTA holds 1–4 tiles a stage, so there is no long K loop to pipeline.
- The GEMVs are issue-bound at M = 6.
- Thread 0 already issues every weight copy with `cp.async.bulk` ahead of compute.
- A 384-thread layout would need `setmaxnreg` just to launch: at most 168 registers, against 177 today.
- Run 30's larger binary cost +4.1 to +6.0 µs with the same semantics on the path.

The three waits that remain overlappable need no producer warpgroup.

**Where the waits are** (MEASURED, run 30 v0, 200 launches a point, verify points):

- **wo_a weights land early.** On the last wo_a CTA they are in smem 4 µs before its input is ready.
- **wo_a's activation load is on the path.** wo_a's 4 → 5 is 5.3–5.9 µs. The same GEMV work in wo_b (7 → 8, 2-tile CTAs) takes 2.40–2.60, so the load after the barrier is about 2.7–3.3 µs.
- **wo_b weights are on the path.** The last-ending CTA is always a 3-tile wo_b CTA, and its wo_b weights land 2.5–3.4 µs after z.
- **The weight burst lands on the gather.** At 14.3–14.8 µs the 72 non-MLA CTAs issue the wo_a copies and wo_b L2 prefetch, about 10.5 MB, just as the MLA gathers start (mark 9, 15.7–16.1).
    - Record 2 (run 24 serving) moved that burst past the combine: B + C + D shrank by 0.96–1.60 µs, but wo_a / wo_b then waited for their bytes.
- **What sets the gather.** With the front half, `mla_task` waits for the SWA insert counter, gathers with synchronous `ld.cg`, then waits for all 512 q tiles before loading Q. Its mark 9 → 10 is 9.2–11.0 µs; without the front half the step is 2.75 µs (run 10).

**Arms.** Each arm is its own translation unit: v0's source plus only that arm's code, selected by `-D` flags, as `tail_marks.cu` was. There is no shared runtime-bit binary, so each arm's time includes its own code. Resources are printed per arm.

- **v0:** production; its SASS must be byte-identical to main's.
- **A, wo_b staged in smem:**
    - Each CTA copies its wo_b tiles into a dedicated smem region at its wo_a issue point (after its front and MLA work), with the existing `bars[1]`.
    - The 56 three-tile CTAs move to non-MLA CTAs: tile set rotated by nA. Each wo_b tile writes its own output rows, so outputs are unchanged.
    - Smem:
        - MLA CTAs, 2 tiles: 67,584 + 87,040 + 67,584 = 222,208 B.
        - Non-MLA CTAs, 3 tiles: 67,584 + 53,344 + 101,376 = 222,304 B, with the wo_a activation view sized for T ≤ 6. mma column t reads only activation row t; rows ≥ T are never stored.
        - Limit 232,448.
    - For T > 6, or nA + 56 > G, the third tile keeps today's late copy.
- **A + B, quiet gather window:**
    - A, and non-MLA CTAs wait on a new counter (`kCntG`, signalled by each MLA task right after mark 10) before issuing their wo_a copy and wo_b staging.
    - MLA CTAs issue after their own tasks, as today.
- **C, per-warp wo_a activation slices:**
    - In `gemv_tile<4096>`, warp w reads only K columns [512w, 512w + 512).
    - Each warp `cp.async`-loads its own T × 512 slice and waits for that slice only. The CTA-wide wait + `__syncthreads` of `load_act` go away.
    - Products and reduction order are unchanged.
- **A + B + C.**
- **S, gather sub-stamps (diagnostic only; not graded for speed):**
    - v0 plus four stamps in a separate `[SM, 4]` buffer:
        - after the SWA-insert wait;
        - after the gather loads and their conversion (behind one `__syncthreads`);
        - after the all-Q wait;
        - after Q is loaded.
    - The existing mark ABI is unchanged.

**Harness:** record 6's `stage_marks.py` path and the four points (ratio 2 and ratio 1 at 136K, ratio 2 at 32K, ratio 0), 6 rows, mHC on. Per arm and point: 200 interleaved read-flushed graph replays and 200 marked launches.

**Predictions** (MODEL; saving against v0 in the same job, marked span, µs a launch; the unmarked Δ is expected within ±0.5 of it):

| Arm | Verify points | Ratio 0 | µs/step (× 34.0) | Basis |
| --- | --- | --- | --- | --- |
| A | [0.4, 2.1] | [0.4, 2.1] | [14, 71] | Replay of each launch with wo_b resident: end = max over CTAs of (mark 6 + z load + measured 7 → 8), z load [0.4, 1.2] µs → 0.66–2.13 |
| A + B | [−0.1, 3.7] | [−0.1, 3.7] | [−3, 126] | A, plus B in [−0.5, 1.6]: U is record 2's serving shrink; L is the burst landing on the partial stores and the combine |
| C | [−0.2, 2.2] | [−0.2, 2.2] | [−7, 75] | U = the equal-work GEMV gap, less one slice's compute; about 0 if all slices land in one latency |
| **A + B + C** | **[−0.3, 5.9]** | [−0.3, 5.9] | **[−10, 201]** | additive; A and C sit on one serial chain, B upstream |

**Diagnostic predictions** (MODEL, median over launches):

- A: on the last-ending CTA, 6 → 7 drops from 2.5–3.4 to ≤ 1.2 µs.
- C: wo_a's 4 → 5 drops by [0, 2.9] µs from 5.3–5.9.
- A + B: the median mark 10 moves by [−0.5, +2.0] µs, positive meaning earlier.
- S: no span prediction; its stamps feed the gather decision below.

**Pass rule** (same bar as record 6: 5.0 µs a launch, k = 35, 34.0 µs/step per µs):

- **SUPPORTED:**
    - A + B + C saves ≥ 5.0 µs at ratio 2 and ratio 1 (136K), each 95% bootstrap lower bound > 3.0;
    - every arm is bitwise equal to v0 at every point: `out`, `orot`, `z`, SWA cache and mHC outputs, fresh caches;
    - v0's SASS is byte-identical to main.
- **REJECTED:** both upper bounds < 5.0.
- **INCONCLUSIVE:** otherwise.
- Each arm is graded against its own row in the ledger.
- **Mutants**, each a completed equality failure:
    - A-mutant: stages tile j0 + G instead of j0 + 2G in its third slot.
    - C-mutant: warp w loads the slice of warp (w + 1) mod 8.
- B only moves when bytes are issued, so it has no output mutant; its evidence is marks 9 / 10 and the span.

**What would open a gather-specific lever** (9 → 10 is 9.2–11.0 µs against 2.75 demonstrated without the front half; a lever must remove ≥ 5.0 µs of the 6.4–8.3 excess). Without one of these outcomes, the gather stays closed after record 6:

1. **Contention.**
    - Evidence:
        - NCU PM-sampled `dram__throughput` ≥ 70% of peak for ≥ 3 µs inside 15.7–25.6 µs (ratio 2, 136K, `--cache-control none --clock-control none`);
        - **and** A + B moves the median mark 10 earlier by ≥ 2.0 µs, CI lower > 1.0, with equality.
    - Lever: the issue schedule of every weight stream around the gather, sized by that mark-10 move.
2. **Gather latency.**
    - Evidence:
        - S shows the load-and-convert segment ≥ 5.0 µs at the verify points;
        - **and** DRAM ≤ 40% in that window.
    - Lever: record locality (page and TLB spread of the 64 records), sized against the 2.75 µs demonstrated without the front half.
3. **A dependency wait.**
    - Evidence: S shows the SWA-insert wait or the all-Q wait ≥ 5.0 µs past mark 9 at the verify points.
    - Lever: that wait's producer — the insert CTA's position after its mHC task, or the all-512-tile Q count. Sized by the stamp.
4. **Instruction fetch.**
    - Evidence: NCU `no_instruction` stalls ≥ 20% of `mla_task`'s sampled stalls in v0.
    - Lever: code size and layout.

**Next links:**

- **Only if SUPPORTED:** a paired e2e A/B on 4×H200, with the gsm8k gate and the long-context gate.
- **Either way:** the S stamps and the gather decision above.

**Logistics:** no rental of its own. The pack rides on the next node that is up for other work (the NCU host or a 1×H200), in ≤ 10 GPU-min.

**Raw evidence to keep:**

- the slice logs and per-CTA `.npz`;
- the pack sha;
- the per-arm resources and SASS;
- the equality and mutant logs.

### Record 7 result — run 35, 1×H200, 2026-11-02: REJECTED; no gather lever opens on stamps

Evidence: [raw logs and CPU regrade](../../reports/data/attn-rec7-run35-2026-11-02/README.md).
Pack `cb1f8433…`, source `acdd53566` (measurement branch `si-attn/rec7-slice`). Each arm is its own module.
Every value is MEASURED, in µs a launch, as saving = v0 − arm with 95% bootstrap CIs, from 200 interleaved
read-flushed marked launches and 200 unmarked graph replays per arm and point. Integer-ns subtraction is used
on the node and in the CPU regrade.

| Arm | Ratio 2, 136K | Ratio 1, 136K | Ratio 2, 32K | Ratio 0 | Frozen [L, U] | Grade |
| --- | --- | --- | --- | --- | --- | --- |
| A | −1.776 [−1.936, −1.664] | −2.240 | −2.016 | −1.120 | [0.4, 2.1] | missed |
| A + B | −2.256 | −2.656 | −2.624 | −1.648 | [−0.1, 3.7] | missed |
| C | +0.240 [+0.096, +0.416] | +0.608 | +0.480 | +0.704 | [−0.2, 2.2] | held |
| **A + B + C** | **−2.160 [−2.304, −2.000]** | **−1.120 [−1.360, −1.024]** | −1.024 | −1.280 | [−0.3, 5.9] | missed |
| S (stamps) | +0.032 | −0.288 | −0.352 | −0.160 | — | stamp cost |

- **Verdict: REJECTED.** Both 136K upper bounds are below 5.0. The on-node verdict matches.
- **Unmarked and marked agree within ±0.5 µs:** A + B + C unmarked is −1.952 / −0.784 / −0.816 / −1.376.
- **Equality and mutants:** all 24 arm-point equality checks PASS (out, orot, z, SWA cache, mHC outputs). mut_a fails on `out`; mut_c fails on `z` and `out`.
- **Resources (H200):** A arms run with 222,352 B dynamic smem and 175 registers; C and v0 with 205,984 B and 177. All arms run 1 block a SM with 0 local bytes. These are smaller code and register changes than record 6's.
- **What A did:**
    - Its target barely moved. The last-ending CTA's 6 → 7 went from 1.73–2.80 to 1.76–1.98 µs; the prediction was ≤ 1.2 (missed).
    - It delayed the gather. The MLA median mark 10 lands 2.6–2.8 µs later at the verify points (25.2–25.3 → 27.8–28.1) and 1.6 µs later at ratio 0.
    - v0 issues the same wo_b DRAM bytes at the same point as an L2 prefetch. So the extra cost comes with the bulk L2 → SM fills landing inside the gather window, not with extra DRAM bytes. This attribution is MODEL; nothing measured separates fill traffic from completion handling.
- **What B did:**
    - Deferring the non-MLA CTAs' copies until the gathers land recovered 1.4–1.7 µs of mark 10.
    - It still left mark 10 1.1–1.3 µs later than v0, with no explained cause. Candidates: 72 CTAs polling one counter, and the wo_a copies moving into the combine window.
- **What C did:** wo_a's 4 → 5 dropped 0.35–0.45 µs and the span 0.24–0.70 µs. That is inside its interval, but at 34.0 µs/step per µs it is 8–24 µs/step (MODEL), below the 170 µs/step bar. **Not admitted.**

**Arm S: the MLA gather step split** (mark 9 → 10, median over MLA CTAs; ratio 2 136K / ratio 1 136K / ratio 2 32K / ratio 0):

| Insert wait | Gather + convert | All-Q wait | Q load | RoPE |
| --- | --- | --- | --- | --- |
| 0.86 / 0.54 / 0.51 / 0.45 | **6.14 / 6.18 / 6.18 / 6.88** | 0.26 / 0.26 / 0.26 / 0.26 | 1.25 / 1.31 / 1.31 / 1.28 | 1.06 / 0.90 / 0.85 / 0.99 |

The gather loads and their conversion are about two thirds of the 9.2–9.4 µs step. The dependency waits are under 1 µs.

**Gather levers, against this record's frozen criteria:**

1. **Contention: not met on stamps.** A + B moved the median mark 10 1.1–1.3 µs *later*, not ≥ 2.0 µs earlier.
    - A alone shows the gather is sensitive to in-window copy traffic (+2.6–2.8 µs).
    - The DRAM half (PM-sampled `dram__throughput` ≥ 70%) needs NCU.
2. **Gather latency: stamp half met.** Gather + convert is 6.1–6.2 µs at the verify points, ≥ 5.0.
    - It opens only if NCU shows DRAM ≤ 40% in that window.
    - A lever would have to bring this segment to ≤ 1.2 µs. The only reference is run 10's 2.75 µs for the whole step without the front half, from a different harness.
3. **Dependency waits: closed.** The insert wait is 0.45–0.86 µs and the all-Q wait 0.26, both far below 5.0.
4. **Instruction fetch:** NCU only.

**No gather lever opens. The attention launch is closed to further in-kernel work until NCU decides lever 2 (or 1).**
Not run: e2e, gsm8k, long-context gate. No serving code or default changed.

## 8. The attention launch prefetches the next MoE's shared-expert weights into L2 (frozen 2026-11-02, before any GPU)

**Question.** In serving, the shared expert is stock Humming W8A16 (gate_up + down) on a side stream. It reads about 10 MB of weights per layer per rank from DRAM in the same window where `w13_ring` needs bandwidth and SMs. If the attention launch pulls those weights into L2 first, does the layer get shorter, without slowing attention?

- Brief: coordinator, user-approved 2026-11-02.
- Grep: nothing prefetches these weights today (`moe_gemm`, the MoE glue, `deepseek_v41`).
- Upstream vllm#64893 prefetches the four shared tensors from inside its own MoE kernel, before `griddepcontrol.wait`. Our shared expert is stock Humming with no PDL hook, so the launch before it, attention, is the place to issue.

**Part and term** (optimization-rules.md §1):

- Part: verification. Term: the MoE layer span inside `T_verify`.
- Side effect: the attention span of the same layer. AL and the draft graph are unchanged; the drafter's layers are out of scope.

**Headroom row:** routed + shared MoE layers, the w13_ring fixed cost (moe_gemm CLAIMS §2).

- Serving: routes ready → Humming W13 end is 11.9–12.3 µs, and Humming end → w13_ring end is 28.6–29.5 µs in all four traces (MEASURED, runs 24/27).
- "Humming not blocked" (order B) is worth [0, 3.6] µs/layer (MODEL from MEASURED B; moe_gemm CLAIMS, family close).
- B still read the shared bytes from DRAM inside the window, and it pushed the prenorm into the ring's window. This lever does neither, so B does not cap it.
- This is not an attention-speed lever; record 7's closure of in-kernel attention work stands.

### Bytes and windows

All MODEL unless labelled.

| Quantity | Value | Source |
| --- | --- | --- |
| Shared expert, per layer per rank | 10,137,600 B: gate_up 1280 × 5120 + down 5120 × 640, MXFP8 + e8m0 (×33/32) | MODEL; the harness prints Humming's actual storage bytes |
| Attention weights, per launch | 39,739,392 B: wqkv 9.46 MB, wq_b 10.81 MB, wo_a 8.65 MB, wo_b 10.81 MB | back_half.cu tile constants |
| Attention launch at 32K | 55.78 µs unmarked, so 0.71 TB/s for its weights | MEASURED run 29a |
| Attention stages at 32K | front 18.94, MLA 12.29, combine 4.86, wo_a 5.63, wo_b 6.91 µs | MEASURED run 29a |
| wo_b stage | 10.81 MB in 6.91 µs = 1.56 TB/s, leaving ≥ 2.4 TB/s of 4.04 unused | MODEL from MEASURED |
| Boundary after attention (fused AR + mHC, M = 6) | 10.66 µs | MEASURED Y1, 4×H200 |
| Humming W13 start in serving | 7.7 µs before routes ready, i.e. at MoE start; it then runs 19.6–19.9 µs beside the router and prenorm | MEASURED runs 24/27 |
| L2 | 50 MB in two partitions. Effective capacity for lines read by all SMs is taken as [25, 50] MB, because the partition-local caching of shared lines is not documented | EXTERNAL (capacity) + MODEL (range) |

### Design

**Q1. Where to issue. Choice: in `back_half.cu`, after the CTA's own wo_b batch has landed.**

- Thread 0 of each CTA issues `cp.async.bulk.prefetch.L2` for its 1/G slice of each of the four shared tensors (16-B aligned pieces of ≤ 32 KB) right after its `mbar_wait` on the wo_b batch.
- Each CTA has exactly one wo_b batch at G = 132.
- After this point the CTA reads no more weights, and the MLA gather is long over.
- Rejected:
    - **Issue at MLA end (`issue_weights`):** it would compete with the wo_a and wo_b copies, which are on the path; record 7 found the last CTA's wo_b landing 2.5–3.4 µs after z. It would also leave more attention traffic behind the prefetched lines.
    - **A side-stream kernel at attention start:** it would land in the front half and the gather. Records 2 and 7 MEASURED early weight issue costing the gather 1.6–2.8 µs (mark 10 later). It also adds a fork/join edge per layer.
    - **`evict_first` on attention's weight streams:** after the late issue point almost no attention traffic follows, so it would protect nothing. It would also put wo_b's own L2 prefetch at risk.
- **Lead time before Humming's first read (serving):** the rest of the wo_b GEMV and the launch tail, plus the boundary (10.66) and MoE start, so ≥ 12 µs. Landing 10.14 MB at the ≥ 2.4 TB/s left over takes ≤ 4.2 µs.
- **Interference left:** CTAs that finish early prefetch while the 3-tile wo_b CTAs finish. Those CTAs' wo_b bytes were already prefetched into L2 at MLA end, so they mostly hit. Attention tail cost: MODEL [0, 0.5] µs.

**Q2. Residency.**

- **Before Humming's W13 reads**, the lines that pass through L2 after issue are:
    - laggard wo_b tiles, ≤ 10.8 MB, mostly already resident;
    - boundary state, about 2.2 MB: fn fp32 1.97 MB plus the residual;
    - the router gate, about 2.6 MB (bf16 assumed).

  That is ≤ 16 MB. MODEL: the gate_up lines survive at either capacity under LRU-like replacement.
- **Humming's down weights** are read after its act, ≈ 20 µs into the MoE.
    - By then the ring's routed stream (D̄ 22.48 × 4.70 MB, at about 2 TB/s from routes ready at ≈ 9.8 µs) has added about 20 MB, so about 36 MB in all.
    - MODEL: they survive at 50 MB and are evicted at 25 MB.
- So the plain prefetch is predicted to keep gate_up (6.76 MB). Down (3.38 MB) is uncertain.
- **Diagnostic arm `on_last`:** the same prefetch with a `createpolicy.fractional.L2::evict_last` cache hint.
    - Risk: if the hint takes effect without a persisting set-aside, each layer's evict_last lines may outlive their use and pile up across layers. That would show as attention or MoE regressions over 40 layers.
    - The harness keeps the default persisting limit (0), as serving does.

**Q3. Saving.** In serving, the prefetch shortens Humming by turning its DRAM reads into L2 hits, and takes 10.14 MB out of the MoE window.

- Prenorm order is unchanged (unlike B), so the 16 prenorm CTAs still delay Humming's last CTAs until about 9.6 µs. Humming's end can move by at most its own work after that point.

### Arms

Each arm is its own translation unit, selected by `-D BH_L2SH`.

| Arm | Build | What it does |
| --- | --- | --- |
| `off` | `BH_L2SH=0` | Production. Its SASS must be byte-identical to main's. |
| `on` | `BH_L2SH=1` | Plain prefetch at the late point. **Decision arm.** |
| `on_last` | `BH_L2SH=2` | `on` plus the evict_last hint. Diagnostic. |
| `on0` | `on`'s binary, zero bytes | Control: same SASS, no prefetch. Separates code-size effects from the prefetch. |
| `warm` | `off`, plus one read kernel over the four shared tensors right before the MoE fork, outside the MoE span | Upper bound: lines resident at MoE start. |

No serving glue is built in this record. Serving would hand the decoder layer's shared `gate_up_proj` / `down_proj` Humming tensors to the attention module at load, behind an opt-in `SUPERINFER_ATTN_L2_SHARED`, and only after this harness passes.

### Harness

1×H200, one CUDA graph per arm. The base is the route-replay r2 / D-sweep harness: 40 layers, each with its own cold weights, E = 64, recorded run-26 routes.

**Per layer:**

1. **Attention:** the real attention launch (front + back half, mHC stats on), 6 rows, ratio 1. Fixtures are `check_back_half.make_inputs` / `make_front` with this layer's own weights: SWA window 128 plus top-512 compressed. Their KV caches are small (≈1–2 MB), so the gather runs warmer than in serving; F3 is checked again in serving marks.
2. **Boundary stand-in:** a 10 µs device spin (Y1's 10.66 MEASURED) plus this layer's fn read. TP = 1 has no all-reduce.
3. **MoE**, forked at its input:
    - side stream: the stock Humming shared expert at the real shapes (gate_up 1280 × 5120, down 5120 × 640), act, down;
    - prenorm stream: DeepGEMM `tf32_hc_prenorm_gemm` over this layer's fn, as serving's mhc_stream does;
    - main stream: a gate GEMM stand-in (6 × 5120 × 256 bf16), the recorded route copy, then the serving ring kernels (mode 0);
    - join by the add.

**Timing:**

- 256 MB read flush before every replay.
- 10 blocks. Arm order rotates by block and reverses on odd blocks (ABBA).
- Per block and arm: 20 timed replays (CUDA events, full graph µs/layer) and 4 profiled replays (CUPTI kernel records). The profiled replays give per layer:
    - the attention span (attention kernel);
    - the MoE span (first MoE kernel start → join end);
    - Humming W13 and down durations;
    - the w13_ring segment.

**Paired statistic:** per block, the median difference against `off`; 95% t interval over the 10 blocks.

### Predictions

MODEL, µs/layer, positive = faster than `off`.

| Quantity | `on` | `warm` | Basis |
| --- | --- | --- | --- |
| **Layer (full graph ÷ 40)** | **[0.5, 6.6]** | n/a (its read kernel is in the graph) | U = 3.6 (B bound) + 2.04 (gate_up 6.76 MB at 3.32 TB/s) + 1.02 (down 3.38 MB). L = half of the gate_up bytes term, minus the [0, 0.5] attention tail. |
| MoE span | [1.0, 6.6] | [1.5, 7.0] | as above, without the attention tail |
| Attention span | [−0.5, 0] | 0 | Q1 interference |
| Humming W13 duration | [1.5, 7] shorter | [2, 8] shorter | harness Humming 11.0 µs cold (MEASURED, runs 18/23); L2 hits replace DRAM latency |

- **Step (MODEL):** 40 target layers × [0.5, 6.6] → [20, 256] µs per verify step, using k = 40 at L and 38.8 at U (amd #35 DAG).
- **e2e (MODEL):** at 7.923 ms per draft step (run 29), +0.25% to +3.3% tok/s, AL unchanged.
- The bar (170 µs/step, 4.4 µs/layer) lies inside the interval.

### Gate

Graded once, in this order.

1. **INVALID:**
    - `on`, `on_last` or `on0` outputs are not bitwise equal to `off` over the 40-layer chain (final hidden state, every attention output);
    - the comparator fails to flag a one-bit perturbed copy;
    - `off`'s SASS differs from main;
    - fewer than 10 complete blocks.
2. **Premise falsifiers** (each is a STOP, reported as such):
    - **F1, L2 helps Humming:** `warm` Humming W13 is shorter than `off` by ≥ 1.0 µs (CI lower). Otherwise L2 residency cannot be the lever.
    - **F2, residency:** `on` recovers ≥ 50% of `warm`'s Humming W13 reduction. Otherwise the plain prefetch lines are lost; `on_last` is reported as the follow-up.
    - **F3, quiet issue point:** `on` attention span − `off` ≤ +0.5 µs (CI upper). `on0` − `off` is reported for the code-size share.
    - **F4, down survives** (diagnostic): `on` recovers ≥ 50% of `warm`'s Humming down reduction. Q2 predicts a fail at 25 MB effective and a pass at 50 MB.
3. **Decision, on the layer quantity for `on`:**
    - **SUPPORTED:** estimate ≥ 4.4, CI lower > 0, CI intersects [0.4, 7.9], and half-width ≤ 2.2. Next link: serving marks.
    - **BELOW BAR:** CI lower > 0, but the estimate is < 4.4. The coordinator rules whether it ships as a free lever under §1.3.
    - **REJECTED:** CI lower ≤ 0, or F3 fails.

### Six principles (§3), for the changed launch and for Humming

| Principle | Applies | Metric | Before → after (predicted) |
| --- | --- | --- | --- |
| 3.1 bytes | yes | DRAM bytes per layer. NCU is not available on the rented node, so the Humming durations are the proxy. | Unchanged in total: 10.14 MB moves from Humming to the attention launch. A loss of residency would show as a re-read (F2). |
| 3.2 L2 | **the lever** | warm vs off vs on Humming durations, cold-flushed per replay | Humming W13 −[1.5, 7] µs |
| 3.3 banks | no | no smem use | — |
| 3.4 in flight and residency | yes | marks 7 → 8 per CTA, attention span | No new kernel and no co-residency change |
| 3.5 instructions | yes | SASS instruction count, registers, STL/LDL per arm | `off` identical to main. `on` adds about 30–60 instructions on thread 0 only, after the inner loops; registers ≤ 177, no spills. |
| 3.6 launches | yes | graph nodes | `on`: none added. `warm`: one (harness only). |

**Not run in this record:** serving glue, serving marks, e2e, gsm8k, long-context gate. TP4 (all-reduce in the boundary) and the drafter are not covered by the harness.

### Record 8 amendments, 2026-11-02, before any GPU data (pack README)

1. **Equality scope.**
    - The 40-layer chain is not deterministic even off vs off: Humming / ring atomics (MEASURED locally, and again in run 39).
    - Equality is checked instead on:
        - every layer's attention launch, run eagerly on identical inputs (out, SWA cache, mHC outputs), each arm's binary bitwise against `off`'s;
        - layer 0 inside each arm's graph.
    - The comparator must flag a one-bit flip.
2. **Instruction count: missed.** Predicted +30–60. MEASURED SM90: `on` +120 (9392), `on_last` +136 (9408). Registers 177, stack 0, no STL/LDL.
3. **Coordinator ruling for BELOW BAR** (superinfer-57, 2026-11-02): DEFAULT-ON CANDIDATE if F1–F3 pass and both the layer CI and the MoE-span CI have lower bounds > 0. `on_last` stays diagnostic.
4. **Boundary spin:** 19,800 cycles.

### Record 8 result — run 39, 1×H200, 2026-11-02: STOP (F1), and F3 fails

Evidence: [run 39 data](../../reports/data/attn-rec8-run39-2026-11-02/README.md). 10 ABBA blocks, paired against `off`; positive = faster. All values MEASURED.

- **Equality PASS** for every arm, and the comparator caught its one-bit flip.
- **Shared storage:** 10,137,600 B per layer, equal to the MODEL.

**Medians per arm** (µs):

| Arm | Layer | Attention | MoE span | Humming W13 | Humming down | w13_ring |
| --- | --- | --- | --- | --- | --- | --- |
| off | 170.80 | 54.06 | 81.36 | 19.74 | 6.54 | 39.19 |
| on | 172.78 | 56.09 | 81.36 | 19.39 | 6.54 | 38.93 |
| on_last | 172.39 | 55.78 | 81.00 | 19.41 | 5.57 | 38.92 |
| on0 | 171.91 | 54.85 | 81.27 | 19.78 | 6.58 | 39.14 |
| warm | 231.21 (includes its read kernel) | 54.01 | 83.50 | 19.55 | 6.59 | 41.53 |

**Paired savings against `off`** (µs/layer, 95% t):

| Quantity | on | on_last | on0 | warm | MODEL for `on` |
| --- | --- | --- | --- | --- | --- |
| Layer | **−1.965 [−2.340, −1.590]** | −1.691 [−2.089, −1.293] | −1.094 [−1.503, −0.684] | n/a | [0.5, 6.6] |
| MoE span | +0.470 [+0.110, +0.831] | +0.616 [+0.324, +0.909] | +0.142 [−0.224, +0.509] | −1.936 [−2.429, −1.443] | [1.0, 6.6] |
| Attention | −2.096 [−2.201, −1.991] | −1.714 [−1.812, −1.615] | −0.824 [−0.928, −0.720] | +0.016 | [−0.5, 0] |
| Humming W13 | +0.333 [+0.293, +0.372] | +0.329 | −0.058 | **+0.182 [+0.124, +0.241]** | [1.5, 7] (warm [2, 8]) |
| Humming down | +0.010 | **+0.966 [+0.934, +0.998]** | −0.011 | −0.019 | — |

**Falsifiers:**

- **F1 FAIL:** warm Humming W13 is only +0.18 µs faster (CI lower +0.124, needed ≥ 1.0).
- **F2 PASS:** formally passes (+0.333 of +0.182), but on an F1 that failed.
- **F3 FAIL:** attention slower by up to +2.201 µs (CI upper).
- **F4 FAIL:** with the plain prefetch, down gains nothing; with `on_last` it gains +0.97 µs.

**What it shows:**

- **Humming's W13 time is not DRAM time.** With all 6.76 MB resident, W13 still takes 19.4–19.7 µs, which is 0.34 TB/s (MODEL from MEASURED). The MODEL assumed its duration came from cold reads; that is the bytes assumption, and it is wrong.
    - The 4070 had shown −7.65 µs for warm. On a bandwidth-starved SM89 the bytes do matter. That proxy does not transfer.
    - What sets Humming's 19.5 µs has to come from somewhere else: its co-residency with w13_ring, its latency or occupancy at M = 6, or its wave shape.
- **The issue point is not quiet.** `on0` (same binary, zero bytes) already costs 0.82 µs of attention through code and layout. The prefetch traffic adds about 1.27 µs on top: −2.096 − (−0.824), MODEL from MEASURED.
- **`warm`'s read before the MoE costs the ring 2.3 µs.** w13_ring −2.29 [−2.51, −2.07]. Unexplained; not pursued.
- **`on_last`** keeps down resident (+0.97 µs), as Q2 predicted for the late reads, but that is not enough to matter.

**Decision.**

- STOP under the frozen gate. The BELOW-BAR ruling does not apply, because F1 and F3 failed.
- No serving glue. The `BH_L2SH` arms stay on branch `si-attn/rec8-l2-shared` (`11e0a63ce`, c10 headers only), unmerged.
- Not run: e2e, gsm8k, long-context gate.
