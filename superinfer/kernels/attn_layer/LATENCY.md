# Non-indexer attention layer: the path to about 24 µs

This covers the 32 attention layers without a compressor or indexer at decode, M = 6, on H200 at TP4. They run as one launch (`back_half.cu` with the front half, `SUPERINFER_ATTN_LAYER=1`).

| | µs per layer | Source |
| --- | --- | --- |
| Serving, 6c, about 156K context | 48.6 | MEASURED, nsys kernel duration (`../../reports/data/h200-floor-2026-10-29/window_kernels.6c.txt`, window 46) |
| Standalone, synthetic inputs, cold L2: in-kernel span | 40.96 | MEASURED, run 11 J10 timeline (`../../reports/data/si-attn-latency-2026-10-29/j10_fp_check.log`, ratio 0, `early_weights 0, front 1`) |
| Standalone, cold L2: graph replay p50 | 46.62 | MEASURED, same log |
| Chain floor | 12 | MODEL, six hand-offs and two dependent HBM round trips (`../../reports/h200-floor-2026-10-29.md`) |
| Target | about 24 | about 2× the chain floor |

Weights are not the limit:

- A layer's weights are 38.6 MB.
- MODEL: at 4.8 TB/s that is 8.0 µs, about 20% of the 40.96 µs span.
- MEASURED (J10): prefetching wo_a / wo_b into L2 right after fused_wqa_wkv moves the layer by ±1 µs.

The time goes to three things instead:

- each CTA loading a stage's operands and only then computing on them;
- every stage waiting for the previous stage's slowest CTA;
- the grid-wide hand-offs.

## 1. Where the 40.96 µs go

The figures are median-CTA marks from J10, ratio 0. Each Δ is the step from the previous median, all MEASURED.

GEMV compute (MODEL):

- On H200 the wo_b stage takes 1.69 µs per CTA for the median CTA's 2 tiles of 16 × 2048 (MEASURED). That is 0.85 µs per tile of eight 32-groups, so about 0.10 µs per group step.
- The 4070 gives the same per-clock rate: 200 cycles per group step (`gemv_runs.log`). At 1.98 GHz that is 0.10 µs.

| Stage (marks) | Median at | Δ | Compute in Δ (MODEL) | The rest |
| --- | --- | --- | --- | --- |
| fused_wqa_wkv, 1 tile of 16 × 5120 per CTA | 7.94 | 7.94 | 2.1 (20 steps) | 5.8 of load then compute. The last CTA is at 10.24. |
| F1 barrier, q norm, wq_b (4 tiles of 16 × 1280) | 15.10 | 7.16 | 2.1 (20 steps) | 2.3 waiting for the last F1 CTA, plus the norm and the wq_b copy. The last CTA is at 19.71. |
| MLA start | 15.36 | 0.26 | | |
| SWA record, K gather, **wait for the last wq_b tile**, Q load and RoPE (mark "KV gathered") | 22.98 | 7.62 | | 3.27 after the last wq_b tile (19.71) |
| QK, PV | 24.64 | 1.66 | 1.66 | |
| partials stored | 26.75 | 2.11 | | global store and fence |
| combine-inputs barrier | 27.84 | 1.09 | | hand-off |
| combine | 29.95 | 2.11 | about 1 | partials reloaded from L2 |
| wo_a input barrier | 31.42 | 1.47 | | hand-off |
| wo_a, 1 tile of 16 × 4096 | 35.46 | 4.04 | 1.7 (16 steps) | about 2.3 loading the activation after the barrier |
| z barrier | 36.35 | 0.89 | | hand-off |
| wo_b weights into smem | 38.66 | 2.31 | | copy issued only after z |
| wo_b tiles | 40.96 | 2.30 | 1.7 (2 tiles); 2.5 on the 3-tile CTAs | The last CTA is at 42.24. |

MODEL roll-up of the median path:

| Bucket | µs |
| --- | --- |
| GEMV math | about 7.6 |
| MLA and combine math | about 2.7 |
| Waiting for the slowest CTA (F1 2.3, wq_b 4.6) | about 6.9 |
| Hand-off barriers | 3.5 |
| Loads that wait for a barrier or that the compute waits for | about 17 |
| Total | 40.96 |

The "KV gathered" mark comes after the wait for all 512 wq_b tiles. So its 7.6 µs is mostly the wq_b tail, not KV traffic. J10 agrees: with the early prefetch, that step went from 7.71 to 6.10 µs, and the layer did not move. **Withdrawn, see §4:** with the tail removed, the step still takes 7.6–8.2 µs.

## 2. Changes, each with a bound and the measurement that confirms it

### I1. Remove the F1 and wq_b tails: about −4 µs, exact

The 12 MLA CTAs (`b < nA`) all hold fused_wqa_wkv tiles. In the code, each one runs `mla_keys` before it issues its F1 copy. That is a cold top-k load plus a block-table load.

- That resolve took 5.31 µs on its own cold (MEASURED, `../../reports/data/h200-runs-2026-10-29/run10/j7n/front_check2.log`, the front-0 timeline, "MLA: key indices set").
- If it delays those 12 CTAs' F1 tiles, they finish F1 last (10.24 against the 7.94 median), and every CTA's wq_b waits on them.
- Their wq_b tiles then finish last too (19.71 against 15.10), and every MLA task waits for all 512.

The fix: issue the F1 copy first, or put the 112 F1 tiles on CTAs `nA..` (there are 120).

- MODEL: the F1 last CTA comes down to median + 0.5 µs (−1.8), and the wq_b last CTA to median + 0.6 µs (−4.0). The MLA hangs off the last wq_b tile, so the path drops about 4 µs.
- Measurement: H200 timeline with a per-CTA row for marks 15 and 16 (MLA CTAs against the rest), before and after the reorder.
- This is a hypothesis from the code. The local 4070 is shared and cannot time it.

### I2. Overlap loads with compute inside each stage: about −8 µs, exact

- **F1:** split the tile into 4 K-chunks with one mbarrier each, and compute chunk i while chunk i+1 lands.
    - MODEL: 9.2 MB at 4.8 TB/s is 1.9 µs, plus about 1 µs to the first byte, plus 0.5 µs for the last chunk's math. That is about 3.4 µs against 7.94 (−4.5).
- **wo_b:** issue its 2–3 tile copies when wo_a starts, not after z.
    - Shared memory: 64 KB for the wo_a tile and 96 KB for wo_b, while the MLA region is free.
    - MODEL: −2.3 µs, which is the whole "wo_b weights into smem" step.
- **wo_a:** load its activation per head as each head's combine lands, using per-head counters instead of per-8-head.
    - MODEL: about −1.2 µs of the roughly 2.3 µs load.
- Measurement: H200 timeline with new marks for F1 chunk 0 landing and for the wo_b copy issue.
    - Pass: F1 ≤ 4 µs cold, and the "wo_b weights into smem" step ≤ 0.3 µs.

### I3. Fewer grid-wide hand-offs: about −3 µs

- **MLA → combine, ticket:** the token's last MLA chunk-CTA combines that token from partials still hot in L2. This removes the combine-inputs barrier (1.09) and one partial reload.
    - MODEL: −1.5 to −2.5 µs, exact.
- **z → wo_b, per chunk:** wo_b waits on per-z-tile counters in K order, so the accumulation order is unchanged.
    - MODEL: −0.9 µs (the z barrier), plus some overlap with the wo_a tail.
- **wq_b → MLA, per head** (MLA starting on finished wq_b tiles):
    - Order the wq_b tiles head-major, so heads finish in rounds, and run QK per head group as it lands.
    - Bound: it overlaps at most the 1.66 µs of QK and PV with the last round, so MODEL ≤ −1.2.
    - Most of the tail it would hide is I1's, so it comes after I1.
- **F1 → wq_b stays.** The q RMSNorm needs the whole row. Applying 1/rms after wq_b would move a bf16 rounding away from vLLM's math, so it is a last resort only.
- Measurement: the barrier marks ("combine: inputs ready" and "all of z ready") disappear, and so does the time between them.

### I4. GEMV instruction rate and tensor cores: about −1.2 µs

Measured on the 4070 (`gemv_runs.log`, `gemv_sass_group_ops.txt`, the kernel's own `gemv_tile` loop):

- One warp's 32-group step is about 58 SASS instructions:
    - 2 HMMA;
    - 33 for the e4m3 → bf16 conversion (17 F2FP + 16 HADD2);
    - 9 LDS;
    - the rest for the scale and addressing.
- HMMA is 3% of the issue. The tensor cores are not what limits this. wgmma would remove only the HMMA and the B-fragment loads.

Two changes keep W8A16's products unchanged:

| Change | Why it keeps the math | Gain (MEASURED 4070) |
| --- | --- | --- |
| f16 mma: e4m3 → f16 is exact with one cvt per pair | A bf16 activation is exact in f16 if it is 0 or 2^-17 ≤ \|a\| ≤ 65504. Each CTA already loads the whole activation, so a per-stage range check can fall back to the bf16 path when it fails. | −13%: 1248 → 1091 cycles at K = 1280 |
| 16 warps instead of 8 | The loop is limited by its dependency chain at 2 warps per SMSP: 2 CTAs per SM give 1.49× the throughput (1673 cycles per CTA with two, against 1248 with one). | −10%: 2211 → 1989 cycles at K = 2560 |
| Both | | −16%: 1853 cycles |

- MODEL: 16% of the 7.6 µs of GEMV math on the path is about −1.2 µs.
- Balancing the 3-against-2 wo_b tiles (split the 56 third tiles along K) is worth about −0.6 µs more.
- Measurement: H200 GEMV marks (the "wo_a tile done" step and the wo_b tiles) against the same build without the change.

### I5. The edge outside the kernel: up to −5.7 µs a launch

- MEASURED: graph replay p50 minus the in-kernel span is 46.62 − 40.96 = 5.7 µs cold, and 41.02 − 33.66 = 7.4 µs warm (J10).
- In serving, 48.6 µs is the kernel's own duration, so the edge shows up as a gap before the kernel.
- Measurement: J8b's graph-level trace gives the idle time before `back_half_kernel`.
- If it is at least 2 µs, use programmatic dependent launch. The prologue (mbarrier init, key resolve, first copy issue) runs before `griddepcontrol.wait`, and the first read of `hidden_states` comes after it. MODEL: at most the gap.

### I6. The unexplained 7.6 µs in serving: attribute it first

- Serving takes 48.6 µs, against 40.96 standalone cold.
- Candidates:
    - real context: the top-512 compressed keys and the SWA keys spread over a cache of about 156K positions (DRAM pages, TLB);
    - the real weights.
- Measurement: the standalone timeline at the serving shape (large paged caches, real top-k spread), or one prof dump from a serving step.
- Until this is attributed, the roll-up below covers only the standalone 40.96.

## 3. Roll-up and order

MODEL, starting from the 40.96 µs in-kernel cold span:

| Change | µs |
| --- | --- |
| I1 | −4.0 |
| I2 | −8.0 |
| I3 | −3.0 |
| I4 | −1.2 |
| Result | about 24.8 in-kernel |

- Add I5 (whatever part of the edge PDL hides) and I6 (the serving-only 7.6 µs) on top. So about 24 µs in serving is reachable on this MODEL only if I6 turns out to sit inside the stages that I1 and I2 shorten.
- None of I1–I3 changes numerics. I4's f16 path does not either, as long as its range check holds.

Order, each item behind a launch parameter so that one build times every variant:

1. I1, and in the same H200 job the I6 attribution and a J8b-style trace for I5.
2. I2 for F1, then I2 for wo_b and wo_a.
3. I3: the ticket combine and the z streaming.
4. I4.

Each step is timed with `check_back_half.py --front --timeline` on H200. Each is kept only if the layer drops in the attention-layer harness, and the step is checked with end-to-end tok/s.

## 4. H200 results and corrections (2026-10-29)

Jobs 12 and 15 ran the I1 and I3 variants. Every variant gave bitwise variant 0's output, and none moved the layer.

`kernel+front` p50, µs, MEASURED (`../../reports/data/si-attn-latency-2026-10-29/j15_i3z_check.log`, run 12, node shared with other jobs):

| Ratio, flush | v0 | v16 (insert CTA without wq_b) | v32 (z streamed) | v48 (16 + 32) |
| --- | --- | --- | --- | --- |
| r0, memset | 55.04 | 54.94 | 55.04 | 55.07 |
| r2, memset | 54.37 | 54.46 | 54.50 | 54.59 |
| r2, none | 44.90 | 44.58 | 44.45 | 44.61 |

Job 12 (`j12_i1_check.log`, variants 1, 2, 4, 5) moved the layer by at most 1.4 µs.

**What the per-CTA rows showed.**

- Job 12: the "q tiles done" tail was CTA 131, the SWA-insert CTA, not the MLA CTAs. I1 as first written, which moved the key resolve, was aimed at the wrong CTA.
- Job 15, v16: the tail does leave CTA 131. The last wq_b tile comes 1.7 µs earlier: 18.18 against 19.84 at r0 memset.
- But the MLA path does not get faster, because the MLA step itself is long:

| Ratio, variant (memset) | Last wq_b tile | MLA start (mark 9) | "KV gathered" (mark 10) | Step |
| --- | --- | --- | --- | --- |
| r2, v16 | 16.90 | 17.54 | 25.09 | 7.6 |
| r0, v16 | 18.18 | 20.22 | 27.65 | 7.4 |

Q is complete before mark 9 in both rows, so the step is the K gather, plus the Q load and RoPE. Without the front half the same step takes 2.75 µs (`../../reports/data/h200-runs-2026-10-29/run10/j7n/front_check2.log`, front 0).

At r0, the MLA CTAs also reach mark 9 about 2.6 µs (per-CTA clock) after their own "q tiles done" mark. Only two shared-memory stores sit between the two marks, so this is not explained.

**Corrections to §1 and §2.**

- The "KV gathered" step is not mostly the wq_b tail. With the front half, the gather itself takes 7.4–8.2 µs, against 2.75 µs without it. That gap, about 5 µs per layer plus the 2.6 µs, is now the largest unexplained item on the MLA path.
- I1 and I3's z streaming are parked: they are bitwise-safe but gain under 2%. The variant bits stay on branch `si-attn/i1-tails`, unmerged.

**Next measurement (no fix before it).** Sub-marks inside `mla_task`:

- the SWA record wait done;
- the gather loads issued, and landed;
- the Q wait done;
- Q loaded.

Each one with and without the front half, to find which part of the 7.4–8.2 µs the front half adds.

## 5. Plan as of 2026-10-31: serving rows against the best demonstrated time

These rows compare one regular layer launch (ratio 2, front half on, M = 6) in serving and in the harness, mark by mark.

- **Serving:** MEASURED, run 17, layer 10, rank 0, `SUPERINFER_MHC_SM90=0`, so no mHC side work runs beside the launch (`../../reports/data/attn-plan-2026-10-31/run17_serving_marks.txt`, the "nomhc" sections). It ends at 47.10.
- **Harness:** MEASURED, run 16, ratio 2, front 1, S 0, memset flush (`../../reports/data/attn-plan-2026-10-31/run16_harness_marks.log`). It ends at 40.45.

That harness number is the best demonstrated time for the same work. It is optimistic: a clean (read) flush gives 44.4–45.4 (run 17, `run17_pred.log`), so part of every gap below is the flush, not serving.

Gaps are per launch. A per-step figure is the gap × 43 launches (40 target, 3 draft) over the 8,503 µs step, MODEL.

| Row | Marks | Serving | Harness | Gap | Evidence that closes it |
| --- | --- | --- | --- | --- | --- |
| A. Front half | start → median "q tiles done" | 14.08 | 14.34 | −0.3 | None: serving is at the harness. I2's chunked F1 is undemonstrated, so its target is the current time (needs a prototype). |
| B. Q hand-off | last "q tiles done" → "Q tiles ready" | 2.05 | 1.03 | 1.0 | Same as C and D. |
| C. MLA after Q | "Q tiles ready" → "partials stored" | 7.42 | 5.12 | 2.3 | Serving marks with the weight-issue variants (below). The KV gather has landed by "Q tiles ready" in serving (19.97 both), so the gather itself is off the critical path. |
| D. Combine | "partials stored" → "combine tasks done" | 7.43 | 5.12 | 2.3 | As C. The combine task is 5.6 µs a CTA in serving, against 3.5 in the harness and 2.5 without the front half. |
| E. wo_a | "combine tasks done" → "wo_a tile done" | 5.88 | 5.37 | 0.5 | None (under the ~1 µs repeat spread of these marks). |
| F. z and wo_b | "wo_a tile done" → end | 6.40 | 5.38 | 1.0 | As C, plus the wo_b batch balance (I4). |
| G. mHC side work beside the launch | — | 56.6–57.3 with it, 47.1 without (run 17) | +0.26 / +0.76 / −0.77 inside the launch (run 17 sinl) | closed by mHC-in-attention (#500) | Serving marks on today's default stack. The +0.8 is a harness number. |
| H. Edge outside the kernel | graph replay − in-kernel span | 5.7 cold (J10 harness); about 3.6 in serving (nsys run 15 vs marks run 17, different runs) | none demonstrated | ≤ 3.6, MODEL | A graph-level trace without nsys inflation, then PDL (I5) only if the edge is ≥ 2 µs. |

**Biggest row: B + C + D, about 5.6 µs a launch.** MODEL: 5.6 × 43 = 240 µs, about 2.8% of the step. The three are latency-bound steps (counter hand-offs, L2 reloads of the partials), and serving stretches each by 1–2.3 µs over the harness.

**Hypothesis.** Two weight bursts sit on that window:

- Each CTA without MLA tasks issues its wo_a copy and wo_b L2 prefetch when it passes the MLA loop, at about 14.6 µs. That is 72 CTAs, about 10.5 MB.
- The 60 MLA CTAs issue theirs at about 28 µs, about 8.7 MB, just as the combine loads its partials.

The harness flush leaves the HBM queues in another state, so the bursts would cost less there. This is a hypothesis; no measurement separates it yet.

**Measurement** (si-attn/serve-prof-main, not for merge):

- `SUPERINFER_ATTN_WEIGHT_ISSUE` bits move the copies to after the combine tasks:
    - 2: the wo_b L2 prefetch (10.5 MB, needed only at wo_b);
    - 4: the wo_a copy;
    - 6: both.
- The serving PROF hook marks layers 10 / 30 / 24 / 40 on today's default stack, once per variant.
- The harness runs `check_back_half.py --front --timeline 50 --weight-issue 0,2,4,6 --flush read`, which also checks that the outputs are equal.

**Keep rule.** A variant is kept if B + C + D shrink by more than E grows, in serving marks on layers 10 and 30, and the e2e A/B agrees. Otherwise the hypothesis is dropped, and the next candidate is the counter hand-offs themselves (I3's ticket combine, untested so far).
