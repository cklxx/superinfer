# Drafting headroom: draft graph174, run 24 (si-gemm, 2026-11-01)

optimization-rules.md §2 applied to T_draft. Template: si-moe-verify-headroom.md (same columns, verdict rule, §3 tags).

## Sources

- **MEASURED, run 24 (4×H200 TP4, default stack):** `/data/tmp/run24/pull/out/out/sbd/`.
  - Graph trace: draft graph 3175 median **1077.3 µs** over 3107 replays. Verify graph 3085 is 7086.1. Step p50 is **8196.1**.
  - Node trace: `sbdn.sqlite` (sha 94268f96 decompressed; the .gz matches its sha file). It has 60 draft launches on each of devices 0–3.
- **Parsers** (`/data/tmp/si-gemm-draft/`, outputs in `r24/`):
  - `draft_types.py` (sha 51449f96): finds the draft graph by its contents (3 back_half_kernel + 5 _gumbel_sample_kernel per launch, class 174), with process-qualified keys as in #18. si-moe validated it on a fixture and reuses it for verify.
  - `draft_phases.py` (sha a9973f05): cuts each launch at marker kernels into the phases below, so phase walls add up to the span. Inside the draft-layer phase, time is shared out with step_breakdown's category priority.
- **Rank coverage:** all 4 devices. The table shows device 0 medians; devices 1–3 agree within 1.5 µs on every phase (`r24/phases-dev{0..3}.txt`).
- **Node trace vs graph trace:** the node-trace span is 1122.4 against 1077.3 in the graph trace (+4.2%, node tracing overhead). Rows reconcile to the node span (sum 1121.8, −0.05%), which is within 5% of the graph-trace time.

**Graph174 is not only drafting.** It also runs the target's head with rejection sampling, and the next verify's input preparation. Ownership in the framework's terms:
- the target head row belongs to T_verify, its rejection kernels to acceptance;
- next-step prep belongs to T_other / verify inputs.

Both are kept here so the step is counted once; si-moe's verify table references them and does not re-add them. T_draft proper is phases 2–5: **874.2 µs node trace**.

## Table: draft graph174 per step (one launch per step)

Column key:
- (a) MEASURED run 24 µs per step: node-trace phase wall, which includes idle; the idle part is in brackets.
- (b) MODEL bytes per rank (MB), and achieved TB/s = (b) ÷ (a).
- (c) best demonstrated same work on H200: S = in serving, H = harness only.
- (d) gap = (a) − (c).
- (e) ratio (a) ÷ bytes floor, where floor = (b) ÷ 4.04 TB/s.
- (f) verdict, with the branch that fired.

| Block (owner) | (a) µs [idle] | (b) MB, TB/s | (c) best demonstrated | (d) | (e) | (f) | §3 |
| --- | ---: | --- | --- | ---: | ---: | --- | --- |
| 1. Target head + rejection (verify / acceptance) | 140.6 [11.2] | 331.0 (#470 head); GEMV 85.5 → 3.87 (96%) | head GEMV 81.9 (#470, S) | 3.6 on the GEMV | 1.72 | **STOP**: GEMV ≥ 85% of 4.04; the remaining 55 µs (AllGather 14.9, 8 sampling kernels) is < 170 | 3.6 |
| 2. Draft inputs + context KV | 123.7 [11.8] | 106.2 (main_proj 78.7 #470 + 3 × fused q_a/kv 1792×5120 FP8 27.5); 0.86 | none faster recorded (context humming 10.3 µs/call run 10 S, 10.2 now) | 0 | 4.71 | **STOP**: undemonstrated bound 123.7 − 26.3 = 97 < 170 | 3.4, 3.6 |
| 3. Draft attention ×3 (back_half) | 154.9 | 115.8 (#470 draft attn); 0.75 | 140.6 (run 19 graph174, S) | **14.3** | 5.40 | **STOP**: gap < 170; bound to floor 126 < 170 | 3.4, 3.5 |
| 4. Draft routed + shared MoE ×3 (dock v1; shared on side stream) | 102.1 | ≤ 241.0 (routed ≤ 15 distinct × 4.70 × 3 + shared 29.5: FP8 padded to 640 per rank, si-moe); ≤ 2.36 | busy 121.4 vs 126.5 now (run 19 S) | 5.1 | ≥ 1.71 | **STOP**: gap < 170; (e) < 2 at 15 distinct | 3.1, 3.4 |
| 5. Draft routers ×3 (LLBf16SplitK gate + topk) | 22.2 | 3.9; 0.18 | 22.5 (run 10 S) | 0 | — | **STOP**: < 170 | 3.6 |
| 6. Draft AR + mHC boundaries | 94.3 | 11.8 (mHC) | run 19 85.8 for the 3 main kernels vs 87.4 now (S) | 1.6 | — | **STOP**: < 170; the fused draft boundary is closed (draft-fast-path-audit.md, ≤ 97.65 MODEL) | 3.6 |
| 7. Draft-layer glue + idle | 12.5 [6.4] | — | — | — | — | **STOP**: < 170 | 3.6 |
| 8. Draft head (mHC post, norm, GEMV, AllGather) | 124.4 [13.4] | 331.0; GEMV 82.8 → 4.00 (99%) | 81.9 (#470, S) | 0.9 on the GEMV | 1.52 | **STOP**: GEMV ≥ 85% | 3.6 |
| 9. Markov loop ×5 (GEMV, bias, Gumbel, argmax, gather) | 239.3 [73.9] | 331.0 (replicated 66.2 MB × 5); GEMV 3.60 (89%); block 1.38 (34%) | run 10 loop 224.4 (one launch, S) | 14.9 | 2.92 | **PROTOTYPE-ONLY**, sharded variant only (below) | 3.1, 3.6 |
| 10. Next-step prep (verify inputs) | 107.8 [26.6] | — | none recorded | — | — | **STOP**: < 170 (8 swa-index groups, block tables, mqa metadata ×2) | 3.6 |
| **Sum of rows** | **1121.8** | 1472 MB | | | | span 1122.4 node / 1077.3 graph | |

**Notes on the rows:**
- In row 4 the shared expert's time is hidden behind the routed kernels on the other stream; only 1.4 µs of it is exposed (category priority).
- Distinct draft experts per layer are not measured. Five rows × top-3 gives at most 15, so (b) is an upper bound. #470 assumed 18, which cannot happen at 5 rows.
- Row 7 = glue 6.1 + idle 6.4; the 1.4 µs of exposed shared expert is counted in row 4.

**My reading of the verdict rule.** A row that meets PROTOTYPE-ONLY's bandwidth and floor tests still gets STOP when its MODEL upper bound (current − bytes floor) is under 170 µs, per rules §1.3. Rows 2, 3 and 9 (replicated) fall under this. The coordinator can overrule this reading.

**Row 9: the only row with an undemonstrated bound ≥ 170.**
- *Replicated, fused:* bound 239.3 − 81.9 = 157 µs; under the bar.
- *TP-sharded Markov head (vocab/4 per rank, 16.5 MB per position) with bias + Gumbel + argmax in one kernel and a cross-rank argmax:*
  - floor 20.5 µs, plus 5 × 3.6 µs one-shot exchange (MEASURED draft one-shot AR minimum in this trace);
  - bound ≈ **200 µs/step**, central unknown.
  - vLLM replicates the head on purpose (qwen3_dspark.py:56–58), to avoid an all-reduce plus a full-vocabulary gather per position. An argmax-only exchange avoids the gather.
- **Defects visible today (§3.6):**
  - 5 memsets + 5 memcpys inside the loop (13.1 µs MEASURED);
  - a gap of about 9 µs before each Markov GEMV;
  - the loop's 73.9 µs idle.
- **Cheapest falsifier:** a 4070 correctness check, then a 1×H200 harness of one sharded slice (5 positions in a graph, cold L2) inside a queued batch. Token ids must be bitwise equal to the stock seeded Gumbel draw.
- **Side effects:** AL unchanged if the ids are bitwise equal. One extra collective per position on all ranks.

**Draft layers as a whole** (rows 3–7, 386.0 µs, bytes floor 92 µs) would only clear 170 through a whole-layer fusion (persistent kernel). That is on hold pending the user's persistent-pipeline decision, so it is not counted.

**Attention regression:** draft back_half is 51.6 µs/launch in run 24 vs 46.9 in run 19 (+14 µs/step, MEASURED both). It is under the bar; flagged to si-attn.

## Summary (MODEL from the table)

- **Drafting headroom (CONTINUE rows): 0 µs.** No row has a demonstrated same-work gap ≥ 170 µs.
- **With the PROTOTYPE-ONLY row at its credible size** (sharded Markov loop, undemonstrated): about −177 µs/step in graph-trace terms (184 × 1077.3/1122.4).
  - tok/s with verify held at its run 24 value: **473.5 → 484.0** at real-load AL 3.881; **428.4 → 437.8** at synthetic AL 3.511 (step 8196.1 → 8019.1).
- **Bookkeeping fix:** "draft graph 1077 µs" is not T_draft. T_draft is about 839 µs graph-trace equivalent (874.2 node × 0.96). About 238 µs of graph174 is the target head, rejection and next-verify prep.
- **Not in this table:** graph 3172 (100 replays out of 3200, median 1243.8 µs) is a second graph class, not yet identified.
