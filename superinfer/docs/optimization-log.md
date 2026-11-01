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

**How to add an entry.** Add a row when a lever is measured, sized or closed. Never delete a row; supersede it with a new one. The status values are:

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
| Synthetic gate, today's defaults | 431.0 / 430.0 | runs 23 / 24 |
| Real agent trace (SWE-smith prefixes, 862 requests), defaults | 458.7 / 457.7 / 454.2 | run 23 / run 24 (two arms) |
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

| Date | Lever | PR | Result | Status |
| --- | --- | --- | --- | --- |
| 10-29 | Attention back half in one launch | #448, #435, #451 | 315.2 → 359.1 tok/s (+13.9%), run 10 | default |
| 10-29 | Attention front half v1 / v2 | #462 | 360.2 / 365.4 tok/s, run 10 | default |
| 10-29 | MoE dock: expert GEMM reads Humming's layout in place | #460 | 365.4 → 391.3 tok/s, run 11 | default |
| 10-29 | Fused all-reduce + mHC at layer boundaries | #464, #485 | 391.3 → 401.6 tok/s (+2.6%), run 12; default since #485 (413.2, run 15) | default |
| 10-30 | Ring expert kernel | #481 | 415.1 tok/s, run 12 | default |
| 10-31 | mHC coefficients computed inside the attention launch | #497, #498, #500 | +1.90% p50 paired, run 19; default 429.85 | default |
| 11-01 | Layer-20 decode top-k with `top_k_per_row_decode` | amd #8 | per-request median +1.7% / +1.9% (run 23), +0.8% / +1.7% (run 24, two ABBA pairs); time per draft −1.0 to −1.5% in all four vs base-to-base noise 0.3%; 300K gate PASS | opt-in |
| 10-30 | In-launch indexer for the candidate layers | #463, #478, amd #6, #7 | 401.2 vs 401.6, flat, run 12 | parked |
| 11-01 | GPU-side short/long pick for the indexer launch | amd #14 | run 23: capture crash; run 24 (fixed): +0.8% time per draft, ratio 0.982 | parked |
| 10-29 | Fused router v1 / v2 | — | v1 slower than stock (7.1 vs 6.1 µs at 1 row); v2 ≈ stock e2e | parked |
| 10-30 | Cooperative router | — | 11.5 vs 9.85 µs, run 18 | closed |
| 10-29 | Router-gate prefetch during attention | — | net loss; gate cold 4.31 vs warm 3.69 µs, run 11 | closed |
| 10-30 | Expert kernel: start right after top-k / x-first / dynamic ring | — | measured losses, runs 12–18 | closed |
| 10-30 | Fused whole-MoE-layer kernel | — | no-go, run 18 | closed |
| 10-30 | Shared expert after W13 | — | 75.0 vs 70.8 µs per layer, run 20 | closed |
| 10-30 | Shared expert on its own SMs (SM partition) | — | 70.7–72.8 µs per layer, no gain, run 19 | closed |
| 10-30 | Shared-expert FP8 kernel | — | 16.8 µs alone > 9.85 µs router window | closed |
| 10-30 | Persistent pipeline (resident expert ring) | — | +23.6 µs per layer, run 19 | closed |
| 10-31 | Early W2 start in the ring chain | — | −16.3 µs per layer, run 23 (`kernels/moe_gemm/CLAIMS.md` §1) | closed |
| 10-30 | Indexer side-stream split | — | 149 vs 121 µs, H200 job 22 | closed |
| 10-30 | Dense rewrite of indexer stage 2 | — | 76 µs vs 26 µs target at 150K, job 23 | parked |
| 11-01 | Attention weight-issue reordering (rows B+C+D) | amd #23 | B+C+D −0.96 / −1.60 µs but wo_b stage +1.28 / +2.18; launch span +0.0–0.5 µs (run 24, 4 ranks); the launch is a serial chain, not weight-bound | closed |
| 11-01 | Regular attention, verify-headroom row | — | 1758.5 µs, 0.72 logical TB/s, 5.6x bytes floor; nothing faster demonstrated; falsifier: a shorter serial chain in a complete layer | open (prototype-only) |
| 11-01 | Indexer layers, verify-headroom row | — | 1324.8 µs, 4.6–9.7x bytes floor (context-inclusive MODEL) | open (prototype-only) |
| 11-01 | Indexer: reuse and V4.1 alignment audit | — | Cross-layer reuse matches the reference: 30 layers reuse the previous top-512; C1i alias layer 20's KV and index K; candidates built once per step. Set semantics match; vLLM is more precise (fp32 scores, FP8 index) than upstream FP4/bf16, so near-ties can differ. `/data/tmp/si-briefs/vllm/indexer-v41-alignment.md` | done |
| 11-01 | C1i scoring candidates only, instead of all L then mask | amd #24 | run 25 H200: candidate-only kernel flat ~67 µs vs today's chain 53 / 60 / 69 / 94 µs at 70K / 100K / 161K / 360K; step-weighted saving 4.4 µs/layer = 17.6 µs/step vs 180 MODEL (MEASURED) | closed |
| 11-01 | Index logits reading K once per row (6×) | — | logits 290.5 µs/step; if DRAM bytes are 6× logical, a next_n split saves ≤194 µs (MODEL); run 25 Nsight Compute checks the bytes | open (prototype-only); run 25 Nsight Compute blocked (no counter permission on Vast) |
| 11-01 | Indexer key length per layer (in-graph probe) | — | Run 26 length phase, 1473 six-row steps, one conversation in the >256K band: layers 20–36 p50 338,454 keys, layers 2/8/14 p50 169,227 (already halved). 17 request segments give L = ISL + generated within 8 tokens, so step tables built from ISL/OSL hold: synthetic p50 161K / mean 190K, real trace p50 76K / mean 82K (MODEL). `reports/data/indexer-key-lengths-2026-11-01/` | done |
| 11-01 | Index logits reading K once per row, re-scored at measured L (supersedes the 6× row above) | — | Run 24 logits per layer: 23.5–24.3 µs at ~175K keys (ratio 2), 43.4–44.0 µs at ~350K (ratio 1), so 4.40 µs + 0.112 µs per 1K keys (MODEL). Six K reads would need 7.31 TB/s, above the 4.8 TB/s peak, so DRAM reads are ≤ 3.88×. Reading K once at the 4.04 TB/s floor saves ≤ 90 µs/step at the synthetic step mean and ≤ 39 µs on the real trace (MODEL) | sized (STOP) |
| 11-01 | C1i candidate flags rebuilt per layer; index projection fusions | — | ≤28 µs and ≤16–24 µs per step (MODEL) | sized |
| 11-01 | Rank skew at all-reduce / mHC boundaries | — | entry spread summed over 88 boundaries: 304 µs/step (MEASURED, run 24); not proven wait. Run 25 H200 stamp check: injected 5 / 20 µs read back as 7.0 / 22.0 µs, overhead −0.18 µs/boundary, but GPU clocks drift 0.6–3.4 ppm, so offsets must be fitted per 20 ms window (CPU-validated fix, amd #25 branch); serving wait still unmeasured | open |
| 11-01 | Boundary wait at the Lamport mHC collector (in-kernel poll stamps) | amd #25 | Run 26, probes-on graph: poll wait 207.8 µs/step, CI [204.4, 211.2], record 1 [150, 330] held; floor 57.9 + excess 150.0; excess is per-rank segment jitter (~3% of each segment, late rank near-uniform), systematic imbalance 18.6. Named changes bound ≤ 76.5 µs/step; jitter has no named change. `superinfer/kernels/boundary_wait/CLAIMS.md` | sized (STOP) |
| 11-01 | Post-forward graph for temperature ≠ 0/1 requests (temperature as a graph input) | — | such requests fall back every decode step (post_forward.py:954, :529); our pinned load and V4.1 defaults run at 1.0, so benchmarks are unaffected; a 0.6 client loses 1.7–2.4% at fixed AL (MODEL from run 17 pair +2.43%, run 15 −1.7% step); AL at 0.6 unmeasured. `/data/tmp/si-briefs/vllm/temperature-post-forward.md` | sized |
| 11-01 | MoE distinct experts per verify step (MRV2 route probe) | — | Run 26, 561 steps, 4 ranks identical (MEASURED, probes on): D per layer mean 22.48 (p10/p50/p90 17/22/28), ΣD over 40 layers mean 899; with run 24 timings, 1.49 TB/s logical, 2.7× bytes floor (MODEL): MoE row is PROTOTYPE-ONLY. `/data/tmp/si-briefs/vllm/verify-headroom.md` §4 | done |
| 11-01 | MoE serving vs harness at matched D (route replay) | — | serving 77.8 vs harness 71.1 µs/layer; gap 70–270 µs/step (MODEL); falsifier slice /data/tmp/si-moe-route-replay (1 GPU, ≤10 min) queued | open |
| 11-01 | Critical path from captured graph topology | — | runs 25/26: no data. Roles classified correctly; the CUPTI node-id join fails because torch's and nsys's libcupti are both mapped | open |
| 11-01 | Padding rows enlarging the ring's expert union | — | none at batch 1: FULL graphs are captured at multiples of 6 (8/8 graphs); run 24 trace shows 6-row grids in all 40 layers | closed |
| 10-31 | Shared-expert add folded into W2 | — | MODEL 1.1% | sized |
| 10-31 | Router weight prefetch (revisited) | — | MODEL 0.29% | sized |
| 11-01 | Verify headroom table, per kernel type | — | run 24, all 4 ranks: MoE 3113, regular attention 1758, indexer layers 1325, boundaries 501, kernel-free 221, router 103, Engram 95 µs; no CONTINUE row; `/data/tmp/si-briefs/vllm/verify-headroom.md` | done |

## Drafting (draft graph and its preparation)

| Date | Lever | PR | Result | Status |
| --- | --- | --- | --- | --- |
| 10-30 | Draft-prep CUDA graph (next step's prep inside the post-forward graph) | #475, #496 | 413.93 → 423.98 tok/s (+2.43%), run 17 | default |
| 10-29 | DSpark post-forward graph alone | #458, #465 | 315.3 vs 315.2: correct, flat on its own | default (part of draft-prep) |
| 10-31 | Draft-prep fallback fix (unprepared steps) | — | MODEL 0.30–0.37% | sized |
| 10-31 | Fused draft boundaries | — | MODEL ≤ 1.15% | sized |
| 10-31 | Markov chain in one kernel | — | MODEL ≤ 1.38%; SGLang's version 85.1 → 34.2 µs is about 0.6% (EXTERNAL) | sized |
| 11-01 | Draft attention launch 46.9 (run 19) → 51.6 µs (run 24) | — | Run 24 matches the cold-L2 harness for the same work (50.7 in-kernel, run 17); mHC-in-attention adds +0.26 µs; target launches unchanged (54.7 vs 55.0). Run 19 was likely warm-L2 or different draft work; its trace wasn't kept | closed (no lever) |
| 11-01 | Draft headroom table | — | No gap to best demonstrated ≥170 µs; heads at 96–99% of 4.04 TB/s; graph 174 also holds target head + rejection (140.6 µs) and next-verify prep (107.8 µs). `/data/tmp/si-briefs/vllm/draft-headroom.md` | STOP except Markov loop |
| 11-01 | TP-sharded Markov head with fused Gumbel-argmax | — | Markov loop 239.3 µs (73.9 idle, 5 memsets + 5 memcpys); MODEL bound ~200 µs per step, undemonstrated | open (local stage) |
| 11-01 | TP-sharded Markov head, bitwise arm (cuBLAS shard GEMV) | — | Run 25 1×H200 slice: stock 173.8 vs sharded 55.7 µs per loop; saving +98.6 µs net of 19.5 µs exchange (MODEL), CI [98.4, 98.8]; meets record 2 [85, 233] but < 170; ≤ 164 µs even if all serving idle went. `superinfer/kernels/draft_markov/CLAIMS.md` | closed |
| 11-01 | Whole step as one CUDA graph | — | outside both graphs only 22.3 µs per step (MEASURED, run 24 node trace), at most 0.3% | sized |

## Acceptance (AL)

| Date | Lever | PR | Result | Status |
| --- | --- | --- | --- | --- |
| 10-28 | Chain vs tree drafts, k sweep | — | conditional acceptance ~0.7 flat; chain k = 3–4 best, trees never pay | closed |
| 10-30 | Adaptive verification | — | about +1 ms per step | closed |
| 10-30 | n-gram / prompt-lookup drafts | — | AL −8 to −21% vs DSpark, run 15 replay | closed |
| 10-31 | Top-k grid / prefix-match sampling | — | bounded by Σ min(p, q) | closed |
| 10-31 | DSpark drafter fine-tune | — | no ready V4.1 trainer; needs AL +0.078 for 2% | open (feasibility) |
| 11-01 | Draft-prep graph's effect on AL | — | standard rejection with the graph off: AL 3.9042 vs 3.8621 / 3.8676 with it on (+0.042, about 1.1%; one run each, run 24). The arm disabled the whole post-forward graph, so this isn't isolated to prep; code audit found no stale-input mechanism; gates at defaults pass | closed (below 0.078, unattributed) |
| 11-01 | Real-load acceptance profile | — | conditional p = .858 / .822 / .785 / .780 / .769, AL 3.881, run 23 | reference |
| 11-01 | Block verification (`rejection_sample_method=block`) | — | run 24, 862 paired: exact counter AL 3.9169 vs 3.9042 for standard with the same graph state (+0.0127, < 0.078 threshold; shipped repeat spread 0.0056); it turns off the draft-prep graph (+2.7% time per draft), net ratio 0.987 vs default | closed |

## Measurement and process

| Date | Change | PR | Effect |
| --- | --- | --- | --- |
| 10-31 | Verification protocol | amd #17 | MODEL → harness → serving → e2e chain, predeclared intervals |
| 10-31 | Trace parser: process-qualified joins | amd #18 | withdrew the "host 6–8 ms ahead" claim and the run 15 category split |
| 10-31 | Long-context gate up to 300K | amd #10, #15 | gates decode changes at operating length |
| 10-31 | Real agent-trace replay kit | amd #13 | the AL 3.88 load |
| 10-31 | Optimization rules | amd #20 | three-part framework, verdicts, six CUDA principles |
| 11-01 | Run 25 measurement limits | — | Vast containers cannot read GPU counters (ERR_NVGPUCTRPERM: RmProfilingAdminOnly=1, no CAP_SYS_ADMIN); a request with temperature ≠ 0 or 1 sets needs_logits_processing, so the DSpark post-forward graph falls back (warm probes at temperature 1.0); the MoE route probe targets the old model runner, not the one serving uses |
