# Decode bottlenecks, DeepSeek-V4.1-Flash on 4xH200 TP4, batch 1, DSpark k=5

Date: 2026-11-01. Runs 24–28. Every number is labelled MEASURED (run and source), MODEL (formula) or EXTERNAL.
The framework, the 2% bar (about 170 µs/step, or AL +0.078) and the verdict rules are in [optimization-rules.md](../docs/optimization-rules.md). Each lever has a row in the [optimization log](../docs/optimization-log.md).
The source analyses are in [`data/decode-bottlenecks-2026-11-01/`](data/decode-bottlenecks-2026-11-01/). Prefill and TTFT are out of scope.

## 1. Where we are

| Load | tok/s per user, p50 | Source |
| --- | --- | --- |
| Synthetic gate (cc-traces, agentx conc1 900 s, synthetic AL 3.51), defaults | 431.6 (avg 417.7) | run 27, MEASURED |
| Same, with layer-20 decode top-k on by default (amd #29) | 431.6 (avg 418.6) | run 28, MEASURED; unpaired against run 27 |
| Real agent trace, defaults | 458.7 (AL 3.88) | run 23, MEASURED |
| Stock vLLM v0.32.0, synthetic gate | 315.2 | run 10, MEASURED |

The step is about 8.2 ms. That is 8215 µs mean over 299 periods in the run 24 node trace (MEASURED):

| Part | µs/step |
| --- | ---: |
| Verify graph | 7094 |
| Post-forward (draft) graph | 1077 |
| Outside both graphs | 44 |

So throughput = AL / step. The verify graph is 86% of the step.

## 2. Verification graph

Blocks in the verify span (7167 µs) are from the run 24 node trace, all 4 ranks, classified by full kernel name (MEASURED). The verdicts follow optimization-rules §2:

- **CONTINUE:** a gap of at least 170 µs to the best same-work H200 result, plus a named change.
- **PROTOTYPE-ONLY:** nothing faster has been demonstrated, but bandwidth is below 60% and the time is at least 2x the bytes floor.
- **STOP:** neither.

| Block | µs/step | Evidence | Verdict |
| --- | ---: | --- | --- |
| MoE, routed + shared, 40 layers | 3113 | **MEASURED, run 26 MRV2 route probe:** 561 steps; distinct experts per layer per step mean 22.48 (p10/p50/p90 17/22/28); ΣD 899 per step; no padding experts at batch 1. **MODEL:** 4.63 GB/rank/step, 1.49 TB/s, 2.7x the bytes floor. **MEASURED, run 27, route replay on the recorded routes:** harness 73.63 µs/layer. The serving-vs-harness gap is accounting: routes-ready → join is 69.6–71.1 µs in serving vs 71.6 µs in the harness. | PROTOTYPE-ONLY |
| Regular attention, 32 layers | 1758 | 0.72 TB/s logical, 5.6x the bytes floor. Each launch is a serial chain; reordering the weight issue saved 0 (amd #23, run 24). | PROTOTYPE-ONLY |
| Indexer layers, 8 | 1325 | Reuse and selection match V4.1. **MEASURED, run 26:** keys p50 169K on layers 2/8/14 and 338K on layers 20–36. Both alignment gaps measured below 170: candidate-only scoring 17.6 µs/step (run 25), index-logits K bytes ≤90 µs at the load mean (MODEL). | PROTOTYPE-ONLY |
| All-reduce + mHC boundaries | 501 | **MEASURED, run 26 in-kernel stamps:** rank wait 207.8 µs/step [204.4, 211.2]. That is a 57.9 µs floor plus 150 µs of per-rank segment jitter, with no slow rank. Named fixes total ≤76.5 µs (MODEL). | STOP |
| Kernel-free gaps | 221 | no dependency change demonstrated | unclassified |
| Router, Engram, prologue, glue | 249 | each below 170 | STOP |

**Critical path of the verify graph** (run 27, nsys node trace, 104 launches per rank, MEASURED; [critical-path-run27.md](data/decode-bottlenecks-2026-11-01/critical-path-run27.md)):

- The longest dependency chain holds 626 of 878 nodes. 2.74 ms per step of off-chain work is hidden behind it.
- Chain credit by kernel:

  | Kernel | µs/step | Share |
  | --- | ---: | ---: |
  | back_half (attention) | 2038 | 30.0% |
  | w13_ring | 1650 | 24.3% |
  | w2_ring | 654 | 9.6% |
  | cutlass | 376 | |
  | humming | 341 | |
  | w13_act | 285 | |
  | top-k | 216 | |
  | w2_sum | 181 | |

- No slack claim is possible. PDL release points and event nodes are not traced.

## 3. Drafting

The draft graph takes 1122 node-µs (run 24, MEASURED; [draft-headroom.md](data/decode-bottlenecks-2026-11-01/draft-headroom.md)):

- 874 µs is drafting.
- 141 µs is the target head plus rejection.
- 108 µs is next-step prep.

The heads run at 96–99% of 4.04 TB/s. The sharded Markov head saves 98.6 µs/step net (run 25, MEASURED), under the bar. Verdict: STOP.

## 4. Acceptance

On the real trace, AL is 3.88 and conditional acceptance per position is .858/.822/.785/.780/.769 (run 23, MEASURED). Results so far:

- **Block verification:** AL +0.013 at the same graph state (run 24). Closed.
- **n-gram drafts:** −8 to −21% AL. Closed.
- **Trees:** never pay. Closed.
- **Drafter fine-tune:** the only open acceptance lever. There is no ready V4.1 trainer, and it needs AL +0.078 for 2%.

## 5. What could not be measured

- **Hardware counters** (§3 principles: bank conflicts, L2 hit rate, issue rate): blocked. Vast containers have `RmProfilingAdminOnly=1` and no `CAP_SYS_ADMIN` ([ncu-platform-blocker.md](data/decode-bottlenecks-2026-11-01/ncu-platform-blocker.md)).
- **Critical-path slack and the cross-rank path:** they need PDL release and event timing.
- **Layer-20 decode top-k end to end:**
    - paired, real trace: +0.8 to +1.9% per request (runs 23/24);
    - unpaired, synthetic gate: no visible change (runs 27/28).
- **Clients sending temperature ≠ 0/1:** such requests fall back from the post-forward graph on every step, costing 1.7–2.4% (MODEL). Our load and the V4.1 defaults use 1.0 ([temperature-post-forward.md](data/decode-bottlenecks-2026-11-01/temperature-post-forward.md)).

## 6. Conclusion

No component has a CONTINUE row: none shows a gap of at least 2% against a faster same-work result on H200. More speed needs one of three things:

- structural kernel work on the three PROTOTYPE-ONLY rows, together 6.2 ms of the 7.1 ms verify graph, where nothing faster has been demonstrated yet;
- a better drafter, for higher AL;
- different hardware or parallelism.

Measurement lessons from runs 25–28 are collected in [run25-lessons.md](data/decode-bottlenecks-2026-11-01/run25-lessons.md).
