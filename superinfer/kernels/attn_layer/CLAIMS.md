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
