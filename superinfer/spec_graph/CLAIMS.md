# DSpark post-forward graph claim records (verification-protocol.md)

One record per lever. Each is frozen before its code and its H200 run. A later change creates a new record or a dated addendum and keeps the old text.

## 1. Sampling coverage: per-request temperature inside the post-forward graph (frozen 2026-11-02, before code)

**Problem (SOURCE, `amd/main` 23ed02a30).** A request with temperature ∉ {0, 1}, or with a non-neutral top-p / top-k / min-p, sets `needs_logits_processing` (`sample/states.py:67–72`, `sample/sampler.py:96–103`). Penalties, logit bias, bad words, a thinking budget or custom processors set it as well. The DSpark post-forward graph then falls back to stock post-forward on **every step**: once in `run()` with reason `logits_processing` (`post_forward.py:954–957`), and once in next-step preparation with `prepare:logits_processing` (`post_forward.py:529–532`). The cost is the lost graph plus draft-prep: MODEL 1.7–2.4% per such request ([temperature-post-forward.md](../reports/data/decode-bottlenecks-2026-11-01/temperature-post-forward.md) §4: run 15 step −1.7%, run 17 pair +2.43%).

**What already works on device (SOURCE).**

- **Temperature reaches the graph as a device tensor.** The post-forward graph keeps device copies of `sampling_states.temperature` and `seeds`, refreshed from the live buffers before every replay (`post_forward.py:294–306, 1029–1048`).
- **The drafter samples with it** (`dspark/speculator.py:146–149`, `apply_temperature=True`). Its stored draft logits are pre-temperature.
- **The rejection kernels divide the draft logits by the same per-request `temp`** before forming q (`rejection_sampler_utils.py:164, 281, 840`).
- **`_temperature_kernel` is device-gated:** it returns early for T ∈ {0, 1} (`sample/gumbel.py`).
- **The one host-gated piece** is target-side `apply_sampling_params`. It returns the logits untouched unless the request needs processing; otherwise it makes an FP32 copy and launches the temperature kernel, guarded by a host check on `temperature.np` (`sampler.py:238`, `states.py:87–92`).

**Exactness (argument).** Speculative rejection sampling returns tokens distributed exactly as the target's processed distribution p when two things hold:

1. The acceptance test and the residual use p for the target.
2. They use, as q, the distribution the draft token was actually drawn from.

Requirement 2 already holds at any T: the drafter draws from softmax(draft_logits / T), and the kernels rebuild q from the same draft logits and the same `temp`. Applying T to the draft is what keeps acceptance high; it is not needed for correctness. Phase 1 has to make requirement 1 hold inside the graph, with p = softmax(target_logits / T). That is the same FP32 copy and the same `_temperature_kernel` the stock path runs, so graph outputs are **bitwise equal to the stock (fallback) path** for the same inputs, seeds and positions. The existing A/B instrumentation (`SUPERINFER_DSPARK_AB_STEPS`: stock against replay on identical state) checks exactly this.

**Design, phase 1 (temperature only).**

1. **A temperature-only class.** `Sampler.add_request` also records `needs_other_processing[req]`: true if any reason other than "T ∉ {0, 1} with neutral top-k / top-p / min-p" applies (any logits processor, the thinking budget, top-k / top-p / min-p). Both post-forward gates fall back on `needs_other_processing`, under the same reason names, instead of `needs_logits_processing`.
2. **Two graph variants, chosen per step by host `temperature ∉ {0, 1}`.**
    - **Variant N (neutral)** is today's graph, captured by today's code on the first eligible T ∈ {0, 1} step. Nothing changes for T = 0 / 1: the same capture, the same nodes.
    - **Variant T** is captured on the first eligible temperature-only step. Its capture naturally takes the processing branch: FP32 copy plus the temperature kernel, which reads the per-request device copy. Later T values (0.6, 0.7, …) replay the same graph. Static state (batch copies, outputs, draft metadata) is per variant. The temperature is fixed for a request's lifetime, so a prepared step never changes variant.
3. **Switch** `SUPERINFER_DSPARK_TEMPERATURE_GRAPH` through `superinfer_flags.flag()`: default-on on SM90; `=0` restores today's fallback. Both A/B arms then run from one commit.
4. **Host decisions captured into variant T must be per-request invariant** for temperature-only requests. That covers the processor and thinking-budget gates (all off), min-p / top-k / top-p (off), the chunk plan (one 6-row chunk) and `return_sampling_mask`. The implementation asserts that list at capture.

**Phase 2 sizing: top-k / top-p (no code in this record).**

- **A graph-safe kernel exists.** vLLM's Triton Qrita kernel `apply_top_k_top_p_triton` (`v1/sample/ops/topk_topp_triton.py:1613`) takes per-row device k and p. It needs no host sync after a one-time lookup-table upload (`:1694`, done before capture). Its path choice (split top-p pipeline for ≤ 64 rows without top-k, else the monolithic kernel) is a host decision on whether k and p are present, so it is fixed per variant. At our shape (6 rows × 129,280 vocab, FP32) it fits.
- **Required.** A variant TP captured with k and p always passed, and per-row neutral values (k = V, p = 1) proven to be the identity, to be tested.
- **Exactness.** Top-k / top-p apply to p only. q stays the draft's real sampling distribution, so rejection stays exact. AL falls somewhat, because drafts outside the nucleus are always rejected. Applying the same nucleus to the draft would recover it, but it must then change both the draft sampling and the q rebuild.
- **MODEL cost** [10, 30] µs/step inside the graph for 6 rows. It is unmeasured: about 3.1 MB FP32 a pass, 2–4 passes, latency-bound at 6 rows. Against the 140–200 µs/step that fallback costs, the MODEL net is [+110, +190] µs/step for top-p clients.
- **Out of scope:** min-p, penalties, logit bias, bad words, custom processors. They carry host-side state per step.

**Frozen predictions (phase 1; gate load = the pinned real-trace prompts, conc 1, the same server build).**

| ID | Prediction | Basis | Gate |
| --- | --- | --- | --- |
| S1 | Path. With the fix at T = 0.6, the rank-0 counter line `stock steps by reason` has no `logits_processing` or `prepare:logits_processing`, and replays + prepared steps track decode steps. With the switch at 0 at T = 0.6, both reasons grow every step. | SOURCE | required |
| S2 | Bitwise: with `SUPERINFER_DSPARK_AB_STEPS=20` at T = 0.6, graph against stock shows 0 output mismatches | exactness argument | required |
| S3 | Variant T costs [3, 8] µs/step over variant N: FP32 copy of 6 × 129,280 logits + the temperature kernel, each ~3 MB read+write at latency-bound size | MODEL | reported, not gated |
| S4 | Per-user tok/s p50 at T = 0.6, fix / switch 0: **[1.012, 1.028]** | MODEL: fallback cost 1.7–2.4% (run 15 / 17) less S3, widened by run 12's 0.4% repeat spread | e2e band |
| S5 | AL at T = 0.6, fix / switch 0: [0.985, 1.015] (same sampling law; only seeds and timing differ) | exactness + sampling noise | required |
| S6 | T = 1.0 control, fix / switch 0: tok/s [0.995, 1.005], AL [0.985, 1.015]; variant N is captured as today | variant N unchanged | required |
| S7 | T = 0.6 against T = 1.0, both with the fix: tok/s [0.97, 1.15]. AL may rise or fall at 0.6 (both distributions sharpen; the sign depends on mode agreement). The step time is the same (k = 5 verify regardless). | MODEL, AL unknown | informational, not gated |
| S8 | gsm8k at T = 0.6, seeded: fix within the Q1 noise rule of two stock T = 0.6 runs (off-vs-off floor), with the mutant caught | S2 implies equality in law | required |

- **Bar.** The lever is a coverage fix approved by the user. S4's upper edge is +2.8% (≈ 220 µs/step at the run 29 step of 7.923 ms, MODEL), which straddles the 2% admission bar. The gate is S1 + S2 + S5 + S6 + S8 with S4 reported. It is not a speed default without S4.
- **Not claimed:** any change at T = 0 / 1, top-p behaviour (phase 2), or concurrency > 1 (stock post-forward is used whenever num_reqs ≠ 1, at any temperature).
- **Mutants for the implementation PR:**
    - variant T captured without the temperature kernel: the distribution test and S2 must fail;
    - the gate left on `needs_logits_processing`: the no-fallback test must fail.
