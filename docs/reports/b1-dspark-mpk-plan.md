# B1 DSpark + MPK: batch-1 decode toward 1000 tok/s

Target set by the user 2026-10-27 ~20:30: batch-1, per-user decode toward 1000 tok/s, with DSpark speculative
decoding running inside the MPK megakernel. Multi-user batching is not a goal. Every number below is labelled
**measured** (a device or log record), **derived** (arithmetic on measured/stated inputs), or **estimated**
(a roofline/model, not a measurement).

## Arithmetic

| quantity | value | kind / source |
|---|---|---|
| Target rate, batch 1 | 1000 tok/s for one user | user target |
| Accepted tokens per DSpark step (assumption) | ~3–4 | stated in the target brief; no device acceptance rate is measured yet. The k sweep stays 1/2/4/8 until the user rules |
| Verify-step budget | ~3–4 ms | derived: step time = accepted / rate = 3–4 tokens / 1000 tok/s |
| Today's step | ITL p50 57.953 ms, p95 58.039 ms (17.26 tok/s decode) | **measured**, 4×H200 run 2 ([h200x4-run2-2026-10-27.md](h200x4-run2-2026-10-27.md)); pre-fix and faulty: it predates the three attention fixes below, so it is not the corrected model's baseline |
| Required step shrink | ~15–19× | derived: 57.953 ms / 3–4 ms, before counting the extra accepted tokens |
| Weight bytes per decode token, rank 0 | 3.81 GB average, 4.80 GB busiest rank | derived: recomputed from the run-2 `task_graph_rank0.json` per-tensor sums (independent O2 review, `/data/tmp/si-briefs/opt-review-verdicts.txt`) |
| Weight floor | 0.79–1.00 ms per token at 4.8 TB/s per H200 | derived from the row above. Weights-only: it excludes the 81 allreduces/token and the serial event-chain latency, so the real floor is this plus 81 × alpha (world-4 alpha unmeasured) |
| Critical path | 922 tasks, ~23 hops/layer × 40 layers, 372 single-task events | derived: `event_audit --critical-path` (#217) on the run-2 world-4 graph |
| Cost per hop today | ~63 µs | derived: 57.953 ms / 922. A 3–4 ms verify step needs ~4 µs/hop (3–4 ms / 922 = 3.3–4.3 µs) |
| Graph size per token | 57,010 tasks over 2,208 events | **measured**: run-2 rank-0 log (`Total tasks: 57010, Total events: 2208`). 57.953 ms / 2,207 ≈ 26 µs per event is a derived mean over concurrent branches, not a per-hop latency |
| Collectives | 81 allreduces/token; world-4 alpha, time and share all null in run 2 | **measured** (run-2 `report.jsonl`). The 8-rank NCCL alpha (34.68 µs, [alpha-measured-8xh200.md](alpha-measured-8xh200.md)) is never inherited for world 4; 81 × 34.68 µs = 2.81 ms would already eat most of a 3–4 ms step, which is why the world-4 NVSHMEM alpha must be measured, not assumed |
| Batched-verify estimate (for scale) | R = 6 (k = 5): ~4.0 ms/step for a + 1 tokens on 8 cards | **estimated**, [dspark-multirow.md](dspark-multirow.md): 4.8 TB/s roofline + the 8-rank 34.68 µs alpha, draft compute excluded. Break-even at a + 1 = 1.3, 4.7× at full acceptance. Not a measurement, and not at world 4 |

Reading: the weight floor (~1 ms) leaves ~2–3 ms of the step budget for the 922-hop serial chain and
81 collectives. Hop removal (fusion) and hop-cost removal (profile-driven fixes, collective latency) are
therefore the step-time work; DSpark supplies the accepted tokens that turn a 3–4 ms step into 1000 tok/s.

## Work tracks, ranked (target brief order)

1. **Correctness first** — si-green's zero-row, top-k and q-RoPE fixes (all merged, see tracker), plus
   si-engram's reference check (script merged; device verdict pending the next rental).
2. **Step time** — si-preflight's device profile (profiler and node scripts merged), then fixes along the
   serial chain; si-manifest removes the NVSHMEM externs behind ptxas C7509.
3. **Multi-row verify, R = k+1** — P-attn merged (#195); P-moe (a) merged (#210); P-index: top-k in #209,
   `index_logits` R-row grid in patch 0024; si-world4's R-row dispatch/runtime wiring merged (#184).
4. **DSpark in the kernel** — si-green, after the correctness fixes: the draft source (MTP layer in the
   plan), acceptance and rollback in the scheduler, acceptance-rate measurement on the device. None of the
   three is started; `execute-dspark.sh --device --dry-run` still ends `SM90 missing 1: no k + 1-row target
   verify pass … and no k-row draft block pass` (run on main cbc52fd, 2026-10-27).

Fusion tracks (fusion brief, 2026-10-27 ~21:30; metric: critical-path hops before/after on the world-4
release graph, via si-preflight's `CRITICAL-PATH:` CLI, not yet landed):

- si-preflight: P1 (attn/ffn norm into `hc_pre_apply`, −80 hops), P2 (`hc_post` + next `hc_pre_apply`, one
  residual-mix task), P3 (`split_mixes`+`sinkhorn` into one task or prenorm's tail).
- si-world4: E2 (`silu_mul` into the w13 epilogue, −80), E3 (`moe_combine` into the `experts_w2` epilogue
  feeding the allreduce, up to −80), K1 (split-K for `o_proj`/`shared_w2`/`wv_group` against 132 SMs,
  reduction landing in the allreduce partial where possible); E1 (`q_a_norm` as `q_b_proj` prologue, −40)
  is patch-owned by si-manifest in the coordinator's updated patch table.
- Attention side, si-green owns the files, designs until taken: A1 (`kv_gather` into the split), A2
  (`attn_inverse_rope` into the merge epilogue), A3 (`index_q_prep` into the `index_q_proj` epilogue), A4
  (`swa_kv_store` into the `q_a_kv_proj` epilogue).

## Merged PRs #184–#265 (GitHub, `gh pr list --state merged`)

| PR | Step |
|---|---|
| #184 | O3 runtime: wire registers `max_num_batched_tokens = plan.rows`, (R,1) token tensors, `--register-only --rows R` |
| #185 | tp_shard: per-token shapes cut at batch×rows (world 4 at rows 8 was refused) |
| #186 | Allreduce trap: printf only in debug builds (`MPK_TRAP_PRINTF=1`), `__trap()` stays |
| #187 | Bench reads the per-world measured alpha (world 4 reads `alpha-measured-4xh200.json`); 8-rank alpha never inherited |
| #188 | Docs: O4 bench wiring gate recorded (device alpha unmeasured) |
| #189 | Bench: `W4A8_PROMPT_IDS=<file>` replaces the seeded prompt with given token ids (O1) |
| #190 | Docs: run-2 caveat, device attention over zero rows |
| #191 | `node-reference-check.sh`: MPK world-4 ids vs DeepSeek's release `inference/` code (O1) |
| #192 | Bench: `W4A8_PREFILL_ROWS=R` (1..8) builds the device plan at rows=R (O3; not for a device run until P-attn/P-index/P-moe land) |
| #193 | CPU `prefill_check`: 8-row prefill passes equal token-by-token prefill (ids and logits) |
| #194 | nvshmem-alpha: latency from chained allreduces (`alpha_us`), pipelined throughput beside it |
| #195 | DSpark multi-row slice A step 2 (P-attn, patch 0014): kv_gather, sparse MLA split and merge run one task per token row |
| #196 | node-reference-check review fixes (1100-id default prompt, stated tolerance, `--full` checks) |
| #197 | Watchdog: name where workers are blocked, keep every reading, read on rank > 0 |
| #198 | node-run / node-reference-check default to the pinned DeepSeek-V4.1-Flash-1017 @ 1bae0e10 |
| #199 | ATTN-DEVICE-CHECK: gather/split/merge/index-top-k on the local card vs the CPU runtime (FAILs on that day's kernels) |
| #200 | Profiler runtime: disjoint worker/scheduler slots, bounded writes, off by default |
| #201 | O3 (a): at R > 1, rmsnorm / moe_silu_mul / moe_mul_sum_add run as one task over R rows (patch 0015) |
| #202 | node-reference-check `--full --dspark`: a device DSpark run judged against plain greedy MPK ids |
| #203 | `node-run3.sh`: the run-3 node plan, 10 steps with per-step timeouts and verdicts |
| #204 | Docs: four-runbook Run 3 section |
| #205 | `MPK_PROFILE=1`: alternating off/on profiled launches, the critical-path decoder, `node-profile.sh` |
| #206 | Attn correctness 1 (patch 0016): the split masks rows the gather did not fill |
| #207 | node-run3: profile step waits for `MPK-PROFILE` (est 20 / timeout 25 min); test stub fixed |
| #208 | node-profile.sh: cap 25 min, not 10 |
| #209 | Attn correctness 2 (patch 0017): index_topk uses a runtime per-row valid count, not the plan extent |
| #210 | P-moe (a): packed MoE reads each expert's weights once per step (weight rows outer, live tokens inner) |
| #211 | Attn correctness 3 (patch 0018): the split rotates the attention query (RoPE was never applied to q on the device) |
| #212 | Docs: this plan (target arithmetic, tracks, owners, tracker) |
| #213 | Docs: run 2, all three device attention deviations fixed and device-checked |
| #214 | Docs: README current status refreshed |
| #215 | Docs: STATUS current-main update through PR #213 |
| #216 | hc tasks: an R-row plan's step computes its tokens' rows only (patch 0019) |
| #217 | `event_audit --critical-path`: the fusion metric (`CRITICAL-PATH:`) |
| #218 | mpk_profile: per-hop latency (dependency fired → dependent START) |
| #219 | Docs: this tracker through #218 |
| #220 | C7509 1/4: the NVSHMEM dependency wait spins inline (no `nvshmemi_transfer_syncapi_update_mem` extern); init traps on a proxy job |
| #221 | C7509 2/4: megakernel built `NVSHMEM_BUILD_P2P_ONLY` (no barrier `amo_nonfetch` extern); init traps unless job connectivity is P2P with atomics |
| #222 | C7509 3/4: `v41_pow2_scale` without `__fdiv_rn` (no division slowpath call; exhaustive bit-identical check) |
| #223 | C7509 4/4: queue slots by mask, scheduler id in int (no 64-bit div/rem call); worker_kernel has no C7509 |
| #224 | Rope tables: float64 angle, rounded once after cos/sin (matches the CPU `_rotate`) |
| #225 | Docs: this tracker, C7509 stack |
| #226 | P-moe (b): packed linear and MoE tasks bounded by the step's tokens at R > 1 (patch 0020) |
| #227 | q_a_norm at R > 1: rmsnorm on a strided view keeps grid R (fixes 0015; NORM-DEVICE-CHECK PASS) |
| #228 | P-index (patch 0024): index logits for R token rows, one task per page and row |
| #229 | test_bench_w4a8: dry-run subprocess timeout 60 → 300 s |
| #230 | node-run3: world-4 megakernel steps SKIP without `NVSHMEM-SELFTEST: PASS` |
| #231 | P1 (patch 0021): attn_norm/ffn_norm as hc_pre_apply's norm epilogue, CRITICAL-PATH 922 → 841 hops |
| #232 | DSpark: the draft block pass plan (`builders/dspark_draft.py`) + `wire --register-only --dspark-draft K` |
| #233 | DSpark: the CPU executor runs the draft plan (block gathers by attrs) |
| #234 | DSpark 1(d): mark_features into the heads' first shift over k+1 rows |
| #235 | node-reference-check: SwiGLU pre-clamp diagnostics (names steps over `swiglu_limit` until E2 lands) |
| #236 | Docs: this tracker, batch #224–#235 |
| #237 | E2 (patch 0027): clamped SwiGLU fused into the w13 epilogue (shared and routed experts); CRITICAL-PATH 841 → 801 |
| #238 | wire: DSpark-marked hc_pre_applys keep their output (no P1 norm epilogue); registration refuses a dropped DSpark output by name |
| #239 | 1(b) (patch 0026): DSpark draft block on the device: position base, block gather, the store's accepted count |
| #240 | P2 (patch 0022): hc_post runs the next site's hc_pre_apply (and its norm) in one task; CRITICAL-PATH 801 → 721 on its stack |
| #241 | event_audit: a writes check, FAIL when a task reads an allocated buffer no task writes |
| #242 | E3 (patch 0031): experts_w2 + shared_w2 + moe_combine as one packed task, rank partial straight to the allreduce; 801 → 761 on its stack |
| #243 | E1 (patch 0025): q_b_proj with q_a_norm as its prologue (`v41_linear_packed_norm`); 801 → 801 hops alone |
| #244 | P-fp4 (patch 0032): branch-free E2M1 decode in the packed MoE (bit-exact, kernel time roughly halved on the 4070 Ti) |
| #245 | Docs: this tracker, batch #237–#244 |
| #246 | hc W1 (patch 0023): hc_prenorm over 64 K-slice tasks, reduced in split (72.7 → 3.5 + 2.7 µs warm on the 4070 Ti) |
| #247 | hc W2: Sinkhorn one warp per row with shuffles (16.4 → 3.2 µs) |
| #248 | hc W3: 16-byte vectorised hc_pre_apply / hc_post and their fusions; per hc site ~105 → ~14 µs; full graph 681 hops / 1,487 events |
| #249 | MoE widening (patch 0033): expert column split sized by the slots expected on this rank (w13+act 56.9 → 14.9 µs warm) |
| #250 | DSpark 1(c): the draft-window KV store (fused q_a_kv_proj over dspark_z + swa_kv_store with the accepted count) |
| #251 | hop_latency CLI + node-run3 hop step (MPK handoff per hop on the node) |
| #252 | node-reference-check: SwiGLU clamp wording for E2 (both sides clamp, patch 0027) |
| #253 | hc W2b (patch 0034): each site's Sinkhorn runs inside the split task; events 1,487 → 1,407, hops unchanged |
| #254 | `MPK_MOE_SPLIT=held\|all` (default held): A/B switch for the 0033 expert widening |
| #255 | Docs: four-runbook Run 3 reference checks |
| #256 | T1 (patch 0029): kv_gather over 64-row chunks with 16 B loads (317 → 7.6 µs for the op, warm 4070 Ti) |
| #257 | attend_split v2: reductions in flight, exact two-pass softmax, P.V streamed (88 → 49 µs/task at 64 heads) |
| #258 | DSPARK-ACCEPT: node-reference-check `--accept` and node-run3 step 'accept' (tau for k=1/2/4/5) |
| #259 | mpk_profile, event_audit: name the fused task forms and types 0/10/179–184/190/191/273 |
| #260 | hc_device_check: bound floors at 1e-6, one ulp per unpinned rounding |
| #261 | E3 combine: a warp's rows' weight loads issued together, routing scan once per warp (R1 −35% cycles) |
| #262 | test_single_card: bench-w4a8 dry-run subprocess timeout 60 → 300 s |
| #263 | `v41_pow2_scale` without `__fdiv_rn` again (C7509 regression from #239) |
| #264 | rmsnorm eps from the config (patch 0028): rmsnorm_hopper and the fused q_b prenorm take `rms_norm_eps` as a task param |
| #265 | node-run3: accept's verdict pattern, profile timeout 30 min over its 25 min cap |

## Tracker: O1–O4 and the fusion items

Status at main `e40f026` (2026-10-28, after #265). *Merged* = on main; *in flight* = merged prerequisites
exist, the deliverable itself does not; *not started* = no commit on main.

| item | owner | status | evidence / next step |
|---|---|---|---|
| O1 reference check | si-engram (script via si-rank0) | in flight: script merged, device verdict pending | #189, #191, #196, #198, #202 merged. Next: `REFERENCE-CHECK:` on the next rental (node-run3 steps ref-l2 / ref-l4 / ref-full, #203) |
| O2 packed linear / C7509 / profile | si-preflight; NVSHMEM externs si-manifest | in flight | Profiler #200, `MPK_PROFILE` #205, node-profile #208 merged; per-hop latency line #218 (synthetic profile recovers the simulator's 1.50 µs). C7509 extern removal **merged** #220–#223: worker_kernel goes 24 extern calls / 135 regs / C7509 → 0 calls / 132 regs / no C7509 / 0 spills (queue gate PASS at a7c63e6); the single-kernel `persistent_kernel` mode keeps C7509 and no run launches it (#223). Open: the on-node `MPK-PROFILE:` decode of the serial chain and the packed-linear microbench at release shapes. **Node risk:** the megakernel now traps unless NVSHMEM job connectivity is P2P with atomics — run `scripts/nvshmem-selftest.sh` first; it FAILs cleanly before the kernel would trap (#221), and node-run3 now SKIPs its world-4 steps by name without `NVSHMEM-SELFTEST: PASS` (#230) |
| O3 batched prefill / R-row dispatch | si-world4 (si-h4) | in flight | #184, #185, #192, #193, #201, P-attn #195, P-moe (a) #210 merged; **P-moe (b) merged** #226 (patch 0020, tasks bounded by the step's tokens), the 0015 strided-view `q_a_norm` bug at R>1 fixed in #227 (old layout 281.76 ulp; NORM-DEVICE-CHECK PASS), and **P-index merged** #228 (patch 0024, ATTN-DEVICE-CHECK PASS at 13 cases). Sonnet audit of #226/#227/#228: no findings. Open: a device chunked-prefill run |
| O4 4-rank allreduce alpha | si-manifest | in flight: tooling merged, alpha unmeasured | #181 (tooling), #187 (per-world bench wiring), #194 (chained-latency alpha) merged. No `alpha-measured-4xh200.json` exists; run 2's collective share stays null until `WORLD=4 bash scripts/nvshmem-alpha.sh` runs on a rental |
| Correctness: zero rows / top-k / q RoPE | si-green | merged | #206 (0016), #209 (0017), #211 (0018, b731c76); ATTN-DEVICE-CHECK PASS on sm_89 for all 11 cases × 2 block sizes (#211). Run-2 ITL predates all three |
| Fusion metric CLI (`CRITICAL-PATH:`) | si-preflight | merged | #217: on the run-2 world-4 graph it prints `CRITICAL-PATH: 922 hops, 372 single-task events` (57,010 tasks, 2,208 events, rank 0), confirming the 922-hop figure this plan is costed on |
| hc R-row row-skip | si-preflight | merged | #216, patch 0019: an R-row plan's hc tasks compute only the step's live rows; `HC-DEVICE-CHECK --rows 8 --active 3: PASS sm_89`, rows past the step unchanged |
| P1 norm into hc_pre_apply (−80 hops) | si-preflight | merged | #231, patch 0021: full world-4 rank-0 register-only `CRITICAL-PATH 922 hops, 420 single-task events; 56,440 tasks, 2,208 events → 841 hops, 339 single-task events; 56,359 tasks, 2,127 events`; HC-DEVICE-CHECK PASS sm_89. Sonnet audit: no findings. **Regression found and fixed:** as merged, P1 broke DSpark outputs — it fused every hc_pre_apply whose x is next read only by an rmsnorm, but the DSpark heads read x after the launch (verify features at layers 37–39, the draft head's pre_apply), leaving x unwritten; plain decode unaffected. Fixed in #238 (DSpark-marked pre_applies keep their output; registration refuses a dropped DSpark output by name), and #241 adds the event_audit writes check that catches this class (`FAIL when a task reads an allocated buffer no task writes`) |
| P2 hc_post + next hc_pre_apply | si-preflight | merged | #240, patch 0022 (DSpark-marked pre_applies keep their own task): on its stack, `CRITICAL-PATH 801 hops / 339 single-task / 52,919 tasks / 1,767 events → 721 / 259 / 52,839 / 1,687`. Stack-local: not added to E3's number below until a combined main graph is recorded |
| P3 split_mixes + sinkhorn | si-preflight | dropped | Dropped by the coordinator; patch 0023 became W1 instead. The sinkhorn work landed as W2/W2b below |
| hc W1: prenorm K-split (patch 0023) | si-preflight | merged | #246: hc_prenorm over 64 K-slice tasks, reduced in split; warm 4070 Ti 72.7 → 3.5 µs + 2.7 µs split_partial; CRITICAL-PATH unchanged |
| hc W2: sinkhorn one warp/row | si-preflight | merged | #247: 16.4 → 3.2 µs, no graph change |
| hc W3: vectorised pre_apply/post | si-preflight | merged | #248: post_pre_apply_norm 12.1 → 4.8 µs, pre_apply 4.3 → 2.5 µs; per hc site ~105 → ~14 µs across W1–W3 |
| hc W2b: sinkhorn inside split (patch 0034) | si-preflight | merged | #253: split_partial + sinkhorn 2.6 + 3.1 µs in two tasks → 4.5 µs in one; events 1,487 → 1,407, hops unchanged |
| Combined world-4 graph on main | — | measured (register-only) | **681 hops, 1,487 events** with all patches (#248; 1,407 events with W2b, #253), against run 2's 922 hops / 2,208 events. Hop-count reduction alone does not close the step budget: see the warm task-time table and the run-3 question below |
| E1 q_a_norm into q_b_proj (−40) | si-manifest | merged | #243, patch 0025 (`v41_linear_packed_norm`, TaskType 191): 801 → 801 hops alone (the q and kv branches tie at the split; pairs with A1), −32 tasks/−32 events on its recheck; PRENORM-DEVICE-CHECK PASS, COMPILE-ONLY PASS with C7509=0 |
| E2 silu_mul into w13 epilogue (−80) | si-world4 | merged | #237, patch 0027: silu_mul with the **SwiGLU clamp (`swiglu_limit` 10) fused in for shared and routed experts** (the CPU shared_act now clamps too; R=1 ids may change where an activation exceeded 10, by intent). CRITICAL-PATH world 4 rank 0: 841 → 801 hops, 2,127 → 1,767 events; MOE-DEVICE-CHECK PASS 13 cases. The clamp correctness item is closed |
| E3 moe_combine into experts_w2 epilogue (−80) | si-world4 | merged | #242, patch 0031 (number assigned at landing): experts_w2 + shared_w2 + moe_combine accumulate into the rank partial the allreduce reads. On its stack: 801 → 761 hops, 52,919 → 45,559 tasks, 1,767 → 1,567 events; MOE-DEVICE-CHECK PASS 17 cases |
| K1 split-K (o_proj, shared_w2, wv_group) | si-world4 | not started | Patch 0030 in the coordinator's table |
| P-fp4 branch-free E2M1 decode | si-world4 | merged | #244, patch 0032: header-only, bit-exact (34/34 case outputs identical); warm kernel-only on the 4070 Ti — experts_w13+act 98.5 → 52.6 µs, experts_w2 64.1 → 32.9 µs, E3 fused task 76.3 → 46.5 µs |
| Single-CTA task times (sm_89) | si-manifest | measured (4070 Ti) | Tested 2026-10-28, warm card, 256 threads, R=1, world-4 rank-0 release instantiations (`/data/tmp/si-manifest-timing/time.cu`, `run.txt`): ~3 µs launch floor per task; internal times — swa_kv_store 1.7 µs, kv_compress C2/C1 2.7/1.7 µs, index_q_prep 4.0 µs, rmsnorm (K=5120) 1.7 µs, argmax_reduce 0.6 µs; no task over 20 µs. `argmax_partial_sm100` cannot run below sm_90 (cutlass NamedBarrier → brkpt); the ampere proxy was timed at 9.8 µs instead |
| Hop latency (sm_89) | si-manifest | measured (4070 Ti); H200 untested | Chain 1.97 µs/hop, 64-wide all-to-all 5.86 µs/hop, 128-wide 11.77 µs/hop (`/data/tmp/si-manifest-hop/hop.py`, `final.txt`); device-profile cross-check: chain 2.05 µs, fan-64 on-path median 5.12 µs. These are the first measured per-hop costs against the ~4 µs/hop budget above — on sm_89, not the H200; the same script should run on the node in run 3 |
| rmsnorm eps from config | si-manifest | merged | #264, patch 0028: rmsnorm_hopper and the fused q_b prenorm take `rms_norm_eps` as a task param (was hard-coded 1e-6f vs the config's 1e-20). Closed |
| A1 kv_gather into split | si-green (design) | not started | Design only in the fusion brief |
| A2 attn_inverse_rope into merge epilogue | si-green (design) | not started | — |
| A3 index_q_prep into index_q_proj epilogue | si-green (design) | not started | — |
| A4 swa_kv_store into q_a_kv_proj epilogue | si-green (design) | not started | — |
| DSpark draft source (MTP in plan) | si-engram (draft stack), si-green (1(b)) | in flight | Draft block pass plan merged #232 (`builders/dspark_draft.py`, `--dspark-draft K`), CPU executor runs it #233, mark_features over k+1 rows #234, and **the device draft block landed in #239** (patch 0026: position base, block gather, the store's accepted count; ATTN-DEVICE-CHECK PASS sm_89, 16 cases). The verify features survive P1 via #238. Still missing on device: the k+1-row target verify producers (dspark_target_ids and its three features) as a running step |
| DSpark acceptance + rollback in scheduler | si-green | not started | R-ring rollback design is in [dspark-multirow.md](dspark-multirow.md) (P-rings merged as patch 0012); no scheduler acceptance code on main |
| DSpark acceptance-rate measurement | si-green | not started | Needs a device DSpark step; no measured acceptance exists at any k |

## Warm task times (4070 Ti, sm_89; the night's main story)

Measured warm on the local card at the release instantiations (PR bodies above); sm_89 timings, not H200.

| task / op | before | after | via |
|---|---|---|---|
| kv_gather (the op) | 317 µs (1 task, 316.8 µs) | 7.6 µs (10 tasks at 7.5 µs) | T1, patch 0029 (#256) |
| hc per site | ~105 µs | ~14 µs | W1–W3 (#246–#248); prenorm alone 72.7 → 3.5 + 2.7 µs |
| FP4 experts_w13 + act | 98.5 µs | 52.6 µs | P-fp4 branch-free decode (#244) |
| experts_w13 + act, widened | 56.9 µs (128 cols) | 14.9 µs (32 cols) | MoE widening, patch 0033 (#249; A/B switch #254) |
| experts_w2 | 64.1 µs | 32.9 µs | P-fp4 (#244) |
| attend_split (64 heads) | 87.7 µs/task | 49.2 µs/task | split v2 (#257); at world 4 (16 heads) v2 = v1 at 26.5 µs, follow-up to 20.5 µs reported in the same PR |

Pending branch findings (si-manifest, tested on sm_89, not on main): `router_topk` row-parallel
(bit-exact 18/18; R1/5/8 11,927/16,011/19,793 cycles vs baseline 12,861/52,234/82,394) and
`index_q_prep` row-parallel (bit-exact 10/10; 3,400/13,517/21,129 vs 7,804/36,445/57,880). The NVL
fallback for nvshmem-selftest (prints `NVLS: yes|no`, PASSes on all-pairs P2P atomics, node-run3 exports
`MPK_ALLREDUCE=oneshot`) is tested at WORLD=1 and **blocked on patch 0030 adding `oneshot` to wire
ALLREDUCE_STRATEGIES**; the 4-PE NVL behaviour is source-only until the node. A C7509 gate guard
(compile-sm90) A/B is re-running on current main.

## Not established

- Any corrected-model ITL/TTFT: the first post-fix device run has not happened (run 3, #203/#204).
- World-4 collective alpha and share of ITL; DSpark acceptance at any k; reference-token correctness
  (O1's device verdict). The 1000 tok/s figure is a target with the derived budget above, not a projection
  from a measured acceptance rate.
- Engram on the device: dropped in every device run so far (layers [1,14]); its tables are planned
  host-resident — 188.83 GiB shared host FP8, 0 B table HBM per rank (STATUS, PR #9) — with no device
  Engram result yet.
- The run-3 open question (coordinator): the ~24 ms gap on the H200 between the warm sm_89 task/hop
  numbers above and a 3–4 ms step — allreduce alpha × 81, plus the wgmma-only tasks that cannot run on
  sm_89. DSpark acceptance on the device is likewise unmeasured; #258 gives the reference-side tau tool
  (`DSPARK-ACCEPT`, k=1/2/4/5), not a device acceptance rate.
