# B1 DSpark + MPK: batch-1 decode toward 1000 tok/s

Target set by the user 2026-10-27 ~20:30: batch-1, per-user decode toward 1000 tok/s, with DSpark speculative
decoding running inside the MPK megakernel. Multi-user batching is not a goal. The target is staged
(2026-10-28): **700 tok/s first, then 1000**. The release draft block is `dspark_block_size = 5`, so
k ≤ 5, a verify step runs R = k + 1 ≤ 6 rows, and τ ≤ 6 accepted tokens per step. Every number below is labelled
**measured** (a device or log record), **derived** (arithmetic on measured/stated inputs), or **estimated**
(a roofline/model, not a measurement).

## Arithmetic

| quantity | value | kind / source |
|---|---|---|
| Target rate, batch 1 | 1000 tok/s for one user | user target |
| Staged target | 700 tok/s first, then 1000 tok/s | user target, staged 2026-10-28. 700 tok/s = 1.43 ms per output token |
| Draft block | k ≤ 5 (`dspark_block_size = 5`), R = k + 1 ≤ 6 rows, τ ≤ 6 | release config |
| 700 tok/s step budget | ≤ 4.09 ms for a 6-row step | derived: τ 2.86 (measured, DSPARK-ACCEPT k=5 below) / 700 tok/s. This supersedes the earlier estimate from an assumed p 0.8 → τ 3.7 → step ≤ 5.3 ms |
| Run-3 step (R1, no DSpark) | ITL 10.77 ms (92.9 tok/s), was 57.953 ms in run 2 | **measured**, 2026-10-28, 4×H200 NVL, oneshot allreduce, main `fdebdb2` (`/data/tmp/run3/findings.md`); bench-local (local-copy AR) 10.20 ms, profile iteration median 10.34 ms |
| Run-3 DSpark step (k=5, in-kernel) | 166.8 tok/s, τ 2.739, ITL 5.994 ms | **measured**, run 3, world 4 (`DSPARK-STEP: PASS … decoded=6441 passes=2352`); per prompt τ/ITL from prose 2.17/7.54 ms to math 4.05/4.01 ms, chat-zh 1.83/8.85 ms |
| DSpark acceptance (reference-side) | τ k=1 1.72, k=2 2.22, k=4 2.75, k=5 2.86 (p ~0.70); code 5.16, chat-zh 2.02 at k=5 | **measured**, run 3 `DSPARK-ACCEPT: PASS` 6 prompts, 1536 greedy ids, block 5; reproduced by mpk-dspark4 (below): same τ k=1/2/4, the 5-chain replay 2.866 |
| mpk-dspark4 tree / confidence replay | best tree 5,1,2 (10 rows) τ 3.10 (+8% over the 5-chain); 4,2,2 (13 rows) 3.08. Confidence cut lowers τ **and rows**: thr −1.0 gives τ 2.79 at 4.24 mean rows vs 2.87 at 6 — it pays only if step cost tracks live rows | **measured** (replay of the same accept log), mpk-dspark4 2026-10-28, `DSPARK-TREE`/`DSPARK-CONFCUT` (`/data/tmp/dspark4/pull/x/steps/accept.log`) |
| mpk-dspark4 verify routing | a 6-row verify routes 36 slots to 21.4 distinct experts per layer (1.68 slots/expert); the busiest of 4 EP ranks holds 14.0 slots → 7.7 distinct | **measured**, mpk-dspark4 `DSPARK-ROUTES` (40 layers × 527 steps) |
| World-4 collective alpha / hop | alpha 3.87 µs (oneshot 1×5120 bf16); hop chain 1.47 µs, in-graph hop median 0.96–0.99 µs | **measured**, run 3 on the node. This replaces the unmeasured-alpha caveat below at world 4 |
| Run-3 profile path | 10.33 ms = exec 6.60 + worker-queue holding 2.63 + latency 1.10 (rank-0 critical path, 848 tasks) | **measured**, run 3 profile. Holding is mostly real work filling 128 workers: a baked list schedule gains nothing, the oracle ceiling is −0.35 ms, dynamic dispatch at +1 µs is worse (si-preflight replay) |
| MoE allreduce skew | ~52 µs median per MoE call (EP expert-load imbalance at R1); attention skew ~6 µs; together ~2 ms/token | **measured**, run 3 (si-world4). In-graph allreduce = 6.8 µs + arrival skew vs the 3.87 µs alpha. Hence the TP-in-expert cut (#316) |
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
   plan), acceptance and rollback in the scheduler, acceptance-rate measurement on the device. All three
   have since landed and measured in run 3 (see the tracker); at the brief's writing none had started.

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

## Merged PRs #184–#316 (GitHub, `gh pr list --state merged`)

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
| #266 | Docs: this tracker, batch #246–#265 |
| #267 | hc W1 rows-inner: hc_prenorm_partial reads its fn slice once for all rows (R5 7.1 → 4.4 µs) |
| #268 | MPK_ALLREDUCE=oneshot (patch 0030): one-shot P2P tile allreduce next to nvls and allgather |
| #269 | nvshmem-alpha without NVLS (H200 NVL): oneshot timed as the node's collective |
| #270 | attend_split: tail score step for odd TILE_ROWS (fixes the sm_90 release compile broken by #257) |
| #271 | node-run3: background reference conversion after setup; accept est 45 / timeout 60 / cap 55 |
| #272 | hc (patch 0035): pre_apply / split / post one task per row in an R-row plan |
| #273 | mma w13+act: routed experts' W13 + SwiGLU on tensor cores (mma.sync m16n8k16 bf16) |
| #274 | mma combine: E3's routed W2 on tensor cores |
| #275 | mma linear: v41_linear_packed's FP8 dots on tensor cores past one live row |
| #276 | attend_split v2: heads per warp pass from the task's head count (world 4: 26.5 → 20.5 µs/task) |
| #277 | 0038: DSpark draft gather reads the block from its own buffer; the ring holds the window only |
| #278 | C7509 guard: COMPILE-ONLY fails on a CALL in worker_kernel (sm_90); gate step compile-sm90 |
| #279 | router_topk row-parallel: one warp per row, scores in registers (82.4K → 19.8K cycles at R8), bit-identical |
| #280 | index_q_prep row-parallel: warps take (token, head) rows in registers (57.9K → 21.2K cycles at R8) |
| #281 | NVL fallback: nvshmem-selftest prints `NVLS: yes\|no` and P2P-atomics as facts, PASSes without NVLS; node-run3 picks oneshot on NVL |
| #282 | argmax_partial row-parallel (139.9K → 25.9K cycles at R8); argmax ties to the lowest id across ranks too |
| #283 | attention: inverse_rope runs as the merge's epilogue (patch 0036), one task and one hop fewer per attention block |
| #284 | index_topk: bitonic chunks + rank by binary search (46 → 4.9 µs at C2, 7.2 µs at C1), ids identical |
| #285 | index_logits: 8 tokens per q read, 16 B loads (33.9K → 9.4K cycles/task), bit-identical |
| #286 | attention: swa_kv_store runs in the kv_gather's tasks (patch 0039), one task and one hop fewer per SWA layer |
| #287 | moe_combine: routed W2 rows/scales through a per-warp 3-stage cp.async ring (cold R5 124.6K → 71.3K cycles), bit-identical |
| #288 | experts_w13+act: the same cp.async ring in (chunk, pair) units (cold R5 122.4K → 80.4K cycles), bit-identical |
| #289 | swa_kv_store row-parallel: a warp per KV row in registers (fused R8 27.7K → 11.0K cycles), bit-identical |
| #290 | dspark step graph (accept/rollback slices 2–3): target/front/draft/back plans in one kernel of k+1 tokens under MPK_SPEC_DECODE |
| #291 | 0040: v41_dspark_accept (TaskType 192): verify, prefill count, golden and draft position in one task |
| #292 | 0040 (2): v41_dspark_collect (TaskType 193), one batched Markov embed + confidence; the step graph compiles at sm_90 |
| #293 | wire --register-only --seq-len N: the plan at an N-token context; CRITICAL-PATH numbers at 4096+256 |
| #294 | hc_device_check --time --cold: each launch after an L2 flush, for the cold-L2 scoreboard |
| #295 | node-run3 hop step: hop_criteria prints whether a last-arriver hc_post (e) and merge win at R 1/5/8, warm and cold |
| #296 | node-run: install huggingface_hub<1 + hf_transfer when missing; node-run3 exports OMPI_ALLOW_RUN_AS_ROOT |
| #297 | scripts/spec_step.py: SPEC-STEP, prepare_next_batch per decode step with/without MPK_SPEC_DECODE (~9.3–9.8 µs/step either way, 4070 Ti) |
| #298 | attend_split on tensor cores: mma.sync bf16 with hi/lo q and p (16 heads, tile 64: 55.0K → 13.8K cycles warm, 68.0K → 20.6K cold); NOT bit-identical |
| #299 | 0041: prefetch a prelaunched task's weights into L2 while its worker waits (linear_packed, linear_packed_norm) |
| #300 | 0041: the combine's shared-expert W2 rows and scales prefetched too |
| #301 | DSpark step graph at world 4: the heads' Markov chain cut vocab-parallel |
| #302 | node-dspark.sh: the in-kernel DSpark step graph at world 4 (DSPARK-STEP); --dry-run registers every rank on CPU |
| #303 | attend_merge + rope: float4 partial loads, next quad's loads before this quad's stores (cold 19.1K → 9.7K cycles), bit-identical |
| #304 | persistent_kernel: MPK_ENABLE_PROFILING records only; it no longer ends every request after one iteration |
| #305 | router_topk: active list from a shared-memory bitmap of the picks (R1/5/8 11.9K/16.3K/20.4K → 9.8K/10.8K/11.2K cycles), bit-exact |
| #306 | plan_rows: fixed-row modules clamp a pass's token count to their own rows; fixes the world-4 step graph's oneshot overrun (run 3's DSpark hang) |
| #307 | v41_linear_packed BATCH-1: a warp keeps RU output rows' loads in flight (H200: q_b 25.4 → 15.5 µs, q_a_kv 16.0 → 11.4, index_q 15.9 → 11.0, o_proj 16.1 → 13.4), bit-identical |
| #308 | attend_split: pad the gathered width to equal split shares (fixes the rows % splits assert below 1024 extent) |
| #309 | attn_device_check --topk N --window-pad P: padded window rows through gather/split/merge |
| #310 | wire: split q_b_proj into two uniform ops when its launch event would exceed the 128 workers (MPK_QB_SPLIT) |
| #311 | moe combine mma: K in whole 32-groups (the TP-in-expert slice K 576); moe_device_check --inter 576 |
| #312 | nvshmem-alpha: ALPHA_TILE tile width; ALPHA_TILES="128 512 640" measures each width |
| #313 | node-dspark: DSPARK_BASE runs MPK's non-speculative greedy first and holds the step graph's ids to it |
| #314 | node-profile: keep rank 0's raw profile as raw-rank0.tar.zst; node-collect leaves the full .bin out |
| #315 | wire: MPK_ALLREDUCE_TILE_COLS (default 128) sets the in-graph allreduce tile width (512 → 10 tile tasks instead of 40) |
| #316 | MoE TP-in-expert cut (MPK_MOE_LAYOUT=tp, now the default; ep is the opt-out): every rank holds intermediate columns [576r, 576r+576) of every routed expert |

## Tracker: O1–O4 and the fusion items

Status at main `fd6d56e` (2026-10-28, after #316). *Merged* = on main; *in flight* = merged prerequisites
exist, the deliverable itself does not; *not started* = no commit on main.

| item | owner | status | evidence / next step |
|---|---|---|---|
| O1 reference check | si-engram (script via si-rank0) | device verdicts measured in run 3 (2026-10-28) | **ref-full PASS** (40 layers, 1100 in / 32 out, ids 32/32, max deficit 0.000); **ref-l2 PASS** (29/32, max deficit 0.84); **ref-l4 FAIL** at step 21 (deficit 1.28, isolated misses that recover) from indexer selection precision — reference FP4 E2M1 + E8M0/32 q,k vs MPK E4M3; ref-l4 passes at 972 in (25/32, top-5 32/32, selection inactive). FP4 indexer in progress |
| O2 packed linear / C7509 / profile | si-preflight; NVSHMEM externs si-manifest | in flight | Profiler #200, `MPK_PROFILE` #205, node-profile #208 merged; per-hop latency line #218 (synthetic profile recovers the simulator's 1.50 µs). C7509 extern removal **merged** #220–#223: worker_kernel goes 24 extern calls / 135 regs / C7509 → 0 calls / 132 regs / no C7509 / 0 spills (queue gate PASS at a7c63e6); the single-kernel `persistent_kernel` mode keeps C7509 and no run launches it (#223). The C7509 gate guard is now merged (#278: compile-sm90 fails on a CALL in worker_kernel). Run 3 measured the on-node profile (10.33 ms path, above). **Node risk:** the megakernel now traps unless NVSHMEM job connectivity is P2P with atomics — run `scripts/nvshmem-selftest.sh` first; the NVL fallback is merged (#281: PASSes on all-pairs P2P atomics without NVLS, node-run3 exports `MPK_ALLREDUCE=oneshot`) |
| O3 batched prefill / R-row dispatch | si-world4 (si-h4) | in flight | #184, #185, #192, #193, #201, P-attn #195, P-moe (a) #210 merged; **P-moe (b) merged** #226 (patch 0020, tasks bounded by the step's tokens), the 0015 strided-view `q_a_norm` bug at R>1 fixed in #227 (old layout 281.76 ulp; NORM-DEVICE-CHECK PASS), and **P-index merged** #228 (patch 0024, ATTN-DEVICE-CHECK PASS at 13 cases). Row-parallel rewrites since merged: router_topk #279/#305, index_q_prep #280, index_logits #285, swa_kv_store #289, argmax_partial #282, hc per-row tasks #272 (patch 0035). Open: a device chunked-prefill run |
| O4 4-rank allreduce alpha | si-manifest | measured in run 3 | Oneshot alpha 3.87 µs (1×5120 bf16), hop chain 1.47 µs on the 4×H200 NVL node (2026-10-28, main `fdebdb2`); in-graph allreduce 6.8 µs + arrival skew (MoE skew ~52 µs median from EP imbalance), which motivated TP-in-expert (#316, default still ep) and the tile-width A/B (#312/#315) |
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
| K1 split-K (o_proj, shared_w2, wv_group) | si-world4 | not started | Its planned patch number 0030 landed as the oneshot allreduce (#268); K1 takes the next free number when it lands |
| Run 3 (2026-10-28, 4×H200 NVL, main `fdebdb2`, oneshot) | coordinator | measured | R1 ITL 10.77 ms (92.9 tok/s) vs run 2's 57.953 ms; in-kernel DSpark k=5 at 166.8 tok/s (τ 2.739, ITL 5.994 ms); alpha 3.87 µs, hop 1.47 µs; profile path 10.33 ms = exec 6.60 + queue holding 2.63 + latency 1.10. The run-3 tree predates #298 (mma split), so attend_split there is 33.7 µs/task on H200. The instance vanished at ~07:02 local (not destroyed by us); the last collect was lost, so some verdicts survive only as recorded lines in `/data/tmp/run3/findings.md` |
| mpk-dspark4 (2026-10-28, 4 of 8 H200, France machine 35021, reference only, ~$33) | coordinator | measured | A reference-only run (no MPK decode) to re-measure acceptance with the tree/confcut/routes replays run 3 could not: `DSPARK-ACCEPT: PASS` reproduces run 3 exactly (τ k=1/2/4 1.72/2.22/2.75, the 5-chain replay 2.866 over 528 steps; 700 tok/s needs a step ≤ 2.46/3.18/3.93 ms at k=1/2/4, ≤ 4.09 ms at k=5). Trees buy little: best 5,1,2 (10 rows) τ 3.10, 4,2,2 (13 rows) 3.08. The confidence cut lowers τ but also rows — thr −1.0 gives τ 2.79 at 4.24 mean rows vs 2.87 at 6 rows — so it pays only if step cost tracks live rows (the in-kernel cap is patch 0051, si-manifest, MPK_CONF_CAP, default off; design /data/tmp/si-briefs/confidence-cap-design.md). Routing: a 6-row verify's 36 slots hit 21.4 distinct experts/layer. 4-rank alpha: oneshot 4.07 µs vs nvls 4.53 µs (40 tiles; oneshot loses at 512/640-wide tiles). Setup PASS at T+17 min: hf_xet at 1143 MB/s, the 306.1 GB convert in 493 s. Logs `/data/tmp/dspark4/pull/x/steps/`; its accept dir is what run 4 copies onto the node ([four-runbook.md](four-runbook.md)) |
| act_quant as target spec | si-manifest (fidelity) | decision, staged | The reference act_quants every quantized GEMM input (E4M3/32, UE8M0); MPK keeps bf16. Decision (2026-10-28): act_quant is the target spec, staged — CPU deficit experiment + FP8-mma speed sizing first. FP8 mma is parked behind it. CPU L2 experiment: act_quant 0/1 barely moves argmax agreement (30/32 vs 28/32 against the reference), so this is a fidelity-spec decision, not a measured fix for ref-l4 |
| FP4 indexer | si-manifest | branch committed, not on main | Committed as `f148e24` on `si-manifest-fp4idx` (based on `d1bb7a6`; design `/data/tmp/si-manifest-split/fp4-indexer-design.md`). Tested sm_89 + CPU: index_q_prep, index_k_store and index_logits bit-exact against the CPU runtime (INDEX-FP4-CHECK, LOGITS-, QPREP-, KSTORE-DEVICE-CHECK, ATTN logits cases), and the CPU runtime bit-exact against an independent statement of the reference's fp4_quant_kernel + score expression. Source-only until the next node run: the match against the reference itself (`index_fp4_proof.py`: the cast, per-rank partials, final NCCL residual, top-512 moves, eq+ek spread, act_quant flips on q, RoPE-table flips). Known residuals: RoPE angles (ours float64→fp32 tables vs reference fp32 angles + complex64), group sum (ours fp32 sum, round once vs reference NCCL bf16 add), spread (reference einsum exact only while eq+ek ≲ 2¹⁰) |
| hc_post per-tile in the allreduce (option A) | si-preflight | building | Decision (2026-10-28): the leftover hc_post is column-local once attn/ffn norms move into consumers' prologues, so it tiles into the oneshot allreduce's own tiles — no last arriver, no single-block cost, at any R (possibly the better form of (e) for R > 1; `/data/tmp/si-briefs/e-r1.md`) |
| router BF16 task (patch 0043) | — | building | As of the 2026-10-28 batch |
| argmax_tasks > 1 | — | parked (t700 list) | The world-4 head runs one argmax_partial task per rank over 32320 rows (~15 µs/step after #282, estimated). Splitting over several SMs is a plan change: `build_v41_graph` argmax_tasks, tp_shard's vocab % tasks check, slots/reduce grow by world × tasks |
| C7509 trap: non-uniform `__shfl_*_sync` | si-manifest | merged guard (#278) + trap recorded | A `__shfl_*_sync` the compiler can't prove warp-uniform (a row loop over `threadIdx.x / 32`) compiles to a CALL (WARPSYNC+SHFL subroutine), which is C7509 in worker_kernel and slow. Take the warp index from lane 0 (`__shfl_sync(0xffffffff, threadIdx.x / 32, 0)`, as warp_id() does). Found in swa_kv_store row-parallel (#289): 164 CALLs → 0, tested by cuobjdump CALL count on sm_89 and sm_90a harness builds |
| hc_post_pre_apply_norm staging fix | si-manifest | tested, dropped by agreement | Tested sm_89 (`/data/tmp/si-manifest-hc`): the task is near its single-SM floor (~110 KB through one SM per row task; warm cycles: landing ~2.5K, compute 2.9K, sum-of-squares 2.4K as a 160-deep serial FMA chain per lane, scale 0.7K). A bit-identical cp.async+smem staging cut cold 13.2K → 10.2K cycles, warm unchanged — ~0.09 ms/step, not worth a 70 KB smem contract on a tail callee, so dropped. Parked instead: split each row over ~4 CTAs; after the reduction is rewritten, 4 interleaved accumulators per lane in fixed order pass hc_device_check's 1-ulp bar and save ~1.8K cycles but change bits vs main, so not standalone |
| P-fp4 branch-free E2M1 decode | si-world4 | merged | #244, patch 0032: header-only, bit-exact (34/34 case outputs identical); warm kernel-only on the 4070 Ti — experts_w13+act 98.5 → 52.6 µs, experts_w2 64.1 → 32.9 µs, E3 fused task 76.3 → 46.5 µs |
| Single-CTA task times (sm_89) | si-manifest | measured (4070 Ti) | Tested 2026-10-28, warm card, 256 threads, R=1, world-4 rank-0 release instantiations (`/data/tmp/si-manifest-timing/time.cu`, `run.txt`): ~3 µs launch floor per task; internal times — swa_kv_store 1.7 µs, kv_compress C2/C1 2.7/1.7 µs, index_q_prep 4.0 µs, rmsnorm (K=5120) 1.7 µs, argmax_reduce 0.6 µs; no task over 20 µs. `argmax_partial_sm100` cannot run below sm_90 (cutlass NamedBarrier → brkpt); the ampere proxy was timed at 9.8 µs instead |
| Hop latency (sm_89) | si-manifest | measured (4070 Ti); H200 untested | Chain 1.97 µs/hop, 64-wide all-to-all 5.86 µs/hop, 128-wide 11.77 µs/hop (`/data/tmp/si-manifest-hop/hop.py`, `final.txt`); device-profile cross-check: chain 2.05 µs, fan-64 on-path median 5.12 µs. These are the first measured per-hop costs against the ~4 µs/hop budget above — on sm_89, not the H200; the same script should run on the node in run 3 |
| rmsnorm eps from config | si-manifest | merged | #264, patch 0028: rmsnorm_hopper and the fused q_b prenorm take `rms_norm_eps` as a task param (was hard-coded 1e-6f vs the config's 1e-20). Closed |
| A1 kv_gather into split | si-green (design) | not started | Design only in the fusion brief |
| A2 attn_inverse_rope into merge epilogue | si-green (design) | not started | — |
| A3 index_q_prep into index_q_proj epilogue | si-green (design) | not started | — |
| A4 swa_kv_store into q_a_kv_proj epilogue | si-green (design) | not started | — |
| DSpark draft source (MTP in plan) | si-engram (draft stack), si-green (1(b)) | in flight | Draft block pass plan merged #232 (`builders/dspark_draft.py`, `--dspark-draft K`), CPU executor runs it #233, mark_features over k+1 rows #234, and **the device draft block landed in #239** (patch 0026: position base, block gather, the store's accepted count; ATTN-DEVICE-CHECK PASS sm_89, 16 cases). The verify features survive P1 via #238. Still missing on device: the k+1-row target verify producers (dspark_target_ids and its three features) as a running step |
| DSpark acceptance + rollback in scheduler | si-green | merged | The step graph runs target/front/draft/back plans in one kernel of k+1 tokens (#290), accept task 0040/#291, collect task #292, draft-window fixes #277/#306, world-4 graph + launcher + DSPARK_BASE baseline proof #301/#302/#313. Run 3 first hung in iteration 1 (ranks diverged at the draft's oneshot allreduce), fixed by plan_rows (#306); then DSPARK-STEP PASS |
| DSpark acceptance-rate measurement | si-green | measured in run 3, reproduced in mpk-dspark4 | Reference-side τ (DSPARK-ACCEPT, #258): k=5 τ 2.86, p ~0.70; mpk-dspark4 re-measured the same τ k=1/2/4 and the 5-chain at 2.866, plus the tree/confcut/routes replays (row above). In-kernel step: τ 2.739 at ITL 5.994 ms = 166.8 tok/s (world 4, k=5). At τ 2.86, 700 tok/s needs a 6-row step ≤ 4.09 ms |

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

4096+256 scoreboard (si-manifest, tested sm_89, warm vs cold L2, 2 µs/hop;
`/data/tmp/si-manifest-rb4k/`). This supersedes the earlier 5.8 / 12.8 / 19.2 ms R1/R5/R8 line:

| rows | warm step | cold step |
|---|---|---|
| R1 | 4.28 ms | 5.63 ms |
| R5 | 6.12 ms | 8.37 ms |
| R6 | 6.78 ms | 9.31 ms |
| R8 | 7.95 ms | 10.77 ms |

Top three at every R: the MoE pair (experts_w13, moe_combine), then attend_split at
19.1 µs warm / 22.7 µs cold ×40. Row-scaling work since: MoE mma.sync (#273/#274) and
cp.async rings (#287/#288), hc per-row tasks (#272, patch 0035), router_topk / index_q_prep
row-parallel (#279/#280, si-manifest), packed FP8 linears past one live row (#275).

Doc traps (tested): ldmatrix on a row-major tile with 1 KB rows is an 8-way bank conflict —
XOR-swizzle the 16 B chunk with the row % 8; for the split's scores that halved the time
(5.5K → 2.8K cycles). ATTN-DEVICE-CHECK's softmax is near-uniform (q × 0.5), so it passes
mutants that corrupt scores or drop precision terms; use split_device_check (peaked q, NaN in
masked rows) for split changes. The #298 mma split's sm_90a REG/CALL result is a source-level
proxy (split harness only); its float64 worst error is 0.19 of 2⁻¹⁵, not bit-identical.

Still pending (tested on sm_89, not on main at `fd6d56e`): nothing from the earlier
router_topk/index_q_prep/NVL/C7509-guard list — all merged (#278–#282, #285, #289). The
argmax cross-rank tie fix is in #282 (lowest global id wins, as torch.argmax and the CPU
runtime; the old shuffle-tree rule returned rank 2's id 64641 over rank 1's 32329 on an exact
tie — tested sm_89, old-rule mutant FAILs).

## Not established

- 700 tok/s: run 3's DSpark step is 5.994 ms at τ 2.739 (166.8 tok/s); the budget at the measured
  τ 2.86 is a ≤ 4.09 ms 6-row step. Neither the staged 700 nor the 1000 target is measured yet.
- ref-l4 correctness: FAIL in run 3 from indexer selection precision (FP4 indexer in progress);
  ref-full and ref-l2 PASS. The DSpark step's reference greedy prefix was 67/1536 — a fidelity
  number against the reference model, not an acceptance failure.
- Engram on the device: dropped in every device run so far (layers [1,14]); its tables are planned
  host-resident — 188.83 GiB shared host FP8, 0 B table HBM per rank (STATUS, PR #9) — with no device
  Engram result yet.
- Run 3's lost tail: the instance vanished at ~07:02 local on 2026-10-28 (not destroyed by us) and
  the last collect was lost; the follow-up bench/DSpark/profile re-runs on newer mains have no
  node verdicts yet.
