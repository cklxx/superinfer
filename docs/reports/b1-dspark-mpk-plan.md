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

## Merged PRs #184–#235 (GitHub, `gh pr list --state merged`)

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

## Tracker: O1–O4 and the fusion items

Status at main `9e1a740` (2026-10-27, after #235). *Merged* = on main; *in flight* = merged prerequisites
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
| P1 norm into hc_pre_apply (−80 hops) | si-preflight | merged | #231, patch 0021: full world-4 rank-0 register-only `CRITICAL-PATH 922 hops, 420 single-task events; 56,440 tasks, 2,208 events → 841 hops, 339 single-task events; 56,359 tasks, 2,127 events`; HC-DEVICE-CHECK PASS sm_89. Sonnet audit: no findings |
| P2 hc_post + next hc_pre_apply | si-preflight | in flight | Patches 0022/0023 (coordinator's patch table): 841 → 761 hops, 1,887 events (coordinator-reported, not yet on main) |
| P3 split_mixes + sinkhorn | si-preflight | in flight | With P2 above (0022/0023) |
| E1 q_a_norm into q_b_proj (−40) | si-manifest (fusion patch table) | in flight | Patch 0025: 0 hops alone (the q/kv tie); pairs with A1 (coordinator-reported) |
| E2 silu_mul into w13 epilogue (−80) | si-world4 | in flight: gating | Patch 0027: 922 → 882 hops at R=1 (−40, not −80; a shared/routed tie E3 is expected to release). **Also carries the missing SwiGLU clamp** (`swiglu_limit` 10) for routed and shared experts — an open correctness item on device until this lands; #235's reference check now names the steps over the limit |
| E3 moe_combine into experts_w2 epilogue (−80) | si-world4 | not started | Patch 0029 in the coordinator's table |
| K1 split-K (o_proj, shared_w2, wv_group) | si-world4 | not started | Patch 0030 in the coordinator's table |
| rmsnorm eps from config | si-manifest | in flight | Open correctness item: `rmsnorm_hopper` hard-codes 1e-6f vs the config's `rms_norm_eps` 1e-20 (the CPU follows the config; P1's fused epilogue already uses the plan eps, #231). Fix is patch 0028 |
| A1 kv_gather into split | si-green (design) | not started | Design only in the fusion brief |
| A2 attn_inverse_rope into merge epilogue | si-green (design) | not started | — |
| A3 index_q_prep into index_q_proj epilogue | si-green (design) | not started | — |
| A4 swa_kv_store into q_a_kv_proj epilogue | si-green (design) | not started | — |
| DSpark draft source (MTP in plan) | si-engram (draft stack) | in flight | Draft block pass plan merged #232 (`builders/dspark_draft.py`, `--dspark-draft K`), CPU executor runs it #233, mark_features over k+1 rows #234. The device draft/verify producers are still missing: `execute-dspark.sh --device --dry-run` on cbc52fd named `no k + 1-row target verify pass … and no k-row draft block pass` (multi-row producers since merged: P-attn/P-moe/P-index) |
| DSpark acceptance + rollback in scheduler | si-green | not started | R-ring rollback design is in [dspark-multirow.md](dspark-multirow.md) (P-rings merged as patch 0012); no scheduler acceptance code on main |
| DSpark acceptance-rate measurement | si-green | not started | Needs a device DSpark step; no measured acceptance exists at any k |

## Not established

- Any corrected-model ITL/TTFT: the first post-fix device run has not happened (run 3, #203/#204).
- World-4 collective alpha and share of ITL; DSpark acceptance at any k; reference-token correctness
  (O1's device verdict). The 1000 tok/s figure is a target with the derived budget above, not a projection
  from a measured acceptance rate.
