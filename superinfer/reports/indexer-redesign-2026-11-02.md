# Indexer layers redesign: split keys over TP4, fused select, side SMs (CPU design, 2026-11-02)

This report sizes three changes to the eight V4.1 indexer layers. It is CPU only; no GPU was used. Every number is MEASURED (source given) or MODEL (formula in [`data/indexer-redesign-2026-11-02/model.py`](data/indexer-redesign-2026-11-02/model.py)). The bounds below are frozen before any GPU run.

**Verdict.** On the gate workload (real agent trace, run 29 defaults, 7.923 ms per draft), no part clears the 2% bar of 158 µs/step:

- **(a) split keys:** gross 69–93 µs/step before any merge cost. **PARK** for the gate. It is a long-context lever (≥ ~300K tokens) and a KV-capacity lever.
- **(b) fused select:** U 114 µs/step. **PARK.**
- **(c) side SMs:** U 72 µs/step. **STOP** unless (a) ships.

## What runs today (code read, `amd/main` bcdddfefa)

- V4.1 indexers sit on layers 2/8/14 (ratio 2, L/2 keys) and 20/24/28/32/36 (ratio 1, L keys).
- `DeepseekV4Indexer` (`vllm/models/deepseek_v41/attention.py:1318`, "no tensor parallel, just replicated") runs `SparseAttnIndexer`. The C1i consumers 24–36 are dense too: `indexer_sparse_logits` is off by default, so they score all L keys, then mask to layer 20's 2048 candidate blocks.
- Decode path (`sparse_attn_indexer.py`):
    1. DeepGEMM `fp8_fp4_paged_mqa_logits` writes 6 rows × L fp32.
    2. Layer 20 only: `select_candidate_blocks` (block score = max of 8 positions, newest block pinned to +inf, top 2048 by `top_k_per_row_decode`, #499). Layers 24–36: `apply_candidate_mask`.
    3. `get_indexer_topk("auto")`, which resolves to vLLM `cooperative_topk` at 6 rows.
- Index-K caches: four owners, three ratio-2 and layer 20. They are FP8, 132 B an entry (`indexer_kv_dtype` "auto" → fp8; run 29 serve args set nothing).
- **vLLM already has the exact merge (a) needs**, for DCP: `_merge_dcp_topk_global`. Each rank packs its local top-k as (score, global id), the group all-gathers 4 × k, and `StableTopKFromGatheredCandidatesKernel` selects under the key (score desc, id asc). V4.1 asserts that DCP is unsupported with two-level candidates (`sparse_attn_indexer.py:439`). So (a) is "DCP for the indexer only": the MLA KV stays replicated, and the candidate blocks get merged too.

## (a) Split the key range over the 4 ranks

**Design.**

- **Sharding:** 64-key index pages, interleaved: page p lives on rank p mod 4. The cache shards as it grows, and the newest page has one owner.
- **Writes:** compressor and index-K math stay replicated (cheap); only the owner writes the page.
- **Scoring:** each rank runs DeepGEMM logits over its pages, with per-row local visible lengths. The 2D `context_lens` already takes per-row lengths, which covers the causal last page.
- **Per-rank selection:** the local top-512 on every layer. On layer 20, also the local block scores and local top-2048 blocks; the 8-position blocks never straddle a 64-key page.
- **Exchange:** one all-gather per layer. Layers 2–36 send 6 × 512 × 8 B = 24.6 KB a rank. Layer 20 sends 6 × (512 + 2048) × 8 B = 123 KB a rank in the same collective.
- **Merge:** the stable merge. Every rank then holds the same global top-512 (and on layer 20 the same 2048 blocks, which layers 24–36 use to mask their local positions). Localizing ids back to slots works as in DCP.

**Exactness.** Let ≻ be the total order (score desc, position asc), and T the global top-k under ≻. Take x ∈ T on rank r. Fewer than k elements are ≻ x anywhere, so fewer than k are ≻ x on rank r, so x is in rank r's local top-k. Hence T ⊆ the union of the local lists, and the top-k of that union under ≻ is T. Blocks follow the same argument with k = 2048 over block scores.

Two premises make it bitwise:

- **P1.** A logit computed on a shard is bit-identical to the same position's logit in the full pass. Each logit is Σ_h w_h·relu(q_h·k_j) over that position alone, with RoPE already baked into the cache, so this is MODEL until it is checked on H200.
- **P2.** Today's selection uses the same ≻.

On P2, vLLM `cooperative_topk` does not document a tie rule, and it caps recorded ties per CTA (the #499 history). So the guarantee is:

- equal to today's output on every row whose 512th and 513th scores differ;
- on a threshold tie, both paths return a valid top-512 with the same score multiset, but possibly different tied positions.

"Ties included" equality needs today's path pinned to ≻ as well; the cheapest form is the stable kernel on one rank.

The CPU check [`merge_check.py`](data/indexer-redesign-2026-11-02/merge_check.py) covers random, six-valued (tie-heavy), 70%-masked (−inf) and block rows, L 300–80K. Result: **MERGE-CHECK PASS 16/16**. The negative case: when the local selector breaks ties the other way, one tie-heavy row returns a different set with the same scores.

**MODEL (µs/step; 3 ratio-2 + 5 ratio-1 layers).** Per-layer cost is the MEASURED run 29a logits + top-k p50 curve (`attn-stages-run29a-2026-11-02/index-logits-main.log`), interpolated at L and at L/4 keys.

| Workload, L tokens | Today | Sharded, before merge | Gross | Net after merges | e2e |
| --- | --- | --- | --- | --- | --- |
| Real trace p50, 76K | 226.8 | 152.4 | 74.4 | [−94.6, +16.4] | [0.988, 1.002] |
| Real trace mean, 82K | 233.4 | 155.4 | 78.0 | [−91.0, +20.0] | [0.989, 1.003] |
| Real trace p90, 113K | 264.4 | 171.1 | 93.3 | [−75.7, +35.3] | [0.991, 1.005] |
| Synthetic p50, 161K | 311.8 | 188.2 | 123.5 | [−45.5, +65.5] | [0.994, 1.008] |
| Run 26 p50, 336K | 489.4 | 235.4 | 253.9 | [+84.9, +195.9] | [1.011, 1.025] |

Merge cost per layer is [7, 20] µs, eight times, plus [2, 9] for layer 20's block merge. The low end:

- custom one-shot all-gather ≈ 4.5 µs (8-rank alpha, run 8, MEASURED);
- stable merge of 2048 candidates 3–5 µs (MODEL, from the 9.4 µs top-k floor at 8K keys, run 29a);
- rank skew ≈ 2.6 µs (run 26 boundary poll wait 207.8 µs/step MEASURED, spread over ~80 syncs MODEL).

The high end is an NCCL-class collective. The coordinator's 5–8 µs is below the measured alpha plus skew.

The coordinator's −165 to −230 before the merge matches the logits-line + top-k-line arithmetic at the run 26 p50 (≈ 222). The chained measured curve gives 254. On the real trace, gross is only 69–93: at L/4 the layers sit near the ~15 µs latency floor of logits + top-k.

**Memory (MODEL).** Index K is 2.5 entries a token (3 × ½ + 1) × 132 B = 330 B a token per rank. Run 29 had 36.99 GiB for 19.28M tokens (MEASURED, serve log), about 2060 B a token, so the index caches are about 16% of KV bytes. Sharding saves 247.5 B a token: +13.7% KV capacity, or 248 MB per rank per 1M-token request. At b1 this buys no speed.

**Nsight Compute metrics that decide it:**

- On the logits kernel at L and L/4: `gpu__time_duration.sum`, `dram__bytes_read.sum` (should fall ~4×), `launch__waves_per_multiprocessor` and `sm__cycles_active.avg`. These show whether an L/4 grid underfills 132 SMs; at 82K keys today it moves 10.8 MB in ~17 µs, about 0.6 TB/s, so it is latency-bound, not bandwidth-bound.
- The merge and skew are not NCU questions: use per-rank CUPTI timestamps with the max-rank reduction.
- NCU fails on Vast containers (ERR_NVGPUCTRPERM, run 25), so counter work needs a privileged host.

**Cheapest tests.**

1. **1×H200, about 10 min** (DeepGEMM is SM90 only): P1 bitwise on shard page subsets against the full pass at 76K / 336K, plus local top-k + merge against the full top-512. Also count threshold ties in real-trace logits, which sizes the P2 risk.
2. **Smallest 4-GPU test: one 4×H200 NVLink node, standalone torch.distributed harness, about 10–15 min, no model load.** One CUDA graph per rank: device barrier → pack → one-shot symmetric-memory all-gather (and NCCL as a control) → stable merge, at 6 × 512 and 6 × 2560 candidates. Time per-rank max, with 2000 replays. It can ride the next 4×H200 rental as a sub-pack.
   - **Decision:** the real-trace net turns positive only if merge + skew ≤ (78 − 2) / 8 ≈ 9.5 µs a layer. No merge cost lets it reach 158 µs/step on the real trace.

## (b) Fuse scoring and top-k into one streaming pass

**Design.** Keep DeepGEMM's scoring arithmetic and change only its epilogue, which is a fork of the vendored `.cuh`. Each CTA keeps the 512th-best (≻) value it has seen so far and stores only the (score, position) pairs at or above it. A last-CTA (or one small) kernel picks the top-512 of the survivors. No 6 × L logits round trip, and no full radix passes.

**Exactness.**

- **Filter:** x ∈ T has fewer than 512 elements ≻ it globally, so also within any CTA's subset. Every CTA's running threshold is therefore ≼ x, and x survives.
- **Logits:** unchanged bitwise, because only the epilogue changes.
- **Ties:** the final pick must use ≻, with the same P2 caveat as (a).

**MODEL.** It saves the top-k time minus a final survivor select [3, 9] and an epilogue cost [0, 3] per layer. Today's top-k is 138 µs/step at the real p50.

- Alone: **[42, 114] µs/step** at the real p50; [99, 171] at the run 26 p50.
- On top of (a): [−2, 70], because the local top-k is near its floor at L/4.

**Against the prior work:**

- **#478** (in-launch indexer, e2e flat, loses below 262K) replaced DeepGEMM scoring with our dense kernel: one warp per row, serial key loads, 257 µs at 188K (job 21). It also put the index chain on the compressed-MLA critical path. (b) keeps DeepGEMM's MMA and adds no kernel to the layer launch.
- **#499** swapped the layer-20 block top-2048 (torch.topk 113.9 → `top_k_per_row_decode` 20.5 µs). The token top-512 already uses `cooperative_topk`, which is what (b) replaces.

**NCU:**

- Top-k `gpu__time_duration` against `dram__bytes_read` (passes over the logits).
- `lts__t_sectors_srcunit_tex_op_read_lookup_hit_rate` for the top-k's logits reads: if they are L2 hits, the round trip already costs little, and (b) saves only pass latency.
- Logits `smsp__issue_active.avg.pct_of_peak_sustained_active` and `smsp__average_warp_latency_issue_stalled_long_scoreboard`: an epilogue filter is "free" only if issue slots are idle.

**Cheapest test:** 1×H200 standalone. Fork the epilogue, run 6 rows at 76K / 336K, check bitwise survivors ⊇ T, and time against logits + `cooperative_topk`, about 20 min.

## (c) Run the indexer beside the projections on separate SMs, on top of (a)

**MEASURED history.** Job 22 (run 15) split the C1i one launch: best 149.4 µs against 121–126 for one launch, and the overlap hid only 7–9 µs. INDEXER_LAYERS §4 gives the fork→join window: W ≈ 10 µs from q_lora (t ≈ 10) to the compressed tasks (t ≈ 20), and ≈ 20–27 µs only if wq_a is recomputed on the side.

**After (a).** The indexer per layer is f(L/4) + merge ≈ 24–41 µs on the real trace (MODEL), still above W, so at most W hides. A real benefit: the all-gather wait and skew can sit on the side stream. The cost P is the slowdown of the main kernels sharing SMs. That is unmeasured, and the shared-W13 family just showed co-running kernels mostly cancel the gain (`moe_gemm/CLAIMS.md` §5).

**MODEL [−40, +72] µs/step:** U is 8 × 9 µs hidden (job 22's best), L is 8 × 5 µs of P (the INDEXER_LAYERS guess). **STOP** unless (a) is built and measured positive.

**NCU:** per-kernel `sm__cycles_active.avg` and achieved occupancy co-run against alone; `launch__occupancy_limit_registers` / `_shared_mem` for co-residency of the logits kernel beside wq_b / inserts.

**Cheapest test:** only after (a)'s 4-GPU test. Fork/join variant of the same harness, with the main-side kernels as stand-ins.

## Frozen bounds (gate workload: real trace, run 29; µs/step saved)

| Part | L | U | Bar 158 (2%) | Verdict |
| --- | --- | --- | --- | --- |
| (a) split keys + merge | −95 | +16 | not reachable (gross ≤ 93 at p90) | PARK for the gate; reopen for ≥ 300K loads ([+85, +196] at the run 26 p50) or for KV capacity (+13.7%) |
| (b) fused select, alone | +42 | +114 | below | PARK |
| (b) on top of (a) | −2 | +70 | below | PARK |
| (c) side SMs on top of (a) | −40 | +72 | below | STOP |

None is additive with another without re-sizing. Accuracy: (a) and (b) are bitwise under premises P1 and P2. (c) is pure scheduling. gsm8k would only be a plumbing check here: at ~1K context every finite position is selected, so it is blind to ranking. The long-context gate (300K) is the one that matters.

## 2026-11-02 run 36 result — (a) STOP

Run 36 (Texas 4×H200, all-pairs NV18; pull manifest verified, 9 files) ran the sealed merge sub-pack `run36/pack-v1` (SUMS `b575b04d…`) as the diag1 release3 `imerge` phase. The bench took about 18 s on the node (05:48:55 → 05:49:13, `run36/out/batch-steps.log`). Correctness passed for every variant: every rank's output matched the CPU total-order top-k, on random and tie-heavy rows, and all ranks agreed.

**MEASURED, max-rank p50 µs, 2000 replays each, minus the empty-graph floor of 7.7–7.8:**

| Case / exchange | full | exchange only (pack + exchange) | merge only |
| --- | --- | --- | --- |
| tokens 6×512, NCCL all-gather | 29.09 | 19.04 | 6.46 |
| tokens 6×512, symm one-shot | **21.79** | **12.51** | **6.40** |
| layer 20 6×2560, NCCL | 56.29 | 21.15 | 28.16 |
| layer 20 6×2560, symm one-shot | 55.46 | 20.26 | 28.00 |

- **Grade:** merge 21.79 µs/layer + 2.6 skew (run 26) = **24.39, above the frozen [7, 20]**. Layer 20 adds 33.73.
- **(a) net (MODEL on these numbers):** real-trace p50 **−154.5 µs/step**; run 26 p50 336K **+25.0**.
- **Verdict:** **STOP**. It loses on the gate workload and is far below the 158 µs/step bar at 336K.

**Idealized exchange does not rescue it (MODEL):**

- Assume the pack fused into the top-k store, a direct peer push with one flag barrier instead of a padded one-shot, and an exchange of about 5 µs.
- Then a layer costs about 5 + 6.40 + 2.6 = 14.0 µs, against the 9.5 break-even.
- Net: real p50 74.4 − 8 × 14.0 − 33.7 ≈ −71; at 336K ≈ +108 µs/step (1.4%), still below 158.
- The layer-20 block merge alone (8192 → 2048 candidates, +21.6 µs over the token merge) is larger than its share of the gain.

**What stays true:**

- The exact merge works on H200 with vLLM's kernels.
- Sharding the index cache would still give +13.7% KV capacity (MODEL). That is a capacity question, not a speed lever at b1.
- (b) stays PARK, and (c) is STOP, because both were sized on top of (a).

AI assistance was used; no human review is implied.
