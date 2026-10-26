# DSpark on MPK: the speculative-decoding plan for DeepSeek-V4.1

Owner: LEAD3. Requested by kailun. This is a design only: no code, no rental. Its requirements:
- V4.1 runs on MPK.
- A speculative mode runs too.
- That mode drafts a variable number of tokens and schedules verification by confidence (DSpark).

Line numbers are at lead3 `8ece217`. Paths are repo-relative unless they
start with `~/projects/mirage-mpk`, the pinned Mirage clone at `63af900`.

**Verdict, up front.**
- **Batch-1 verification is not free.** For an MoE, every verified row pulls in about 6 more routed experts.
  Verifying 5 drafts reads 2.65× the bytes of one token on one card, and 2.08× per card at (8,8,8) (§3.3).
- **Confidence scheduling is worth more at batch 1 than in the vendor's batched numbers.** The vendor measured
  −1.5% to +11% at 16 to 96 sequences per rank. At batch 1, the length choice is the difference between break-even
  and a gain.
- **Break-even per-draft acceptance p** (§6.3):

  | | fixed-5 | confidence-scheduled |
  |---|---|---|
  | (8,8,8) | 0.581 | 0.470 |
  | one card | 0.692 | 0.574 |

- **The vendor's reported accepted length** (3.2–3.3 tokens at fixed-5) corresponds to p ≈ 0.75 if it counts the
  bonus token, or 0.86 if not. Either clears (8,8,8) break-even.
- **What decides it** is one 8×H200 DeepInfer session of about 20 minutes. It measures this model's batch-1
  acceptance and its decode curve T(q) (§6.4).
- **Nothing in MPK can decide it yet.** The MPK plan omits hyper-connections and Engram
  (`superinfer/mpk/builders/deepseek_v4_1.py:317-337`). The drafter reads hidden states from layers 37–39, so
  acceptance measured on MPK means nothing until the base mode matches the reference.

## 1. Two modes, one server

Base mode stays first-class and unchanged. Spec mode is a second compiled kernel behind the same engine seam. The
server layer already has every field spec mode needs:
- `EngineRequest.speculation: SpeculationSpec(draft_tokens)` (`superinfer/engine/types.py:82-85`, `:96`);
- `TokenDelta.drafted_tokens` and `accepted_tokens` (`types.py:116-117`);
- multi-token `TokenDelta.token_ids`;
- the tokenizer manager already sums the counts.

What changes, by layer:

| layer | base mode (today) | spec mode (proposed) |
|---|---|---|
| server args | `--mpk-ranks`, `--mpk-max-batch-size` | add `--mpk-spec {none,dspark}` (default `none`). Depth comes from the existing `--draft-tokens` (`superinfer/server/args.py:37`, `:95`, default 5), read only when `--mpk-spec dspark`; today only DeepInfer reads it (`superinfer/server/launch.py:132`) |
| `_build_mpk` | `MPKEngineConfig(..., ranks, pipeline_ranks)` (`launch.py:182-191`) | also `spec=args.mpk_spec, draft_tokens=args.draft_tokens` |
| `MPKEngineConfig` | no speculation field (`superinfer/engine/mpk.py:31-43`) | `spec: str = "none"`, `draft_tokens: int = 0` |
| request policy | any `speculation.draft_tokens != 0` is refused (`mpk.py:428-429`) | refuse a value other than `config.draft_tokens`, as DeepInfer does (`superinfer/engine/deepinfer_adapter.py:258-263`). One compiled kernel has one depth |
| per-step result | `_Step(token_id, eos, logprob, top_logprobs)` (`mpk.py:54-59`) | add `drafted: int`, `accepted: int`, copied into the `TokenDelta` built at `mpk.py:316` |
| backend | `V41Backend` builds `build_v41_graph(..., max_new=1)` (`superinfer/engine/_mpk_v41.py:82-85`) | the same class, with `spec=`/`draft_tokens=` passed to the builder and the binder |
| runtime | `WiredKernel`: one launch prefills and decodes greedily (`superinfer/mpk/adapters/mirage/wire.py:838-897`) | the same launch, built with the DSpark tasks (§3); `next_token` is unchanged |

**Why the engine can keep stepping one token at a time.**
- The Mirage runtime already runs a whole request inside one persistent-kernel launch. `MirageRuntime._logits`
  serves each engine step from the tokens that launch wrote (`superinfer/mpk/adapters/mirage/bind.py:124-130`,
  `wire.py:890-897`).
- So the speculative loop lives on the device, between the kernel's own iterations. The engine's `decode` cadence
  does not change.
- Under greedy sampling, spec mode emits exactly base mode's ids. That identity is spec mode's correctness test
  (§6).
- A second stage can batch the deltas: one `TokenDelta` per kernel iteration with `1 + accepted` tokens. That
  changes only `MPKEngine.execute_step` (`mpk.py:288-330`) and the `mpk_step` event.

## 2. What exists: the draft source and the Mirage speculative path

### 2.1 The V4.1 checkpoint's drafter: three DFlash layers, not a V3 MTP block

**Config** (`tests/server/models/checkpoints/deepseek_v4_1/config.json:145-155`):

| field | value |
|---|---|
| `num_nextn_predict_layers` | 3 |
| `dspark_block_size` | 5 |
| `dspark_noise_token_id` | 128799 |
| `dspark_target_layer_ids` | [37, 38, 39] |
| `dspark_markov_rank` | 256 |
| `dspark_n_routed_experts` | 128 |
| `dspark_num_experts_per_tok` | 3 |

**Tensors** (`tests/server/models/checkpoints/deepseek_v4_1/tensors.tsv:1498-1612`): 2,401 tensors, 7.93 GB stored.

| tensors | where |
|---|---|
| each `mtp.k`: attention (FP8, scales), 128 routed experts (FP4 I8), a shared expert (FP8), router, hyper-connection mixers | all three layers |
| `main_norm.weight` BF16 [5120], `main_proj` F8_E4M3 [5120, 15360] + scale | `mtp.0` only: `:1534-1536` |
| `confidence_head.proj.weight` BF16 [1, 5376] | `mtp.2` only: `:1587` |
| `markov_head.embed` / `.head` BF16 [129280, 256], `norm.weight` | `mtp.2` only: `:1610-1612` |

**How DeepInfer runs it** (the reference implementation in this repo):
- **Context from the target.** Layers 37–39 store their attention-input hidden states into `dflash_input`
  (`deepinfer/model_executor/models/deepseek.py:72-74`, `decoder_layer.py:64-67`, `:92-95`). Within the main
  forward, `main_proj` (15360 → 5120), `main_norm` and a fused `main_kv_proj` write those features as keys into the
  three draft layers' KV caches (`deepinfer/model_executor/models/mtp/dflash.py:198-228`).
- **One parallel draft pass.** The block is `[golden token, noise × (B − 1)]` with noise id 128799
  (`dflash.py:230-239`). All B positions run through the three DFlash layers in one pass (`dflash.py:241-269`).
- **Sequential sampling** (`dflash.py:286-345`). For each of the B positions:
  - the logits are the shared lm_head plus a rank-256 Markov correction from the previous draft token:
    `markov_w2(markov_w1(prev))`;
  - the confidence is `sigmoid([hidden ‖ markov_emb] · w / T)`, with T defaulting to 1.0
    (`deepinfer/model_executor/layers/tilelang_ops/dflash.py:10-71`, `deepinfer/environ.py:135-143`);
  - then the draft token is sampled.
- **B is `DEEPINFER_USE_NEXTN_DECODE`**, default 5 (`deepinfer/environ.py:129`, `dflash.py:103`, `:141`). It equals
  `dspark_block_size` here.

**What the MPK builder has.**
- `include_mtp` emits a DeepSeek-V3 MTP: `mtp_enorm`, `mtp_hnorm`, `mtp_eh_proj`, a decoder layer, `mtp_norm` and a
  shared head (`superinfer/mpk/builders/deepseek_v4_1.py:696-717`). Its own note at `:707` says DSpark is not
  modelled.
- V4.1 has no `enorm`, `hnorm` or `eh_proj` tensors (`superinfer/mpk/builders/weights.py:268-270`).
- So `include_mtp` is the wrong graph for this checkpoint and is replaced, not extended (task S2).

### 2.2 The pinned Mirage tree's speculative path

**Config classes** (`superinfer/mpk/adapters/mirage/runtime/speculative.py`):
- `LookaheadConfig`: `spec_length` 7 (`:14-16`). The factory sets 5 (`:43`).
- `PromptLookupConfig`: `ngram_size` 3, `spec_length` 5 (`:19-22`).
- `Eagle3Config`: `spec_length` 5, a Qwen3 draft model path, rejection `strict` or `probabilistic` (`:25-33`).

**What is actually wired** (`superinfer/mpk/adapters/mirage/runtime/persistent_kernel.py`):

| piece | where | state |
|---|---|---|
| handlers | `:528-533` | only `promptlookup` has a draft and a verify handler. Lookahead and eagle3 raise `KeyError` at dispatch (`:3075`, `:3125`) |
| `-DMPK_SPEC_DECODE` | `:244-246`, `:349-350` | set only for `eagle3` |
| multi-token decode, scheduler side | `include/mirage/persistent_kernel/persistent_kernel.cuh:300-321` | a decode request's `step` advances by `new_token_nums[request]`, which the commit task wrote |
| multi-token decode, scheduler side | `persistent_kernel.cuh:396-404` | the next iteration feeds `MPK_TOKEN_ROOM` rows, "K+1 … mbt is compile-time set to K+1" |
| pages, scheduler side | `persistent_kernel.cuh:418-437` | pages are allocated up to `step + num_new_tokens`; none are released |
| task types | `include/mirage/persistent_kernel/runtime_header.h:103-105`, `:150-151`, `:172-177`, `:188`, `:190`, `:203` | `find_ngram_*` (112, 113), `target_verify_greedy` (114), `eagle3_commit` (236), `mtp_verify_strict` (271), `mtp_accept_commit` (272), `mtp_prepare_verify` (274), `mtp_verify_probabilistic` (283), and others |
| task headers | `tasks/speculative_decoding/{eagle3_ops,mtp_token_ops,target_verify_mtp}.cuh` | included only by `tasks/blackwell/task_header.cuh:63-65`, not by Hopper's. `prompt_lookup.cuh` and `target_verify.cuh` exist only upstream (`~/projects/mirage-mpk/.../tasks/speculative_decoding/`) |
| accept rules | `target_verify_mtp.cuh:64-91` (strict); `:95-173` (probabilistic) | strict: the longest prefix where draft equals target argmax, plus one bonus token. Probabilistic: accept if `P_target > u · P_draft` |
| callers | — | none. No model builder calls a speculative layer. The only callers are commented out in `runtime/models/qwen3/builder.py:385-386`, `:577-601` |
| known defect | `eagle3_ops.cuh:205-222`, `:260-274` | its K > 1 commit forces `src_slot = 0`, "misaligned by (ac − 1)". The comments record an acceptance collapse at K = 2: 18.6% against about 46% expected |

**What carries over to DSpark:** `MPK_SPEC_DECODE`'s scheduler path, the strict greedy verify task (271) and the
commit pattern (`mtp_accept_commit`).

**What does not:**
- prompt lookup and lookahead, which are model-free n-gram drafts;
- the eagle3 graph and its commit kernel, which is Qwen3-specific and defective at K > 1.

### 2.3 What V4.1 on MPK has today

The V4.1 tasks take one query row per request:
- sparse-MLA split and merge assert `q` is `(1, heads, head_dim)` (`persistent_kernel.py:2404-2422`);
- `v41_kv_gather` builds one row set relative to the final `kv_len` (`v41_kv_gather_hopper.cuh:54-67`);
- the index tasks and `v41_kv_compress` are `(1, …)` with `grid == (1, 1, 1)` (`persistent_kernel.py:2432-2511`);
- every V4.1 task reads request 0's `qo_indptr` / `kv_indptr` (`tasks/hopper/v41_kv_common_hopper.cuh:61-71`).

Two tasks already loop over `num_tokens` rows at `pos = kv_len − num_tokens + t`: `v41_swa_kv_store_hopper.cuh:56-68`
and `v41_index_q_prep_hopper.cuh:54-55`. The generic `paged_attention_hopper` takes up to `MAX_TOKENS` rows per
request with a causal mask inside them (`multitoken_paged_attention_hopper.cuh:46`, `:632-634`).

**The wiring:**
- One request, one token: `PersistentKernel(mode="offline", max_num_batched_requests=1,
  max_num_batched_tokens=1, …, spec_decode_config=None)` (`wire.py:955-960`).
- `wire_plan` refuses `plan.batch != 1` with the reason "rmsnorm_hopper asserts batch 1 (task_register.cc)"
  (`wire.py:924-925`). That reason is stale: the Hopper registration's assert is commented out
  (`~/projects/mirage-mpk/src/kernel/task_register.cc:1572-1573`). The live assert is only in the pre-SM90
  `register_rmsnorm_task`.

## 3. Variable-length drafts, and verifying them in one kernel

### 3.1 How many tokens per step, and why it varies

Each kernel iteration of one request does four things:
1. **Verify.** Run the target on `1 + L` rows: the token committed last iteration (the "golden" token) plus the
   first L of the previous iteration's K drafts.
2. **Accept.** Accept a prefix of a ≤ L drafts.
3. **Commit** `1 + a` tokens: the accepted drafts plus the target's token at the first mismatch, or its bonus token
   when all are accepted.
4. **Draft** K new tokens from the newest committed token, with their confidences.

K is fixed at compile time: `--draft-tokens`, 5 = `dspark_block_size`. L ∈ [0, K] varies per iteration, and so does
a ∈ [0, L]. A step therefore emits between 1 and K + 1 = 6 tokens.

L varies because a draft's chance of acceptance varies with position and content. Verifying a low-confidence draft
spends a row's bytes for little expected return (§3.3). a varies because acceptance is a property of the text.

### 3.2 The constraint is tokens per request, not `max_batch_size`

- `MPKEngineConfig.max_batch_size = 1` (`superinfer/engine/mpk.py:37`) counts requests, and `MirageRuntime`
  refuses any other value (`superinfer/mpk/adapters/mirage/bind.py:54`). Spec mode keeps one request.
- What has to grow is the rows per request per iteration: `max_num_batched_tokens` and `MPK_MAX_TOKENS_PER_REQUEST`
  rise from 1 to `1 + K` = 6 (`persistent_kernel.py:340-341`, `:493-498`). `max_num_batched_requests` stays 1.
- The plan builder conflates the two today: its `batch` is the row count of every op (`_mpk_v41.py:82-85` passes
  `batch=max_batch_size`). Spec mode adds a separate `rows_per_step = 1 + K` for one request, with each row at its
  own position.

**What one iteration runs, on a task graph fixed at 1 + K rows.** L is a runtime value read from `qo_indptr`, which
every V4.1 task already does (`v41_kv_common_hopper.cuh:61-71`).

| stage | tasks | rows |
|---|---|---|
| embed, norms, every dense projection | existing tasks (`linear_swapAB_hopper`, packed linear 176) | 1 + L. The weights are read once per iteration, whatever L is |
| SWA store, index Q prep | existing per-row loops (`v41_swa_kv_store_hopper.cuh:56-68`) | 1 + L |
| sparse MLA split / merge, KV gather, index logits / top-k | **must become multi-query**: each row is its own causal query (its own window end and its own top-k) | 1 + L |
| router, MoE (packed MoE 177) | existing. Patch 0005's range masking already skips experts no row selected | 1 + L |
| draft context | new: store layer 37–39 attention inputs for the committed rows; `main_proj` + `main_norm` + `main_kv_proj` into the three draft KV caches | 1 + a |
| draft pass | three DFlash layers over B = K positions, reusing the multi-query attention and MoE tasks with 128 experts and top-3 | K |
| draft sampling | K sequential steps of lm_head GEMV + Markov GEMV + confidence GEMV + argmax. Sequential because each Markov term depends on the previous draft (`dflash.py:302-312`) | 1 each |
| verify + commit | strict greedy verify (TaskType 271, made Hopper-includable) and a DSpark commit. The commit writes `1 + a` tokens and `new_token_nums`, and chooses the next L from the confidences (§4) | — |

### 3.3 What a verified row costs at batch 1

Bytes per iteration for q = 1 + L target rows, using the 8-card design's per-layer terms
(`docs/reports/8card-design.md:41-56`) and uniform independent routing. The only q-dependent terms are KV rows
(0.34 MB per row) and distinct routed experts (18.80 MB each). Script: `lab/runs/dspark/model.py`, not committed.
At q = 1 it reproduces the design's 3.66 GB per token at (8,8,8).

| q | 1 card (GB) | × | (8,8,8) per card (GB) | × |
|---:|---:|---:|---:|---:|
| 1 | 13.05 | 1.00 | 3.66 | 1.00 |
| 2 | 17.50 | 1.34 | 4.58 | 1.25 |
| 3 | 21.89 | 1.68 | 5.41 | 1.48 |
| 4 | 26.21 | 2.01 | 6.18 | 1.69 |
| 5 | 30.46 | 2.33 | 6.91 | 1.89 |
| 6 | 34.63 | 2.65 | 7.59 | 2.08 |

The drafter adds 3.04 GB per iteration on one card, or 0.79 GB per card at (8,8,8) with the same cut:
- three DFlash layers over 5 positions (14.1 distinct experts of 128 per layer);
- the lm_head once for the 5 positions;
- 5 reads of `markov_head.head`;
- `main_proj`.

Uniform routing is the pessimistic case: consecutive tokens that share experts make extra rows cheaper. That term
is one of the two things §6.4 measures.

### 3.4 KV of rejected rows

**Paged KV is safe.** `step` advances only by `new_token_nums` (`persistent_kernel.cuh:300-321`), so the next
iteration recomputes a rejected row's position and overwrites it. Pages are never released (`:418-437`), and none
need to be.

**Two V4.1 buffers are not safe, and need changes (task S5):**
- **The SWA ring.** Row p is stored at slot `p % WINDOW` (`v41_swa_kv_store_hopper.cuh:68`), and that slot still
  holds position p − 128. Suppose a draft at p + j is rejected after verification; its write has destroyed position
  p + j − 128. The re-verified query at p still needs that row whenever j ≥ 1, because it lies inside the query's
  window [p − 127, p].
  - Fix: size the ring to `WINDOW + K` slots.
  - A rejected write at p + j then lands on p + j − 128 − K, which is below every live window.
  - Cost: K × 528 B per layer.
- **Compressor and index-K state.** On compressed layers the compressor carries fp32 state across tokens
  (`persistent_kernel.py:2507-2511`), and a rejected row would leave that state advanced.
  - Fix: advance the compressor and the index-K store only over committed rows. That means running them on the
    `1 + a` rows after commit, not on the `1 + L` verified rows.
  - The alternative is double-buffering the state and swapping on commit.
- **The draft layers' KV.** It is written for committed positions only (the `main_kv_proj` path) plus the K block
  positions, which every iteration overwrites. Nothing to roll back.

## 4. Confidence-scheduled verification

**Where the confidence comes from.**
- Per draft position i, the confidence is `c_i = sigmoid([h_i ‖ markov_w1(d_{i−1})] · w_conf / T)`. It uses
  `mtp.2.confidence_head.proj` [1, 5376] = 5120 hidden + 256 Markov, with T = 1.0 by default.
  - Sources: `deepinfer/model_executor/models/mtp/dflash.py:315-320`,
    `deepinfer/model_executor/layers/tilelang_ops/dflash.py:10-71`, `deepinfer/environ.py:135-143`.
- The scheduler uses the running product `a_j = c_1 · … · c_j`, the predicted probability that drafts 1..j are all
  accepted (`csrc/engine/scheduler.hpp:1243-1249`: "每个token独立的，使用前要做一个累乘", i.e. each token's rate is
  independent, so multiply before use).

**The accept rule.**
- Strict greedy, the G6 protocol's sampling: accept the longest prefix where draft equals the target's argmax at
  that row, then commit the target's token at the first mismatch, or the bonus. That is TaskType 271's rule
  (`target_verify_mtp.cuh:64-91`).
- DeepInfer's sampled rule: accept when `exp(min(0, lp_target − lp_draft)) > U`, otherwise resample from the
  residual `relu(p − q)`, with `DRAFT_PROB_PENALTY = 5e-5`
  (`deepinfer/model_executor/layers/tilelang_ops/fused_sample.py:228-246`, `tilelang_ops/common.py:53`). It reduces
  to the greedy rule at temperature 0. Spec mode starts greedy; the sampled rule waits until MPK samples at all.

**The threshold is a marginal-throughput rule, not a fixed number.**
- DeepInfer's `MTPVarlen::schedule` (`csrc/engine/mtp_varlen.hpp:150-262`):
  - sorts all draft tokens by `a_j`;
  - walks the total verify size upward;
  - keeps the size that maximises `expected tokens / predicted step time`.
- Predicted step time is a profiled `(graph_size, forward_ms)` curve plus a fitted slope and a sampler term
  (`:139-148`, `:225-254`).
- At batch 1 that reduces to choosing L: `L* = argmax_L (1 + a_1 + … + a_L) / (T(1 + L) + T_draft)`.
- Equivalently, verify draft L + 1 iff `a_{L+1} ≥ E_L · (T(L+2) − T(L+1)) / (T(L+1) + T_draft)`, with
  `E_L = 1 + a_1 + … + a_L`.
- The threshold therefore rises with what is already expected and with the marginal row cost. Using §3.3's bytes,
  the marginal row costs about 0.33 of a base step on one card and 0.17–0.25 at (8,8,8).
- `a_j` is non-increasing, so the sort keeps each request's drafts in prefix order. At batch 1 it is just a prefix.

**On the device.**
- The commit task computes L for the next iteration from the K confidences and a T(q) table: 6 floats, a kernel
  constant compiled from the measured curve (§6.4).
- It writes `num_new_tokens = 1 + L`, which `prepare_next_batch` must then read instead of `MPK_TOKEN_ROOM` (a
  native patch to `persistent_kernel.cuh:396-404`).
- DeepInfer is more careful about which round's rates it uses: it uses the rates from two rounds back to size the
  batch (`mtp_varlen.hpp:158-166`). In the persistent kernel the rates come from the same iteration's draft pass,
  so no lag is needed.

**What happens to the KV of unverified drafts:** they were never written. Only the `1 + L` verified rows touch the
target's KV (§3.4).

## 5. Measurement protocol additions

Spec mode adds a second smoke, run after G7's base smoke and on the same card. It uses G6's protocol
(`docs/reports/g6-single-card-protocol.md`, `superinfer/mpk/adapters/mirage/single_card.py:54-66`) with three
changes:

| | base smoke (G6) | spec smoke (new) |
|---|---|---|
| model | the G3 fixture, release layers 0, 1, 2, 3, 20, 21, 24, 25 | the DSpark fixture: release layers 20, 36, 37, 38, 39 + `mtp.0`–`mtp.2`. 39.59 GB main + 7.93 GB draft. The smallest subset holding the target layers and their KV and index sources; `fixture_config` maps the target ids to [2, 3, 4] (`lab/runs/dspark/subset.py`) |
| request | 2048 seeded random ids (`prompt_ids`) | the same seeded prompt for correctness. Acceptance is reported but not judged: on random ids and a non-faithful plan it is not this model's acceptance |
| runs | one mode | both modes in one process: base kernel, then spec kernel, 100 warmup + 3 measured each |
| verdict | ids deterministic, numbers present | additionally, spec ids equal base ids for all 256 tokens of every rep |

New `REPORT` fields. Each mode's existing fields (`ttft_ms`, `itl_p50_ms`, `itl_p95_ms`, `decode_tok_s`,
`e2e_tok_s`, `peak_hbm_bytes`) are kept under `base` and `spec` keys.

| field | meaning |
|---|---|
| `spec_method`, `draft_tokens` | `dspark`, K (5) |
| `verify_len_mean`, `verify_len_hist` | mean L over all decode iterations of the 3 reps, and its histogram over 0..K |
| `accepted_mean`, `accepted_hist` | mean a, and its histogram over 0..L |
| `tokens_per_step` | mean `1 + a`: committed tokens per kernel iteration |
| `acceptance_rate` | Σ a / Σ L: accepted over verified drafts |
| `acceptance_by_position` | for each j = 1..K, P(draft j accepted given it was verified), i.e. the measured a_j |
| `confidence_calibration` | for each j, mean predicted `a_j` beside the measured rate: is the head calibrated on this plan |
| `iteration_ms_by_rows` | median kernel-iteration time for each verify size 1 + L that occurred: the measured T(q) |
| `itl_p50_ms`, `itl_p95_ms` (spec) | per committed token. An iteration that commits n tokens contributes n gaps of (iteration time / n), so ITL stays comparable with base |
| `speedup_decode` | `spec.decode_tok_s / base.decode_tok_s` |
| `ids_equal_base` | spec mode's correctness verdict |

How they are observed. The step poller already timestamps changes of `step[0]` (`wire.py:799-835`). In spec mode
`step` jumps by `1 + a` per iteration, so the jump size gives `a`. The commit task also appends `(L, a)` to a
device log of `max_new` int32 pairs, read once after the launch, so the histograms do not depend on the poller's
resolution. The bench (`scripts/bench-w4a8.sh`) gains `--mpk-spec`, and the same fields come from the engine path
via `TokenDelta.drafted_tokens` / `accepted_tokens`.

## 6. Ordered tasks

"CPU" means it can be checked without a card; "1×H200" means one card verifies it; "8×H200" means it needs the full
model or the collective.

### 6.1 Prerequisite: base mode runs and is faithful

DSpark's acceptance depends on the target's hidden states at layers 37–39. Until the MPK plan matches the reference,
acceptance on MPK is not this model's.

| # | task | acceptance test | verifies on |
|---|---|---|---|
| B1 | G7: the base single-card smoke at flat memory (weights once, `FusedLoader` `3f3fe97`; relaunch without `init_func`, `80f89b3`) | `scripts/smoke-w4a8.sh` verdict PASS; warmup device bytes flat across 100 launches; peak ≤ 66 GB | 1×H200 |
| B2 | hyper-connections and Engram in the plan (`deepseek_v4_1.py:317-337`) | the CPU runtime's logits on the tiny synthetic equal DeepInfer's reference forward for that config, step for step | CPU |
| B3 | 8-card base decode (8card-design tasks 5–9) | rank 0's first 32 ids equal the CPU group's ids on the same synthetic; then per-token ms recorded | 8×H200 |

### 6.2 Spec mode

| # | task | acceptance test | verifies on |
|---|---|---|---|
| S0 | the decision experiment (§6.4) | the two numbers it produces, written into this file | 8×H200, about 20 min, DeepInfer |
| S1 | engine seam (§1): `--mpk-spec`, `MPKEngineConfig.spec` / `draft_tokens`, `_Step.drafted` / `accepted`, request policy | base mode unchanged (full suite); `--mpk-spec dspark` with the CPU runtime emits `TokenDelta`s whose counts sum to the runtime's log; a mismatched `speculation.draft_tokens` is refused naming both values | CPU |
| S2 | builder: replace `include_mtp`'s V3 graph with DSpark ops (target-layer stores, `main_proj` / `main_norm` / `main_kv_proj`, three DFlash layers over K, Markov and confidence heads, verify, commit) mapped to the `mtp.*` tensors; `rows_per_step = 1 + K` | `map_parameters` maps every `mtp.*` tensor (0 unmapped); plan bytes with DSpark equal the base plan plus 7.93 GB stored | CPU |
| S3 | CPU reference of spec mode in `CPURuntime`: draft, greedy verify, commit, scheduled L | on the tiny synthetic with a DSpark block: spec ids equal base ids, 64 steps, 2 prompts; with confidences forced to 1 (L = K always) and to 0 (L = 0) the ids are unchanged and the logged L follows | CPU |
| S4 | multi-query V4.1 tasks: sparse MLA split / merge, KV gather and index logits / top-k take Q rows, each causal at its own position | per task, Q = 1..6 rows equal Q separate single-row calls bit for bit (the `_argmax_slots_harness.cu` pattern) | local SM89 card (SIMT tasks), then 1×H200 |
| S5 | SWA ring of `WINDOW + K` slots; compressor and index-K store over committed rows only | CPU: a run with every draft rejected gives base ids; a ring-overwrite test (draft at p + j rejected, query at p) reads the right row | CPU, then 1×H200 |
| S6 | Mirage spec path for DSpark: `SpecDecodeConfig(method="dspark")` sets `MPK_SPEC_DECODE`; Hopper includes the speculative task headers; DSpark commit task; `prepare_next_batch` reads the commit's `num_new_tokens` (native patch 0007) | `wire --register-only` on the DSpark fixture registers every op; `--compile-to` builds for sm_90a | CPU (register, compile) |
| S7 | `--draft-tokens` and the REPORT fields of §5 in `single_card.py` and the smoke script | `--dry-run` on the CPU runtime prints every new field and `ids_equal_base: true` | CPU |
| S8 | the spec smoke on the DSpark fixture | verdict PASS: `ids_equal_base` for every rep; `iteration_ms_by_rows` recorded for each L that occurred; memory flat | 1×H200, about 40 min |
| S9 | 8-card spec decode on the release | `ids_equal_base`; acceptance and ITL against S0's DeepInfer numbers; `speedup_decode` reported | 8×H200 |

**Order:**
- S0 first: it is the go/no-go for S2–S9.
- S1 and S3 can run any time, since both are CPU work.
- S2, S4, S5 and S6 come after B2, because they extend the plan B2 makes faithful.
- S8 needs B1 green.
- S9 needs B3.

### 6.3 Break-even, from §3.3's bytes

Geometric acceptance `a_j = p^j`. A spec iteration costs `T(1 + L) + T_draft`, and base mode is 1.00×.

| p | 1 card fixed-5 | 1 card best L | (8,8,8) fixed-5 | (8,8,8) best L |
|---:|---:|---:|---:|---:|
| 0.50 | 0.68× | 0.95× (L=1) | 0.86× | 1.03× (L=2) |
| 0.60 | 0.83× | 1.03× (L=2) | 1.04× | 1.15× (L=2) |
| 0.70 | 1.02× | 1.15× (L=2) | 1.28× | 1.32× (L=3) |
| 0.80 | 1.28× | 1.32× (L=3) | 1.61× | 1.61× (L=5) |
| 0.90 | 1.62× | 1.62× (L=5) | 2.04× | 2.04× (L=5) |

Break-even p:

| | fixed-5 | best L |
|---|---|---|
| one card | 0.692 | 0.574 |
| (8,8,8) | 0.581 | 0.470 |

The vendor's figures are an accepted length of 3.2–3.3 at fixed-5 and 3.12–3.26 dynamic, at 16–96 sequences per
rank (`doc/inference_deployment_qa.md:243-256`). They imply p ≈ 0.75, or 0.86 if the bonus token is not counted.

Bytes are not time: at (8,8,8) the 81 allreduces per iteration cost the same whatever L is (8card-design §1), which
favours spec mode. The model also ignores per-iteration fixed costs and the sequential sampling's latency. Those
are what S0 measures.

### 6.4 The smallest experiment that decides whether DSpark pays at batch 1

Acceptance needs the full model, because the drafter reads layer 37–39 hidden states of all 40 layers. No MPK plan
can produce them yet (B2, B3). DeepInfer can: it is this repo's reference engine, and it already runs DSpark
(§2.1).

**S0.** One 8×H200 session, the release checkpoint, DeepInfer, batch 1, greedy, a fixed natural-text prompt set
(not random ids), 256 tokens out. Run:
1. `--draft-tokens 0`: base ITL.
2. `--draft-tokens 5`, fixed length: per-step accepted counts from `TokenDelta.accepted_tokens`
   (`deepinfer_adapter.py:900-913`). The histogram of a gives `acceptance_by_position` directly. Also record ITL.
3. `--draft-tokens 5` with `DEEPINFER_ENABLE_MTP_VARLEN=1`: verified length, accepted length and ITL. The engine's
   profiled decode curve, `MTPVarlen::_decode_perf_curve` (`mtp_varlen.hpp:271`), is T(q) for q = 1..6 at
   batch 1.

**Decision.**
- **Pays on DeepInfer:** run 3's ITL is at least 15% below run 1's, with identical tokens. That is the M-SPEC rule
  (`docs/experiments.md:24`).
- **Pays on MPK:** the measured `acceptance_by_position` and the measured T(q) ratios, put into §4's rule, give
  more than 1.15× at (8,8,8).
- **No-go:** if the measured p is below 0.47, DSpark does not pay at batch 1 on any cut in §6.3. Spec mode then
  stays at S1 and S3, and S2–S9 are not started.
- **Cost:** 8 cards for about 20 minutes, plus the setup DeepInfer already has. It is the first rental that answers
  a question no CPU work can.

## Evidence index

| claim | evidence |
|---|---|
| bytes model reproduces 3.66 GB per token at (8,8,8) | `lab/runs/dspark/model.py` output: "N=8: base step 3.65 GB" (uncommitted scratch) |
| DSpark fixture subset | `lab/runs/dspark/subset.py`: `(20, 36, 37, 38, 39) target ids [2, 3, 4], main 39.59 GB + mtp.* 7.93 GB, unmapped 0`; smaller subsets refused, naming KV source 20 and index source 36 |
| no MPK speculative caller | `grep -rn "spec_decode_config" superinfer/mpk/adapters/mirage/{wire,qwen3}.py`: `None` at `wire.py:960`, `qwen3.py:302` |
| no measured DSpark acceptance in this repo | no `acceptance_rate` in `docs/reports`; the gate's speculation scenario is synthetic (`lab/backends.py:47`, `:231-256`) |
