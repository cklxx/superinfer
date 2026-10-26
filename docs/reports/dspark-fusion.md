# DSpark fusion into one V4.1 MPK engine

Design report, 2026-10-26; no engine implementation or device measurement in this round.
Start from `docs/reports/dspark-plan.md:32-62,161-201,250-294` at
`50665031e40706351ecc4a36e42a410b8a4436f1`. The design is one `MPKEngine` with base and
DSpark modes, with draft, confidence scheduling, target verification and commit inside the
same persistent task graph. Today MPK explicitly refuses speculation
(`superinfer/engine/mpk.py:428-429`) and registers `spec_decode_config=None`
(`superinfer/mpk/adapters/mirage/wire.py:970-975`); the proposed ops below are additions,
not claims of an executable speculative path.

## Source pins and notation

Executable-source citations refer to `cx-ranks` at
`fca6da6844ef96ba68f4ece442617312bc90225b`. The copied Mirage tree identifies its upstream
pin as `63af900` and says it is modified in place
(`superinfer/mpk/adapters/mirage/runtime/__init__.py:1`). All Mirage citations below use
that repo copy, not an external checkout. For readable citations, **`R/` expands exactly to
`superinfer/mpk/adapters/mirage/runtime/`**.

Two source reports exist in local Git history but are absent from this older branch's
working tree. **`P:line` means `docs/reports/dspark-plan.md:line` at `50665031e40706351ecc4a36e42a410b8a4436f1`;
`A:line` means `docs/reports/alpha-measured-8xh200.md:line` at
`7f83b599ab070acd4c944156884b94afc61597d9`.** Read those exact repo sources with:

```bash
export TMPDIR=/data/tmp
git show 50665031e40706351ecc4a36e42a410b8a4436f1:docs/reports/dspark-plan.md | nl -ba
git show 7f83b599ab070acd4c944156884b94afc61597d9:docs/reports/alpha-measured-8xh200.md | nl -ba
```

The numerical model uses **constant alpha = 34.68 us per collective** (`A:10-17`), including
gathers and argmax slots as an explicit modeling assumption. The measurement was NCCL,
500 back-to-back calls timed by CUDA events; Mirage's NVSHMEM path remains unmeasured
(`A:13-17,34-39`). Payloads above 40,960 B and gathers were not measured in that table
(`A:10-13`); this report does not extrapolate a measured latency for them.

## 1. One engine, variable draft prefixes, one verification loop

Keep `MPKEngine` and `V41Backend`; compile base or spec tasks at construction. The existing
seam already carries `SpeculationSpec.draft_tokens` and multi-token `TokenDelta.token_ids`,
plus verified/accepted counters (`superinfer/engine/types.py:81-96,105-117`). Add the mode
and depth cap to `MPKEngineConfig`, pass them through `map_checkpoint`, and replace the
current single-token `_Step`/delta path with a committed-token span and counters
(`superinfer/engine/mpk.py:31-43,54-59,302-321`;
`superinfer/engine/_mpk_v41.py:82-85`). This is one backend with two plans; the persistent
launch already generates a sequence and `next_token` serves its cached output
(`superinfer/mpk/adapters/mirage/wire.py:888-906`; `P:43-62`).

Let K be the compiled draft cap (release K=5), L the current selected prefix, a the accepted
prefix length, and q=1+L the target query rows. K=5, the three draft layers, target feature
layers 37-39, Markov rank 256, 128 draft experts and top-3 routing are checkpoint fields
(`tests/server/models/checkpoints/deepseek_v4_1/config.json:145-155`). Each iteration:

1. Run the target on `[golden, d1, ..., dL]`, with each row causal at its own position.
   Capture layers 37-39's attention-input features for the draft context path
   (`P:89-95,165-174`; `deepinfer/model_executor/models/mtp/dflash.py:198-228`).
2. Compute target argmaxes t0..tL. Accept the longest prefix with dj=t(j-1); commit
   t0..ta, including the mismatch correction or all-accepted bonus, so progress is 1+a.
   The strict verifier actually writes **a+1**, despite its `accepted_count` name
   (`R/tasks/speculative_decoding/target_verify_mtp.cuh:64-90`).
3. From the new golden token, run the three DFlash layers on `[golden, noise, ..., noise]`.
   Apply the shared head, then sequential Markov correction, confidence and greedy argmax
   for the capped draft block (`deepinfer/model_executor/models/mtp/dflash.py:230-269,288-334`).
4. Publish only the selected prefix L' for the next target pass and call the runtime's
   `prepare_next_batch` to advance the request. Patch its fixed `MPK_TOKEN_ROOM` decode
   length to read a **separate** `verify_len` value; committed progress remains
   `new_token_nums=1+a` (`R/include/mirage/persistent_kernel/persistent_kernel.cuh:286,300-321,391-409`).

Thus the **draft prefix sent for verification varies from 0 to K**, and committed output
varies from 1 to K+1. DFlash's parallel proposal computation still uses a capped block;
variable L does not imply that its three layers or K sequential sampling reductions become
free when proposals are discarded. Log generated, scheduled and discarded proposals
separately (`P:173-177,198-201`; `deepinfer/model_executor/models/mtp/dflash.py:230-239,308-338`).

The confidence is `c_j = sigmoid(cat(hidden_j, markov_embed_prev) @ weight / temperature)`
(`deepinfer/model_executor/layers/tilelang_ops/dflash.py:10-23,67-69`). Form prefix survival
probabilities `s_j = product(c_1..c_j)`, as the reference scheduler does
(`csrc/engine/scheduler.hpp:1243-1250`). At batch one choose
`L* = argmax_L (1 + sum(s_j, j=1..L)) / T_spec(L)`, where T_spec includes draft and
collective overhead. This is the single-request form of maximizing expected tokens divided
by profiled forward plus sampler time (`csrc/engine/mtp_varlen.hpp:223-257`; `P:270-288`).
Use a measured q=1..K+1 curve in production; section 6 uses a declared model instead.

The new plan ops and their existing counterparts are:

| Proposed op(s) | Wraps or replaces; dataflow and source |
|---|---|
| `dspark_feature_store`, `dspark_ctx_concat` | Capture and concatenate target attention inputs 37-39; replace no target computation (`P:89-93`; `deepinfer/model_executor/models/mtp/dflash.py:198-220`). |
| `dspark_main_proj`, `dspark_main_norm`, `dspark_main_kv_proj`, draft KV stores | Wrap packed/dense linear, RMSNorm and KV-store tasks for the reference `projection -> projection_norm -> main_kv_proj` path. Keep these projections replicated, as the reference does (`deepinfer/model_executor/models/mtp/dflash.py:118-123,146-153,219-228`; `R/include/mirage/persistent_kernel/runtime_header.h:141-142`; `R/persistent_kernel.py:2454-2463`). |
| `dspark_block_ids`, embedding, three `dspark_decoder` groups | Initialize golden/noise ids, reuse `embed_layer` and the target decoder's attention/router/shared/routed-expert ops, with draft dimensions and hyper-connections (`deepinfer/model_executor/models/mtp/dflash.py:230-267`; `superinfer/mpk/builders/deepseek_v4_1.py:602-642,675-683,709-710`). |
| `dspark_post_norm`, draft `lm_head`, K `dspark_markov_step`, K `dspark_confidence`, K slotted argmax groups | Reuse head norm/linear and argmax ops; add Markov lookup/GEMV and confidence math. Markov sampling is sequential, reading the preceding draft id (`superinfer/mpk/builders/deepseek_v4_1.py:684-693`; `superinfer/mpk/builders/tp_shard.py:23-27`; `deepinfer/model_executor/models/mtp/dflash.py:288-334`). |
| `dspark_verify` | Wrap `target_verify_strict_kernel` / task 271 with runtime L, output-budget and EOS bounds; drafts outside L are unverified (`R/include/mirage/persistent_kernel/runtime_header.h:174-177`; `R/tasks/speculative_decoding/target_verify_mtp.cuh:64-90`). |
| `dspark_commit`, `dspark_schedule` | Replace fixed-cap `mtp_prepare_verify_input_kernel` and adapt `mtp_accept_commit_kernel`: write committed tokens to `config.tokens`, committed count to `new_token_nums`, and next L to a distinct buffer (`R/tasks/speculative_decoding/mtp_token_ops.cuh:109-127`; `R/tasks/speculative_decoding/target_verify_mtp.cuh:256-287`; `R/include/mirage/persistent_kernel/persistent_kernel.cuh:300-321,398-409`). |

Replace `include_mtp`'s V3-style `mtp_enorm`, `mtp_hnorm`, `mtp_eh_proj`, `mtp_norm` and
`mtp_head` block with those DSpark groups. Its own note says DSpark is not modeled, and
V4.1 has no checkpoint tensors for its first three weights
(`superinfer/mpk/builders/deepseek_v4_1.py:696-717`;
`superinfer/mpk/builders/weights.py:263-269`). Extend sharding and weight mapping for the
new groups: the current TP sharder **refuses** `include_mtp` and excludes `mtp.*` from
its byte count (`superinfer/mpk/builders/tp_shard.py:117-118,287-293`).

Also enable a `dspark` method in `_spec_decode_enabled`, register its handlers, and expose
the scalar verifier to Hopper: today only `eagle3` enables the macro, the handler maps
contain only prompt lookup, and the speculative includes are in the Blackwell header
(`R/persistent_kernel.py:244-246,349-350,528-533`;
`R/tasks/hopper/task_header.cuh:1-43`; `R/tasks/blackwell/task_header.cuh:63-65`).

## 2. Collectives introduced and their cost per committed token

Use the replicated (8,8,8) cut: attention and MoE outputs are reduced once per layer,
with one global head argmax. Local argmax pack/unpack are not collectives
(`superinfer/mpk/builders/tp_shard.py:13-32,50-55`). Extend this cut to the three draft
layers; replicate context projection, Markov embedding lookup and confidence weights;
vocab-shard the draft head and Markov output projection. This proposed placement preserves
the reference sampling dependency while avoiding a network lookup of each previous draft
id (`deepinfer/model_executor/models/mtp/dflash.py:148-153,166-175,308-330`;
`superinfer/mpk/builders/tp_shard.py:23-27`).

| Source | Collectives per iteration | Alpha time per iteration | Evidence |
|---|---:|---:|---|
| Target attention | 40 | 1.38720 ms | `superinfer/mpk/builders/tp_shard.py:13-16,32` |
| Target MoE | 40 | 1.38720 ms | `superinfer/mpk/builders/tp_shard.py:17-20,32` |
| Target argmax, all q rows together | 1 | 0.03468 ms | `superinfer/mpk/builders/tp_shard.py:23-27,32` |
| Planned target Engram gathers | 2 | 0.06936 ms | `docs/reports/8card-design.md:55-56`; these are metadata, not present plan ops (`superinfer/mpk/builders/tp_shard.py:28-30`) |
| Added draft attention + MoE | 3 x 2 = 6 | 0.20808 ms | Three draft layers (`tests/server/models/checkpoints/deepseek_v4_1/config.json:145`); same two-reduction cut (`superinfer/mpk/builders/tp_shard.py:13-20`) |
| Added sequential draft argmax | K = 5 | 0.17340 ms | `deepinfer/model_executor/models/mtp/dflash.py:308-334`; `superinfer/mpk/builders/tp_shard.py:23-27` |
| Added context/Markov lookup/confidence/verify/commit/schedule | 0 with the replicated placement above | 0 | Local math and prefix rules (`deepinfer/model_executor/layers/tilelang_ops/dflash.py:67-69`; `R/tasks/speculative_decoding/target_verify_mtp.cuh:64-90,278-287`) |
| **Increment from speculation** | **11** | **0.38148 ms** | `6 + 5`; each times `A:13`'s 34.68 us |
| **Spec total, with planned Engram** | **94 = 83 + 11** | **3.25992 ms** | Sum of the rows above |

The existing incomplete graph has 81 collectives; adding only the speculative cut would
give 92. A faithful target including the two Engram gathers is **83 base versus 94 spec**.
Do not count those two gathers as newly introduced by DSpark, or count the target argmax
twice (`superinfer/mpk/builders/tp_shard.py:23-32`; `docs/reports/collectives-audit.md:145-165`).
Every rank participates in each collective; eight participants do not mean eight serial
charges (`docs/reports/collectives-audit.md:38-43`).

Zero coordination collectives for schedule/commit assumes identical replicated inputs
and deterministic decisions. Verify every rank's logged L, a and committed ids agree;
rank plans must already execute the same op sequence in lockstep
(`superinfer/mpk/builders/tp_shard.py:23-27,246-248`). A design that instead broadcasts
those decisions must add that collective to the 94 count and reprice it.

If m is mean committed tokens per iteration, spec costs `94/m` collectives and
`3.25992/m ms` of modeled collective time **per output token**, against base's 83 and
2.87844 ms. Examples, derived using `m=1+p+...+p^5` (section 6) and `A:13`:

| Per-position p, fixed L=5 | m | Collectives/output token | Collective ms/output token |
|---:|---:|---:|---:|
| 0.50 | 1.96875 | 47.746 | 1.65583 |
| 0.60 | 2.38336 | 39.440 | 1.36778 |
| 0.75 | 3.28809 | 28.588 | 0.99143 |
| 0.90 | 4.68559 | 20.062 | 0.69573 |

The layer payload grows with q, but the count stays fixed: `_allreduce` already describes
a `(batch, hidden)` operand (`superinfer/mpk/builders/tp_shard.py:105-109`). For K=5 a
draft-layer payload is 51,200 B and a q=6 target-layer payload is 61,440 B, using hidden
5120 and BF16's two bytes (`docs/reports/8card-design.md:58-61`; `P:85,183-184`). The table
above applies the requested constant alpha, not a measurement at these larger sizes.

## 3. What `max_batch_size = 1` costs verification; two fixes

`max_batch_size=1` is a **request limit** (`superinfer/engine/mpk.py:37,62-70`), but the
backend passes it directly as the plan's row count
(`superinfer/engine/_mpk_v41.py:82-85`). Both the runtime and wire reject larger batches;
metadata input/output tensors and the compiled token budget also have one row
(`superinfer/mpk/adapters/mirage/bind.py:55-57`;
`superinfer/mpk/adapters/mirage/wire.py:922-925,938-939,970-975`).

Keeping that wiring makes a full q=6 verification six target passes: **498 collectives
= 6 x 83**, **17.27064 ms** of collective time, versus 83 / 2.87844 ms for a single
multi-row target pass. Under section 6's rounded HBM model, target verification alone
costs `6 x 4.149273 = 24.89564 ms`, versus `7.59/2.88 + 2.87844 = 5.513857 ms` with six
causal rows together. These are derived costs using `P:210-223`,
`docs/reports/8card-design.md:55-57` and `A:13`, not device timings.

Even at perfect acceptance, six serial passes emit at most six tokens and drafting adds
positive work. Early stopping verification at the first mismatch can save unused passes,
but each emitted token still costs one base forward plus speculative overhead. Serial
verification therefore cannot beat base in this model (strict prefix plus bonus rule:
`R/tasks/speculative_decoding/target_verify_mtp.cuh:64-90`).

* **Fix A, recommended: separate request count from query rows.** Keep one request;
  introduce `rows_per_step=K+1`, enlarge plan activations and metadata, set
  `max_num_batched_tokens=max_tokens_per_request=K+1`, and use runtime q=1+L.
  Mirage already has separate request/token bounds and `MPK_TOKEN_ROOM`
  (`R/persistent_kernel.py:338-341,492-498`;
  `R/include/mirage/persistent_kernel/persistent_kernel.cuh:64-74`). Generalize sparse
  MLA, gather and index logits to each row's causal window/top-k; skip inactive rows in
  dense/MoE work. Their present interfaces describe single-query data, while top-k is
  already per batch row (`R/persistent_kernel.py:2404-2446,2465-2474`). Audit the builder's
  RMSNorm batch bound and native registration rather than just changing the CLI
  (`superinfer/mpk/builders/deepseek_v4_1.py:90-95,379-384`).
* **Fix B: implement real multi-request packing and represent verify positions as batch
  slots.** Raising `max_batch_size` alone hits the refusals above. It also requires parent
  prefix sharing, row-specific positions/causal dependencies and explicit page ownership:
  each request currently has its own `step` and frees its page table at completion, while
  V4.1 task metadata reads only request zero
  (`R/include/mirage/persistent_kernel/persistent_kernel.cuh:296-321,341-359`;
  `R/tasks/hopper/v41_kv_common_hopper.cuh:61-70`). This is a broader runtime change;
  sibling slots cannot safely alias the same pages under the current ownership rules.

## 4. Rejected KV: logical rollback, safe reuse and page return

The runtime call is **`prepare_next_batch(RuntimeConfig const &config)`**, not a
speculative `free(rejected_tokens)` API
(`R/include/mirage/persistent_kernel/persistent_kernel.cuh:283-286`). Under
`MPK_SPEC_DECODE`, it advances `step` by `config.new_token_nums[request_id]`; the DSpark
commit must set this to 1+a. It builds the next input starting at that committed step,
so rejected target positions are overwritten by subsequent work
(`R/include/mirage/persistent_kernel/persistent_kernel.cuh:300-321,391-409`). Clamp commit
at the first EOS and remaining output budget: the current completion check examines only
the last token of the advance (`R/include/mirage/persistent_kernel/persistent_kernel.cuh:336-339`).

Retain rejected suffix pages for reuse within the request; return owned pages to
`config.page_queue` when the request completes. Those are distinct operations: current
allocation copies old page IDs and only allocates a growing suffix, and completion
explicitly enqueues each owned page
(`R/include/mirage/persistent_kernel/persistent_kernel.cuh:341-359,418-437`).

**Variable L needs an allocator change.** `step + q` can shrink after rejection and a
shorter scheduled prefix. Current code copies `num_old_pages_g` entries but records the
new span from `ceil((step+q)/bs)`, with no suffix-return loop. A retained page can then
fall outside the recorded ownership span. Track allocated capacity independently from
logical visible length, or explicitly return surplus pages before shortening the table;
if capacity is retained, give `v41_step` a separate logical length rather than deriving
it from the capacity-sized page span (`R/tasks/hopper/v41_kv_common_hopper.cuh:63-70`).
Simply changing line 401 to q is insufficient. This is a deduction from
`R/include/mirage/persistent_kernel/persistent_kernel.cuh:414-437,456`, not an existing
rollback facility. Spec mode also compiles out sliding-window page returns
(`R/include/mirage/persistent_kernel/persistent_kernel.cuh:438-455`).

Position rollback alone does not undo destructive ring writes:

| State | Required addition and evidence |
|---|---|
| Target and draft SWA rings | Allocate `WINDOW+K` physical slots, retain the logical WINDOW mask, and update store/gather indexing. The store uses `pos % WINDOW`; a rejected future row can overwrite committed history needed on replay (`R/tasks/hopper/v41_swa_kv_store_hopper.cuh:56-68`; draft uses the target window/cache layout: `deepinfer/model_executor/models/mtp/dflash.py:143-144,219-228`). |
| Compressor score/latent ring | Preserve committed history through the maximum speculative lead: e.g. `RATIO+K` slots, with block-end reads indexed by their actual positions; retain per-row causal compressed-cache visibility. Current writes use `pos % RATIO`, then block completion reads every slot (`R/tasks/hopper/v41_kv_compress_hopper.cuh:68-96,103-116`). Snapshot/restore is another valid implementation. |
| Compressed cache and index selection | Mask records beyond each query's causal end and recompute rejected suffix records before reuse; the compressor writes by absolute compressed position (`R/tasks/hopper/v41_kv_compress_hopper.cuh:69-72,103-116`; current gather/index interfaces: `R/persistent_kernel.py:2430-2446,2465-2474`). |
| Draft context cache | Preserve the reference ordering: target context keys at rejected positions are overwritten by `forward_drafts` before a read (`deepinfer/model_executor/models/mtp/dflash.py:204-208`). |

This refines `P:228-248`: delaying all compressor writes until acceptance can hide a
just-completed block from a later query in the same verify step. Ring preservation plus
per-query visibility, or transactional state, is required by the compressor's sequential
row loop (`R/tasks/hopper/v41_kv_compress_hopper.cuh:68-116`).

## 5. Paired spec/base benchmark protocol

Extend the current bench/report path; keep its batch 1, 2048 input, 256 output, greedy,
100 warmups and three repetitions (`superinfer/mpk/adapters/mirage/single_card.py:54-65`).
Run `base`, `spec_fixed` and `spec_confidence` on **the same fixture**, prompt IDs, tensor
values, precision, context, rank layout and output budget. Include fixture/config/tensor
hashes, prompt seed, commit and compile-row capacity in the pairing key; the current
report already records protocol, fixture, dtype, weights, device and commit
(`superinfer/mpk/adapters/mirage/single_card.py:75-77,186-203`). Alternate paired mode order
after warming each compiled plan; this is a proposed control for this protocol.

Use a fixture containing the target feature layers and their KV/index sources plus all
three draft layers for **every mode** (`P:302-307`). The ordinary smoke fixture uses
layers `(0,1,2,3,20,21,24,25)`, so cannot be the subtraction baseline for a different
DSpark subset (`superinfer/mpk/builders/fixture.py:45-66`). A reduced fixture establishes
implementation behavior, not release acceptance; the release comparison uses the full
model and fixed natural-text prompts (`P:337-340,398-409`).

Compile the base arm with the same K+1 row capacity and the same multi-query fixes, but
q=1 for decode and no draft execution. Prefill uses available token room, whereas ordinary
decode explicitly caps q at one; otherwise raising spec's row capacity also accelerates
prefill and contaminates TTFT/e2e subtraction
(`R/include/mirage/persistent_kernel/persistent_kernel.cuh:391-404`). Report load/compile,
prefill/TTFT and decode separately, consistent with the current report's distinct timing
fields (`superinfer/mpk/adapters/mirage/single_card.py:180-203`).

Add a bounded device step log, copied after the launch, with request/step, generated G,
selected L, accepted a, committed n, per-position raw c and prefix s, acceptance flags and
iteration time. The existing poller observes only changes in `step[0]`, so it cannot
recover confidences or separate several unseen iterations
(`superinfer/mpk/adapters/mirage/wire.py:812-840`; `P:326-330`). Proposed report fields:

| Field, per mode and paired request | Definition; connection to existing evidence |
|---|---|
| `generated`, `verified`, `accepted`, `rejected`, `unverified` | Sum G, L, a, L-a, G-L respectively; target rows are `sum(1+L)`. `TokenDelta.drafted_tokens` means **verified**, not merely generated (`superinfer/engine/types.py:116-117`). Base has zero draft counts. |
| `accepted_per_step`, `accepted_hist`, `tokens_per_step` | Mean a, histogram of a, and mean 1+a. Keep accepted drafts separate from committed output including the bonus (`R/tasks/speculative_decoding/target_verify_mtp.cuh:80-90`). Log EOS/budget-trimmed steps separately. |
| `acceptance_rate` | `sum(a)/sum(L)`; null if no drafts were verified. Check `verified = accepted + rejected`, `generated = verified + unverified`, and committed progress against the step log (`superinfer/engine/types.py:116-117`; `P:315-320`). |
| `acceptance_by_confidence_bucket` | Fixed buckets `[0,.2), [.2,.4), [.4,.6), [.6,.8), [.8,1]`: generated, verified, accepted and rejected counts plus accepted/verified and mean predicted score. Produce separate raw-c and prefix-s tables, split by position and mode. Raw confidence is multiplied before scheduling (`csrc/engine/scheduler.hpp:1243-1250`). Unverified drafts have no acceptance label; do not count them as rejections. |
| `verify_len_hist`, `iteration_ms_by_rows` | Histogram L=0..K and measured iteration time grouped by actual q=1+L, with draft/sampling time included in the scheduling denominator (`csrc/engine/mtp_varlen.hpp:223-257`; `P:315-321`). |
| `itl_p50_ms`, `itl_p95_ms`, `decode_tok_s`, `e2e_tok_s`, `ttft_ms` | Report all modes using the same definitions. Current ITL distributes a time interval across its observed step advance; decode rate is `(out-1)/(end-TTFT)` and e2e is `out/end` (`superinfer/mpk/adapters/mirage/single_card.py:80-92,180-196`). |
| `ids_equal_base`, `output_count`, paired deltas/ratios | Compare all output IDs, not only the displayed first IDs; subtract paired ITL and tok/s and report their ratios too. Lossless verification is the seam contract (`superinfer/engine/types.py:82-85`; existing output/report handling: `superinfer/mpk/adapters/mirage/single_card.py:168-175,199-202`). |

For spec ITL, an iteration of duration dt committing n tokens contributes n samples dt/n
to the amortized kernel metric, matching current `stats`. Also record actual streaming
arrival gaps/burst sizes separately: cached `next_token` delivery is not a device iteration
measurement (`superinfer/mpk/adapters/mirage/single_card.py:88-90`;
`superinfer/mpk/adapters/mirage/wire.py:903-906`). Use identical EOS/budget clipping and
exclude the first output token from the decode numerator in both arms. A log over several
q values must use actual total decode time/committed tokens, not `T(mean(q))`
(`superinfer/mpk/adapters/mirage/single_card.py:182-184`; `P:315-328`).

Confidence buckets are selected samples: `spec_fixed` supplies labels across the cap,
while `spec_confidence` labels only scheduled prefixes. Publish their verified counts and
both raw conditional and prefix-survival calibration. Compare prefix score s_j with
`a>=j` over all verified positions. For raw c_j calibration, condition on the earlier
prefix matching (`j<=a+1`): log reached/matched/mismatched counts, with later verified
positions marked prefix-discarded. A high score on unverified drafts is not a measured
acceptance result (first-mismatch rule:
`R/tasks/speculative_decoding/target_verify_mtp.cuh:64-90`; prefix selection rule:
`csrc/engine/scheduler.hpp:1243-1250`; `csrc/engine/mtp_varlen.hpp:251-263`).

Keep the existing M-SPEC deployment gate distinct from break-even: paired geometric-mean
ITL improvement >=15%, >=80% of pairs improving, median acceptance_rate >=0.6, and identical
tokens at the smallest passing cap in {1,3,5} (`docs/experiments.md:24`). No measured
base/spec ITL or tok/s is produced by this documentation round; the tables below are
predictions from cited inputs.

## 6. Batch-one break-even, with arithmetic

Assume independent, stationary **conditional per-position** acceptance p. Strict prefix
acceptance then gives `P(a>=j)=p^j` and expected committed tokens
`m_L(p)=1+p+...+p^L`. The leading one is the correction/bonus, not an accepted draft
(`R/tasks/speculative_decoding/target_verify_mtp.cuh:64-90`; `P:370-387`). If measured
iteration time is T_spec(L) and base time per token is T_base, break-even is
`m_L > T_spec(L)/T_base`. For mixed lengths, use `sum(iteration_time)/sum(committed)`
against the paired base rate; do not infer one p from an aggregate acceptance rate.

**Collective-only lower bound**, with the planned Engram scope from section 2:

```text
T_base_comm = 83 * 0.03468 = 2.87844 ms
T_spec_comm = 94 * 0.03468 = 3.25992 ms
m_5 > 94/83 = 1.13253012
1 + p + p^2 + p^3 + p^4 + p^5 = 1.13253012
p = 0.117024
```

This counts neither extra target rows nor draft HBM work, so **0.117 is not the full
break-even acceptance** (HBM plus communication objective:
`docs/reports/8card-design.md:38-57`; alpha: `A:13`).

For a reproducible full illustrative model, retain P's **rounded** target bytes per card
for q=1..6: `[3.66,4.58,5.41,6.18,6.91,7.59] GB`, and draft bytes `0.79 GB/iteration`
(`P:203-225`). These are uniform-routing estimates, not traffic measurements. Assume
eta=0.6 and H200 BW=4.8 TB/s (`docs/reports/8card-design.md:57`), so effective BW is
2.88 GB/ms. Keep the constant alpha requested here and include 83/94 collectives:

```text
T_base    = 3.66/2.88 + 83*0.03468 = 4.14927333 ms/token
T_spec(5) = (7.59+0.79)/2.88 + 94*0.03468 = 6.16964222 ms/iteration
ratio     = 6.16964222/4.14927333 = 1.48692114
m_5(p)    = 1.48692114  ->  p = 0.328312 (about 32.8%)
aggregate accepted/verified at this point = (m_5-1)/5 = 0.097384 (9.74%)

T_spec(1) = (4.58+0.79)/2.88 + 94*0.03468 = 5.12450333 ms/iteration
m_1(p)    = 1+p > 5.12450333/4.14927333 = 1.23503634
scheduled break-even: p > 0.235036 (about 23.5%), choosing L=1
```

Checking L=1..5 gives roots `[0.235036,0.244643,0.273595,0.302478,0.328312]`;
thus L=1 is the earliest modeled break-even. At fixed L=5, **32.8% per-position p is
not 32.8% accepted/verified**: later positions contribute only after the entire earlier
prefix survives. This distinction follows directly from the verifier's first-mismatch
loop (`R/tasks/speculative_decoding/target_verify_mtp.cuh:64-90`). P's byte-only thresholds
0.581/0.470 (`P:382-394`) omit this measured-alpha amortization and are not the thresholds
of the present time model.

Predictions at fixed L=5, from exactly the arithmetic above (not bench results):

| Mode / p | Accepted drafts/verified | Committed/step | Amortized ITL ms | Decode tok/s |
|---|---:|---:|---:|---:|
| Base | n/a | 1 | 4.14927 | 241.01 |
| Spec / 0.50 | 0.19375 | 1.96875 | 3.13379 | 319.10 |
| Spec / 0.60 | 0.27667 | 2.38336 | 2.58863 | 386.30 |
| Spec / 0.75 | 0.45762 | 3.28809 | 1.87636 | 532.95 |

The scheduler scans the entire L curve, not a fixed confidence cutoff; for p=.50 and .60
the modeled best lengths are respectively 3 and 4. Task/scheduler latency, nonuniform
routing, larger-payload collective latency, actual HBM efficiency and confidence
miscalibration can move these thresholds. Measure T_spec(q) and acceptance with section
5 before a speed claim; both the base plan's omitted hyper-connections/Engram and draft
feature fidelity remain prerequisites (`P:337-340,392-409`;
`superinfer/mpk/builders/deepseek_v4_1.py:317-337`; `A:34-39`).

Reproduce all roots and the fixed-length predictions without GPU imports:

```bash
export TMPDIR=/data/tmp
python3 - <<'PY'
# Inputs: P:210-223; docs/reports/8card-design.md:57; A:13.
b = [3.66, 4.58, 5.41, 6.18, 6.91, 7.59]
alpha = 34.68 / 1000
base = b[0] / 2.88 + 83 * alpha
spec = [(x + .79) / 2.88 + 94 * alpha for x in b]
def m(p, L):
    return sum(p ** j for j in range(L + 1))
def root(ratio, L):
    lo, hi = 0., 1.
    for _ in range(80):
        p = (lo + hi) / 2
        if m(p, L) < ratio:
            lo = p
        else:
            hi = p
    return hi
print('base_ms', base, 'base_tok_s', 1000 / base)
print('spec_ms_by_L', spec)
print('collective_only_p', root(94 / 83, 5))
for L in range(1, 6):
    p = root(spec[L] / base, L)
    print('L', L, 'p', p, 'accepted/verified', (m(p, L)-1) / L)
for p in [.5, .6, .75, .9]:
    n = m(p, 5)
    best = max(range(6), key=lambda L: m(p, L) / spec[L])
    print('p', p, 'tokens/step', n, 'acceptance', (n-1)/5,
          'collectives/token', 94/n, 'comm_ms/token', 94*alpha/n,
          'ITL_ms', spec[5]/n, 'tok_s', 1000*n/spec[5], 'best_L', best)
assert abs(root(spec[5] / base, 5) - .3283116036) < 1e-9
assert abs(root(spec[1] / base, 1) - .2350363357) < 1e-9
PY
```
