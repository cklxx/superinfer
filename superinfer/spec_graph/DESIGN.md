# A device-owned DSpark decode step

Status: design only, 2026-10-29. No serving-path change or performance claim.

## Scope and evidence

Source baseline: vLLM `5df63a7203cdb9328d824a27b682e77c7b9928be`, imported
in `62c3b60f`; this trace was read at `f0800b98`. All current-source references
below are repository-relative `file:line` references at that baseline. `old:`
references mean commit `ad508c6fbcdfdffc25a8f3bf20f07e402d1aa42b`, not code to merge.

The steady-state case is one text request, completed prefill, TP4, PP/DP/DCP1,
DSpark `k=5`, no adaptive verification, no structured outputs, no requested
logprobs, no custom processors/LoRA/KV transfer. The server allows more requests;
concurrency one is the benchmark workload, not `max_num_seqs=1`.
`superinfer/pins.yaml:43-62` pins the model, image and serving arguments.
MEASURED baseline: **315.16 tok/s per user p50**, as recorded in
`superinfer/pins.yaml:54`; this work has not remeasured it. The configured
synthetic acceptance length **3.51 is an input, not measured real acceptance**.

This is a source-level launch/copy/decision trace, not an Nsight trace. It
enumerates the control boundary and expands sampling, drafting and input-prep
operations. Target/draft backbone graph nodes remain the stock model kernels
(including their collectives); exact CUDA kernel names, multiplicities inside
library calls, overlap and idle time require the pinned-runtime trace. PyTorch
indexing/copy/reduction expressions below are device work, not assumed to be
one CUDA kernel each. A Triton JIT warning is evidence of compilation, not by
itself proof of where a graph boundary is. The source establishes those
boundaries. `/data/tmp/ix/ours/serve.log:504-510` records separate target and
DSpark capture; line 544 records `_resample_kernel` JIT during inference.

The pinned server does not specify per-request sampling parameters or an
explicit async-scheduling switch. Sampling processor branches below therefore
state their conditions rather than inventing a client temperature/top-p.
Both synchronous and async scheduler feedback paths are identified.

## 1. Stock step: target verify starts to next target verify starts

Notation: **H** = host decision/dispatch; **G** = device operation; **H2D/D2H**
= explicit copy; **UVA** = GPU reads mapped host storage, not a CPU callback.
The main-stream order is below. Output-copy work runs on a separate stream.

### 1.1 Verify, logits and rejection

1. **H → graph replay.** `vllm/v1/worker/gpu/model_runner.py:1997-2044`
   selects FULL replay, PIECEWISE execution, or eager execution. FULL calls
   `vllm/v1/worker/gpu/cudagraph_utils.py:550-563`: offloader synchronization
   followed by `graphs[desc].replay()`. This graph is the target **forward**, not
   its LM head/rejection/draft/input preparation. PIECEWISE goes through
   `run_pw_graph` at `cudagraph_utils.py:571-576`; breakable replay is a Python
   sequence of graph segments and eager functions, not one full-step graph
   (`vllm/compilation/breakable_cudagraph.py:3-20`).
2. **G inside target forward.** Stock embedding, decoder layers, attention,
   routing/experts, TP collectives and final hidden states execute. Entry:
   `vllm/models/deepseek_v41/nvidia/model.py:1639`. Retain these kernels unchanged
   for this work. Engram CPU offload does **not** mean a per-token CPU embedding
   decision: its GPU lookup reads host-backed weight storage
   (`vllm/models/deepseek_v41/common/engram.py:1095-1164`). There is still
   host-memory traffic. Prefetch has captured stream/event dependencies in FULL;
   PIECEWISE can have eager breaks (`engram.py:1606-1647`). Do not claim
   “no host-memory reads” when claiming “no CPU decision”.
3. **H.** Forward finishes enqueuing; runner saves tensor references and batch
   metadata in `ExecuteModelState` (`model_runner.py:2046-2075`).
   `sample_tokens` takes that state (`model_runner.py:2095-2139`). These Python
   calls need not wait for the GPU; stream ordering supplies the dependency.
4. **G outside target graph.** Gather hidden rows at `logits_indices`, then
   target LM head and vocab gather (`model_runner.py:1614-1615`;
   `vllm/models/deepseek_v41/nvidia/model.py:1609-1614`;
   `vllm/model_executor/layers/logits_processor.py:122-150,180-204`). Batch-sharded
   sampling is off unless requested (`vllm/config/vllm.py:3030-3035`); its
   all-to-all path is not this baseline. Normal TP logits communication remains.
5. **H/G, request-dependent.** No grammar mask in this case. Optional NaN
   counting runs before processing if enabled; gather each logits row's input
   ID and position with `_gather_draft_sampled_kernel`
   (`vllm/v1/worker/gpu/spec_decode/rejection_sampler.py:414-425,115-144`). Host
   reads CPU sampling settings and chunk boundaries (`rejection_sampler.py:435-453`);
   concurrency one uses the one-request verification chunk. Computing
   `chunk_cu_num_logits = tensor - lo` is also device work
   (`rejection_sampler.py:333-350`).
6. **G, conditioned by immutable request settings.**
   `vllm/v1/worker/gpu/sample/sampler.py:226-276` either returns logits directly,
   or copies them to FP32, runs configured logits processors/thinking-budget
   processing, temperature, min-p and top-k/top-p. CPU flags choose these
   operations; device positions/history determine their values. No separate
   ordinary `Sampler.sample()` Gumbel draw is made before spec verification.
7. **G.** Execute the rejection sequence in §2, yielding sampled IDs and count.
   `_get_num_sampled_and_rejected_kernel` then computes true counts
   (`rejection_sampler.py:455-461`;
   `vllm/v1/worker/gpu/input_batch.py:508-553`). In decode, `n = accepted drafts
   + 1`,`r = 6 - n`; these are **device tensors**, not`.item()` results.
   Optional sampled logprobs add flatten/top-k operations at
   `rejection_sampler.py:177-218`; absent in the scoped case.

### 1.2 Output snapshot, commit and proposal

1. **H → asynchronous D2H.** Construct output metadata, then `AsyncOutput`
   (`model_runner.py:2168-2192`). The copy stream waits for main-stream sampling,
   copies sampled IDs and counts into pinned CPU storage, and records an event
   (`vllm/v1/worker/gpu/async_utils.py:137-171,264-266`). Optional logprob/NaN/
   sampling-mask/aux/fault outputs add copies only when enabled. This snapshot
   is deliberately started **before** device state update and draft proposal;
   the drafter does not wait for host consumption.
2. **G.** `_post_update_kernel` updates GPU `last_sampled_tokens`, token history,
   total length, optional penalty counts and computed length
   (`model_runner.py:2212-2223,1679-1707`; `input_batch.py:557-654`). Computed
   length advances by `query_len - num_rejected`, not by the scheduled six
   unconditionally. Generic `model_state.postprocess_state` is a no-op for this
   attention model (`vllm/v1/worker/gpu/model_states/interface.py:167`). This is
   already an on-device accept/commit operation, but it does not enforce EOS or
   request max-output length. Host stop processing is later.
3. **H/G.** `observe_verification` only launches estimator work when an
    estimator exists (`vllm/v1/worker/gpu/spec_decode/speculator.py:489-501`);
    adaptive verification is disabled here. Select the target's drafter hidden
    state buffer (`vllm/v1/worker/gpu/spec_decode/utils.py:16-32`).
4. **H and G outside DSpark graph.** Enter `propose`
    (`vllm/v1/worker/gpu/spec_decode/dflash/speculator.py:343-452`). Compute a
    maximum from the **CPU upper-bound** sequence-length tensor at line 374;
    its `.item()` is not a D2H sync. For auxiliary hidden states, `torch.cat`,
    `main_proj`, `main_norm`, then D2D copy into persistent draft hidden storage
    run outside the draft graph (lines 383-389;
    `vllm/models/deepseek_v41/nvidia/dspark.py:161-166`).
5. **G.** Once per draft KV group, `_prepare_dflash_inputs_kernel` writes
    context positions/slots, bonus/noise query IDs, query positions/slots,
    query offsets and seq-lens, sample indices/positions/request mapping,
    temperature/seeds and padding (`dflash/speculator.py:422-452,534-731,778`).
    It masks rejected context rows to `PAD_SLOT_ID`; valid context ends at
    `ctx_end - r` (lines 582-634). It takes the bonus from GPU `last_sampled`.
    DSpark anchor-as-first uses **five** query rows, not the target's six
    (`dspark/speculator.py:46-55`). Its sample position is query position + 1.
6. **H.** Dispatch the draft graph (`dflash/speculator.py:454-475`). DP1 has no
    DP coordination. FULL replay covers the six context rows; the empty tail
    fill is a no-op at exact c1 sizing; extra prefill context would be computed
    before replay (lines 477-493). If a draft backend lacks in-graph decode
    metadata update, build metadata outside (lines 495-507); do not assume FULL
    alone captured that preparation.
7. **G inside separate DSpark FULL graph.**
    `dflash/speculator.py:513-515` replays a graph captured with
    `_prepare_graph_forward` (`dflash/speculator.py:152-179`;
    `vllm/v1/worker/gpu/spec_decode/dflash/cudagraph.py:79`). It includes:
    + Context-KV precompute/store: per draft layer, fused projection, KV norm,
      fused RoPE/quant/insert; rejected rows' slots are masked
      (`nvidia/dspark.py:169-199,254-277`).
    + Draft decode metadata update when supported, via each backend's
      `update_draft_decode_metadata`
      (`spec_decode/speculator.py:587-601`).
    + Parallel draft backbone (`dspark/speculator.py:250-268`;
      `nvidia/dspark.py:201-250`): embedding, HC expansion, draft layers,
      collapse, and any configured TP/SP collectives.
    + Gather sample hidden rows; base draft logits = norm/head/vocab gather;
      gather bonus-token IDs (`dspark/speculator.py:156-177`;
      `nvidia/dspark.py:343-358`).
    + For each of five Markov positions: embedding, bias projection (including
      its logits communication), add bias, sample, store draft ID, use it as
      the next Markov input (`dspark/speculator.py:179-190`). Probabilistic
      drafting calls `gumbel_sample`, caches logits, reduces per-vocab-block
      maxima and gathers the selected ID
      (`dspark/speculator.py:116-154`;
      `vllm/v1/worker/gpu/sample/gumbel.py:336-408`). The random key uses
      `sample_pos - 1`, with the drafting namespace. No reduced-vocab scatter
      for this full-vocab model (`nvidia/dspark.py:285-286`). Greedy drafting
      instead uses argmax; optional draft-top-k/confidence-head branches are
      separate configurations, not assumed baseline work.
8. **G outside draft graph.** Scatter draft IDs into persistent request slots
    (`model_runner.py:2255-2261`); gather them for the handler
    (`model_runner.py:2266-2269`). **No draft-ID D2H** for unstructured requests:
    `DraftTokensHandler.set_draft_tokens` returns without copying
    (`spec_decode/utils.py:59-89`). The gather expression is still evaluated.
    Structured-output validation would add D2H, event wait and CPU grammar
    processing and is excluded. KV-connector post-forward hooks run on host,
    but no transfer is enabled in this scope (`model_runner.py:2275-2280`).

### 1.3 Host scheduling and the next inputs

1. **D2H completion/H.** Output consumption calls
    `AsyncOutput.get_output()` and synchronizes its **copy event**, then converts
    arrays to lists and truncates to GPU `n` (`async_utils.py:173-184`). It does
    not wait for draft completion merely to obtain sampled IDs.
    + Synchronous engine: wait on execution, sample, process aborts, call
      `scheduler.update_from_output` (`vllm/v1/engine/core.py:657-687`).
      `post_step` fetches placeholder draft IDs when no grammar needs real IDs
      (`engine/core.py:689-696`; `spec_decode/utils.py:82-89`).
    + Async engine: enqueue schedule/execute/sample before collecting older
      output; when the queue fills, wait on its oldest future
      (`engine/core.py:698-785`). AsyncScheduler accounts for optimistic output
      placeholders and draft placeholders
      (`vllm/v1/core/sched/async_scheduler.py:17-78`). This overlaps work; it
      **does not remove per-step scheduler/worker Python dispatch**. Do not
      describe all stock scheduling as a serial D2H round trip.
2. **H.** Scheduler removes rejected speculative counts
    (`vllm/v1/core/sched/scheduler.py:2115-2128`), appends output tokens and checks
    stop **token by token** (`scheduler.py:2493-2510`;
    `vllm/v1/core/sched/utils.py:98-140`). EOS/stop IDs take precedence over length
    termination; length checks precede repetition's min-token gate. It handles
    completion/freeing, prefix-cache accounting, preemption, block allocation,
    and chooses next scheduled token/draft counts. KV allocation sites include
    `scheduler.py:776-788,1256`. These are host ownership decisions, not sampling.
3. **H/UVA/G.** Next `execute_model` finishes/frees/adds/updates requests and
    applies staged block-table writes (`model_runner.py:1730-1737`). Existing
    request updates mutate CPU computed-length upper bounds; they do not
    overwrite the device's precise post-rejection computed count
    (`model_runner.py:1236-1255`). New blocks may require zeroing and COW copies
    (lines 1257-1269). Block writes are staged through mapped host buffers and
    `_apply_write_kernel`, not a full block-table H2D every step
    (`vllm/v1/worker/gpu/block_table.py:110-143`;
    `vllm/v1/worker/gpu/buffer_utils.py:196-224,251-303`). Even with no new blocks,
    `num_blocks.copy_to_uva()` publishes a host-backed count view.
4. **H.** Sort requests, calculate scheduled/logit row counts, decide
    prefill/decode and graph descriptor (`model_runner.py:1272-1352,1750-1798`).
    In this steady state the live shape is one request, six target rows.
5. **H2D/G.** `prepare_inputs` performs:
    + Optional padding-mask fills (`model_runner.py:1363-1367`).
    + H2D `idx_mapping` (line 1372), cumulative logits offsets (line 1407),
      padded `query_start_loc` (line 1435). `async_tensor_h2d` stages pinned CPU
      data and issues a nonblocking device copy
      (`vllm/utils/torch_utils.py:716-744`).
    + `_expand_idx_mapping_kernel` (`model_runner.py:1441-1444`;
      `input_batch.py:691-728`). No prefill gather in steady decode.
    + `_prepare_pos_seq_lens_kernel` reads the **device** computed count
      (`model_runner.py:1460-1467`; `input_batch.py:348-403`).
    + `_combine_sampled_and_draft_tokens_kernel` installs bonus + GPU draft IDs
      and logits indices (`model_runner.py:1472-1483`; `input_batch.py:406-505`).
      Token IDs do **not** round-trip through the scheduler.
    + CPU builds sequence-length upper bounds and the `InputBatch` object
      (`model_runner.py:1496-1551`). No exact-length D2H here.
6. **G/H.** Gather block tables and compute physical slot mappings
    (`model_runner.py:1556-1574`; `block_table.py:162-171,200-217`). Build
    model-specific attention metadata (expanded below). Before forward,
    `_gather_lookback_kernel` gathers token history for Engram
    (`vllm/models/deepseek_v41/nvidia/model_state.py:278-298`), invoked through
    `model_runner.py:1959-1967`. Host prepares context/EPLB/timing hooks
    (lines 1986-1995), then reaches the **next target replay**, step 1.

### 1.4 Metadata work is part of the gap, not already in target FULL

`model_runner.py:1915-1926` calls model-state metadata preparation **before**
FULL replay. `vllm/v1/worker/gpu/model_states/default.py:169-238` constructs
CPU scalar bounds and calls `vllm/v1/worker/gpu/attn_utils.py:457-580`, which
walks KV groups and invokes builders. Many returned tensors have stable
addresses but still need new **contents** each step:

+ V4.1 prefix-replay metadata: stage a CPU replay-start array to GPU even when
  decode entries are zero, when a replay window is configured
  (`nvidia/model_state.py:338-368`). The prefill replay/trim branch is not the
  small FULL decode path (`model_state.py:438-461`).
+ Per-token request indices: shared/cached token-to-request mapping used by
  builders; compressed MLA additionally clamps its block table and computes
  compressed slots for ratio > 1
  (`vllm/models/deepseek_v41/sparse_mla.py:185-205`).
+ SWA: validity comparison, padded-length fill, causal window indices/lens;
  DSpark uses the noncausal equivalent. Host creates per-layer-type tile-plan
  holders (`vllm/v1/attention/backends/mla/sparse_swa.py:594-674,724-739`).
  Plan reuse cannot retain a stale sequence-length-dependent plan.
+ FP8 H200 indexer: compressed slots when needed
  (`vllm/v1/attention/backends/mla/indexer.py:1429-1452`); query-length difference
  and copy (1599-1606), host uniformity/native/flattening decision (1608-1640),
  `_PREPARE_UNIFORM_DECODE_KERNEL` and tail fill in unpadded uniform flattening
  (`indexer.py:1184-1206`), or explicit expand/repeat/fills for padded/variable
  layouts (1207-1253). `next_n=6` and flattening do not imply the SM100 sparse
  indexer backend. Compression adjusts device lengths (1723-1734); paged-MQA
  scheduler metadata is built and copied into its persistent buffer
  (1742-1752). Record the actual padded descriptor when profiling.
+ Compressor: token-to-request mapping and `_ring_slot_mapping_kernel`
  (`vllm/models/deepseek_v41/compressor.py:104-133`). Ring state is position
  sensitive and must not be omitted from rollback/stop reasoning.

A graph which joins only target + rejection + draft but leaves these calls in
Python is **not** the requested device-owned step.

## 2. Synthetic and block verification are different graphs

Shared wrapper: `spec_decode/rejection_sampler.py:244-287`. Exact launch order
in `vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py`:

| Order | Synthetic | Block | Source |
| --- | --- | --- | --- |
| 1 | Local target/draft logits statistics | Same | `:1095-1139` |
| 2 | Absent | Cumulative joint log-ratio | `:1141-1175` |
| 3 | Absent | Local residual mass if draft logits exist | `:1177-1213` |
| 4 | `_rejection_kernel` | `_rejection_kernel` | `:1218-1263` |
| 5 | `_resample_kernel` | `_resample_kernel` | `:1265-1311` |
| 6 | `_insert_resampled_kernel` | `_insert_resampled_kernel` | `:1313-1328` |

The gather, parameter processing and count kernel in §1 surround this table.
These kernel launches are outside the target/draft graphs in stock runner v2.
Even greedy requests enter the wrapper's resample launch; its device branches
may skip work. Block's precomputation launches are selected by the configured
method/draft-logits presence, not eliminated by a host read of temperature.

+ **Synthetic:** conditional rates are constructed at initialization
  (`rejection_sampler.py:165-173`; `vllm/config/speculative.py:566-601`). Device
  uniforms use the request seed and absolute target-input position. Acceptance
  uses `u < rate`, not model agreement/probability ratio, for both greedy and
  nongreedy (`rejection_sampler_utils.py:571-591,659-668`). Invalid placeholders
  still reject. This benchmarks a supplied acceptance distribution; it is not
  a correctness claim for the target distribution. The usual resample path
  still runs; do not replace this with a constant accepted count.
+ **Block, greedy target:** sequential exact draft/target-argmax prefix match
  (`:573-597`), followed by the target mismatch/bonus token. This is the first
  exact-ID equivalence target.
+ **Block, nongreedy target:** joint-ratio/residual-mass verification
  (`:598-629,671-695`) and the block-corrected resampling branch (`:855`), not a
  simple first-failed independent ratio test. Keep stock kernels/RNG semantics;
  porting the old greedy accept loop here would change the distribution.
+ **Draft probabilities:** probabilistic DSpark stores the conditional logits
  after each sequential Markov bias, addressed by persistent request index and
  draft column. These must survive until the next verification finishes;
  overwriting them early silently corrupts real block acceptance.

## 3. Proposed implementation: one captured step, bounded run-ahead

### 3.1 Contract and eligibility

Introduce a default-off experimental step-graph flag (name is not yet an API).
Start with c1 post-prefill, fixed k, PP/DP/DCP1, stock TP collectives and fixed
request sampling settings. Support separate synthetic and block specializations;
no change to target/draft math. Prefill/bootstrap and admission remain stock.

Reject/fall back before leasing for: structured output/CPU processors, string
stops, repetition stopping until implemented on device, LoRA changes, multimodal
input, KV connectors/offloading that require host decisions, adaptive k,
preemption, incompatible backend capture, or insufficient reserved KV/output
space. Engram's GPU UVA lookup is allowed only if its complete stream DAG
captures correctly. Changing a sampling option, model/weights, request identity
or TP topology invalidates the specialization. Never silently keep running a
stale graph.

“One graph per step” means one top-level CUDA graph launch **per TP rank** with
many kernel nodes/collectives; not one kernel, one launch across all GPUs, or a
Python call which secretly replays several graphs. “No CPU in between” means
no CPU-produced token/acceptance/position/metadata dependency between steps.
CPU graph enqueue and asynchronous output handling still exist.

### 3.2 Device state and invariants

Preallocate per request/rank, with stable addresses:

+ Request generation/lease ID; active/done/yield bits; exact computed cursor
  `C`, total token length `L`, prompt length, emitted count; stop IDs and limits;
  sampling settings/seeds; stock history/penalty state.
+ Target IDs/positions/seq-lens/logits indices, static request/query mappings;
  target and draft metadata/slot buffers with **separate lifetimes**. Draft
  preparation currently reuses shared slot mappings: consume target data before
  overwriting, then restore target slots for the next step, or split the buffers.
+ Draft IDs and full conditional logits; stock aux hidden states, projected
  draft context, Markov temporaries; preallocated sampler scratch. Preserve the
  previous draft-logits generation until verification is complete.
+ A host-allocated lease of target/draft KV blocks, including compressor/ring
  state, and immutable physical-block IDs for its horizon. A device kernel can
  gather/update table views, but cannot allocate unowned physical blocks.
+ Fixed-capacity device output records (generation, monotonic step ID, token
  count/IDs, raw accepted count, committed count, cursor, stop reason); pinned
  host staging records; completion/ack ownership. No replay may overwrite a
  record still being copied or consumed.

At active decode entry the target input is `[bonus, draft[0:k]]` at positions
`C .. C+k`. Before termination, `L = C+1`: the bonus is committed text but not
computed target KV yet. With `n` sampled tokens, normal commit gives
`C' = C+n`, `L' = L+n`, new bonus = `sampled[n-1]`. KV at and beyond `C'` is
speculative and not visible past the next step's true causal bounds; it must be
safely overwritten. This includes compressed/indexer state and SWA rings, not
just an integer counter. Reuse stock state layouts/metadata rather than porting
old-engine cache arithmetic.

### 3.3 Captured body

Capture by invoking capture-safe **bodies** with fixed metadata/scratch, not by
wrapping existing `run_fullgraph` calls or Python `execute_model/sample_tokens`.
Do not nest already captured graph replay and assume composition works. Warm up
all kernels/collectives and capture branches before timing.

1. Read lease/active state; select a valid live or dedicated scratch descriptor.
   Run target forward and its stock TP communication.
2. Gather logits rows, run target head, fixed request's processors, stock
   synthetic/block rejection/resample/count kernels. Every changing quantity
   comes from device memory; CPU NumPy request flags are frozen at capture.
3. Run a small device stop-and-commit kernel. Truncate the sampled prefix to
   actual allowed output, update history/penalties/cursors/bonus once, write
   an immutable output record. Preserve raw acceptance separately from
   stop-truncated committed length for histogram comparisons.
4. Consume target auxiliary states, project/normalize/copy draft context;
   prepare draft inputs on device, masking rejected context; rebuild draft
   metadata; precompute/store context KV; execute draft backbone and the
   fixed unrolled Markov sampling loop. Publish next draft IDs/logits only
   after rejection has finished reading the previous generation.
5. Prepare **next target** IDs, positions and exact lengths from the committed
   cursor; gather the leased block table; compute slots, compressed slots,
   SWA indices, indexer lengths/table expansion/schedule, compressor ring slots
   and Engram lookback. Constant offsets/idx mappings are initialized once,
   not recopied each replay. Use device-derived lengths with a lease-wide CPU
   upper bound for allocation/launch bounds. Never freeze position-dependent
   metadata at its capture-time contents.
6. Publish step completion and output-copy dependency. The next replay consumes
   these persistent inputs directly; no scheduler output or H2D is needed
   between leased steps.

Initial placement can retain separate unfused preparation kernels **inside**
the graph. Fusing them is optional and must not alter the acceptance contract.
Audit backend metadata update bodies independently of their Python builders:
stock FULL currently captures the model without the target builders. Static
shapes alone do not prove those builders are capturable.

### 3.4 Scheduler lease: what stays on the host

A worker-local loop alone is insufficient: the scheduler otherwise allocates,
evicts, publishes prefix blocks and consumes one output per step. Add an
explicit bounded decode lease interface between engine/scheduler and worker.

+ **Admission:** scheduler reserves a known number of steps `H`, physical KV
  capacity for the maximum cursor advance and target/draft lookahead, and `H`
  output records. It pins request generation, block ownership and sampling
  config. Bounds include draft query writes after an all-accepted target step,
  compressed caches and retained SWA/replay windows. Derive capacity per KV
  group's spec; do not treat every group as an ordinary full-attention page.
+ **Submission:** send one lease command to all TP ranks. Each rank queues the
  same bounded number of one-step graph replays on its ordered main stream,
  without waiting for sampled IDs/counts. Host enqueue cost can be overlapped
  by queueing ahead; its sufficiency is a measurement, not a guarantee.
+ **Readout:** after each step's device record is ready, a copy stream snapshots
  it into pinned storage. Use precreated events, immutable ring slots and
  completion events; append D2H as a captured side branch if validated, or
  queue event-wait/D2H work independently of next-step submission. The main
  stream must not wait for CPU consumption. One graph per compute step does
  not forbid an asynchronous D2H copy.
+ **Catch-up:** host output handling validates generation/step order, emits
  tokens and updates a lease-aware scheduler shadow of accepted/computed
  counts. Do **not** feed results to the stock speculative placeholder update
  a second time. Prefix-cache publication uses only committed valid KV;
  leased blocks cannot be evicted/freed while in-flight steps may access them.
+ **Renewal:** host may prepare the next block-table/control generation while
  the current lease runs. Publish through an inactive buffer and explicit
  event/epoch boundary; never race host writes against active graph reads.
  Initially drain at lease boundaries. A safe stall when host renewal lags is
  allowed; claiming no steady-state gaps requires proving overlap in Nsight.
+ **Cancellation/finish:** stop publishing output immediately when known to the
  consumer, signal cancellation at a safe control boundary, drain all ranks,
  reconcile committed state, then free/reuse blocks and ring slots. Request
  reuse always increments generation; stale copies cannot target a new request.
+ **Backpressure:** lease size is bounded by free output slots and KV budget.
  Exhaustion yields before issuing unreserved work. No device busy-wait for a
  host ACK; no host callback inside the graph. Slow clients may cause safe
  lease-boundary stalls, not memory overwrite.

This removes per-step scheduling from the dependency chain, not host admission,
allocator ownership, tokenization/detokenization, API streaming or cancellation.
A direct Python `for replay()` without this ownership protocol is not a serving
implementation.

### 3.5 Device stopping, bounds and TP agreement

Stop scanning is over the sampled prefix in output order, including the bonus:
first permitted EOS/stop ID or output/context limit wins with stock stop-reason
precedence (`sched/utils.py:98-119`). Request normalization and minimum-token
logits masking must match stock; do not reinterpret raw `ignore_eos`/`min_tokens`
flags independently. Device stopping truncates both output and state commit,
not just the D2H list. A stop in a draft suffix that was not accepted does not
stop the request. Max tokens zero/no remaining context is rejected/yielded at
entry. Near the context limit, either select a separately validated smaller
shape at a lease boundary or fall back to stock; never run six live rows past
legal model positions merely because later output is truncated.

Queued graphs can remain after EOS. For the first implementation, keep all TP
collectives and shapes identical on every queued replay, but route inactive
work to preallocated **private scratch** state/tables, with no live KV/history/
output mutation. `PAD_SLOT_ID` alone is not a sufficient claim: all attention,
compressor, history-gather and penalty kernels must support the inactive
contract and safe input indices. This may waste bounded work after stop but
must not emit more tokens or corrupt reusable cache. If that contract cannot
be established, drain/yield rather than enabling run-ahead. Conditional graph
execution is a later option and requires identical rank decisions/collective
ordering.

Retain stock TP logits math. For run-ahead, publish authoritative sampled IDs,
counts and stop state from an agreed TP owner using captured device
communication; similarly reconcile draft IDs/state where necessary. Every rank
must use the same cursor and active epoch. Test rank agreement; no CPU
broadcast/readback to decide continuation. A rank-local EOS branch must never
skip collectives that peers still execute.

String stop matching, tokenizer-dependent stop text, arbitrary CPU logits
processors and repetition detection are not magically GPU operations. The
initial eligibility gate falls back for them. Host-only trimming with continued
KV mutation is not exact device stop handling.

## 4. Old-engine reference: reuse invariants, not its sampler

Read-only reference commands:

```bash
git show ad508c6f:superinfer/mpk/adapters/mirage/dspark_launch.py
git show ad508c6f:superinfer/mpk/adapters/mirage/runtime/tasks/hopper/v41_dspark_hopper.cuh
```

`old:superinfer/mpk/adapters/mirage/dspark_launch.py:1-25` describes a persistent
per-rank verify/accept/propose loop and exact greedy-ID comparison with its own
non-spec decoder. `old:superinfer/mpk/adapters/mirage/runtime/tasks/hopper/v41_dspark_hopper.cuh:90-123`
computes the greedy accepted count, bonus and next draft position entirely on
device; `:127-145` assembles the Markov chain/draft IDs. Its confidence-cap code
at `:147-207` also documents why all ranks must publish the same live count.

Carry over: device-owned cursor/bonus, committed-prefix visibility, next-step
input generation, bounded output ownership and rank agreement. Do not carry
over old target kernels, cache layouts, greedy-only acceptance as probabilistic
block sampling, or old performance numbers. This vLLM work starts from stock
rejection and stock DSpark kernels, with CUDA-graph orchestration replacing
host dispatch rather than a new persistent model kernel.

## 5. Related work and non-duplication boundary

Open-PR checks on 2026-10-29 found no matching `cklxx/superinfer` spec-graph
PR, but did find substantive upstream work:

+ [vLLM #61869](https://github.com/vllm-project/vllm/pull/61869), stacked on
  #61868, adds a GB300 specialized DSpark executor, fused/sharded Markov
  sampling and a **post-forward graph** spanning sampling, request-state update
  and draft-input preparation. Its changed files include
  `vllm/v1/worker/gpu/post_forward_cudagraph.py`. This is not in the pinned base.
+ [vLLM #62958](https://github.com/vllm-project/vllm/pull/62958) adds a generic
  Hopper fused Markov walk, with an int8 W2 path and its own compatibility gates.
+ [vLLM #64364](https://github.com/vllm-project/vllm/pull/64364), a reference
  draft stacked on #63921/#61869, targets GB300 TP4 c1. Relevant work includes
  eliding unchanged step H2D tensors, hoisting step copies, removing unused
  draft gathers/MTP copies, forking draft metadata/context projection, and
  fused/sliced output copies. These overlap several graph-boundary costs
  identified here; evaluate those generic MRV2 changes before reimplementing
  them. Its specialized SM100 kernels, nightly runtime and performance results
  are not an H200 result for our pinned tree.

These descriptions are from the open PR bodies/file lists, not independently
verified performance results. Before deliverable 3, inspect their actual code
and reuse compatible work rather than proposing another post-forward graph or
Markov-only optimization. This document is a pinned-SM90 source trace and
**whole-step plus next-input, scheduler-leased run-ahead** design; that remaining
scope is distinct from the PR descriptions above. No upstream implementation PR
is proposed here. No issue number was supplied, so issue-specific duplicate
queries are not applicable; a future issue-linked PR must repeat those checks.

## 6. Implementation/validation gates

1. **Capture feasibility:** construct a c1 post-prefill runner harness using
   stock modules. Show target metadata refresh + target/head + rejection +
   draft prep/body + next inputs capture without host reads or graph breaks.
   Start TP1 on a small supported DSpark pair if one fits the local GPU;
   finding such a pair is deliverable 2, not established here. Local SM89 does
   not validate H200-specific backends.
2. **Observable correctness:** same prompt, checkpoint, request seed and
   settings as stock. Greedy block: exact generated IDs and stop reason.
   Synthetic: histogram of raw accepted lengths, committed-token counts and
   positions under identical RNG keys; do not compare to non-spec greedy IDs.
   Nongreedy block: seeded stock-path comparison where reproducible, plus
   distribution/model evaluation; require unchanged joint-ratio/resampling.
   Compare before measuring throughput.
3. **Boundary coverage with minimal existing-suite extensions:** forced first
   rejection/all accepted, changing acceptance across replays, EOS within the
   accepted prefix versus rejected suffix, max output in the middle of a step,
   context/physical-block/compression/SWA-ring boundaries, output backpressure,
   cancellation and generation reuse. Include TP agreement and poisoned
   rejected suffix/state to catch stale metadata. Tests should exercise public
   output/state behavior, not merely count calls to private helpers.
4. **Mutants:** stale next position, omitted metadata refresh, early draft-logits
   overwrite, commit six regardless of rejection, EOS without commit truncation,
   and premature ring-slot reuse must fail their corresponding black-box case.
5. **Serving integration:** lease-aware scheduler accounting and resource
   lifetimes pass before enabling run-ahead. Flag off must preserve stock paths.
   Unsupported requests fall back without changing semantics.
6. **H200 proof:** coordinator supplies the pinned image/node; require
   `bash superinfer/align/node_check.sh --overlay` with `ALIGN-NODE PASS` in the
   log. Collect Nsight Systems CUDA/API traces on all ranks and graph-node
   detail when needed. Verify one top-level graph launch per rank per step,
   no intervening CPU-dependent H2D/accept readback, and measure actual
   verify-to-next-verify gaps separately from intra-graph collective stalls.
   Report EOS tail work, output-copy lag and lease-boundary stalls as well.
   Run the pinned AgentX c1 workload; compare synthetic to synthetic baseline
   and real block to a separately measured stock block run, not to synthetic
   315.16 as though acceptance were equal.

Not verified here: capture feasibility, exact kernel-level launch counts,
small-model VRAM fit, inactive-backend safety, TP capture, full-step runtime,
model accuracy or speedup. No GPU was rented or used for this design.
