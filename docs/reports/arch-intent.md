# Arch-intent review: DeepInfer reuse, MPK-shaped engine, vLLM attachable, no overlap

Brief: `docs/brief-arch-intent.md`, including the owner's correction (MPK is a runtime *inside* vLLM) and
the latest constraint (the thin API stays; every "remove or widen the surface" item below is a **note,
not work**). This review is read-only. The only additions are `docs/prototypes/vllm_engine.py`, its CPU
test `docs/prototypes/test_vllm_engine.py`, and this report.

Tree: `main@1576e6b`. The fork base for DeepInfer is the import commit `d585e65`. vLLM was read at
`vllm-project/vllm@e4a5b5537344b103ed10de7764378ef09604ef3d` (main, 2026-10-25), sparse-fetched to
`/tmp/intent-vllm`. Every vLLM `file:line` below refers to that commit.

Gate: `scripts/gate.sh` exits **0** (`imported 60 modules`, `8 routes`,
`1089 passed, 184 skipped, 1 warning`). The branch started at `3e75828`, where five
`tests/server/bench/test_toxicity.py` tests failed on an `index_attn.py` anchor. The failure was
pre-existing and fixed on main by `be9a9b9`, so the branch was fast-forwarded to main before the
measurements were taken. The prototype passes: `.venv/bin/python -m pytest -q docs/prototypes` →
`5 passed`.

## 1. Verdicts

| # | Claim | Verdict | One line of evidence |
|---|---|---|---|
| 1 | DeepInfer is the reused substrate | **部分符合** | 17 of 218 `.py` files touched, +1029/−75 of 47,307 LOC (2.3%). `csrc/`, `deepinfer/engine/`, `sampling_params.py` and `structure_output/` are untouched (`git diff --stat d585e65 HEAD -- csrc deepinfer/engine …`). But DeepInfer now **imports superinfer** at `v4_modules/attn.py:205`, `index_attn.py:399,552,631` and `platform.py:240-241`. |
| 2 | The engine layer is shaped for MPK | **不符合** | The MPK device boundary is per-request and per-token: `step(request_id) -> _Step` at `superinfer/engine/mpk.py:50`, with `max_batch_size: int = 1` at `:26`. There is no buffer surface (`block_size=1` at `:83`; `kv_blocks_used=0, kv_blocks_total=0` at `:251`). |
| 3 | The layer above can drive vLLM | **部分符合** | The UNIFIED prototype passes `tests/server/engine_contract.py:check_engine` with vLLM absent. PREFILL/DECODE cannot be expressed: `DisaggSpec` (`types.py:70-78`) has no `kv_transfer_params` (vLLM: `vllm/v1/request.py:120`). Five more fields are lossy (§4). |
| 4 | No overlap | **不符合** | Two owners exist today. Prefix cache: `superinfer/cache/prefix_index.py` vs DeepInfer's scheduler at `csrc/engine/scheduler.hpp:373`. PD transport: `superinfer/disagg/transfer.py` vs `deepinfer/engine/llm_engine.py:801,821,848`, which the adapter overrides to refuse (`deepinfer_adapter.py:789-834`). |
| 5 | (correction) Is our serving layer redundant? | **是：61% 冗余** | 5,821 of 9,514 `superinfer/` LOC is a layer vLLM already provides. Another 1,558 is partial. 2,135 is our core (kernels + kernel bench). Table in §6. |
| 6 | (correction) Is MPK a runtime or a server-side engine? | **server-side engine** | `MPKEngine` implements the whole `Engine` request lifecycle (`mpk.py:157-252`) and is selected as `--engine mpk` (`server/launch.py:31,109`). This follows decision D-13: "MPK ships as an engine implementation behind the frozen `Engine` seam" (`docs/brief-common.md:37`). |

Smallest change that would make each claim true:

1. Remove the reverse imports. The five `superinfer.*` imports inside `deepinfer/` should resolve
   through the kernel table that already names those modules (`deepinfer/platform.py:240-241`), not
   through hard `from superinfer…` imports. Also update the stale D-19 row in `docs/okr.md:197`, which
   says 16 files, +577/−58; the real figure is 18 files, +2202/−75.
2. Give `_DeviceBackend` a batch step plus buffer ownership (§3). That boundary is private, so the
   `Engine` protocol does not change.
3. Add an opaque `kv_transfer_params` to `DisaggSpec`/`TokenDelta` and add `FinishReason.ERROR`. These are
   protocol changes, so under the owner's constraint they are **notes**.
4. Make the engine the only owner of prefix cache and PD transport. That means retiring
   `superinfer/cache/` and `superinfer/disagg/transfer.py` as owners, or else DeepInfer's.
5. and 6. Change the direction of the architecture (§7). Under the owner's constraint this is a **note**.

## 2. Claim 1: the number that decides it

`git diff --numstat d585e65 HEAD -- deepinfer` gives **18 files, +2202/−75**. That is 17 `.py` files
plus `kernels.toml` (+1173, data only).

| Class | Files | +/− | Which |
|---|---|---|---|
| Selector / precision plumbing (a constant or `is_gpu` replaced by a `PLATFORM.profile` lookup, plus the profile machinery) | **14** | **+496 / −51** | `platform.py` (+403/−1: `Profile`, `KernelSet`, `CacheFormat`, `KernelTable`), HF `config.py`, `loading.py`, `linear.py`, `mlp.py`, `attn.py`, `hc.py`, `engram.py`, `containers.py`, `deepseek.py`, `model_metadata_utils.py`, `cache_engine.py`, `input_metadata.py`, `dflash.py` |
| New compute paths (precision adapters that contain arithmetic) | **3** | **+533 / −24** | `weights.py` (FP4→FP8/BF16 dequant and requant at load), `attention_backend.py` (torch and FlashInfer sparse-MLA fallbacks), `index_attn.py` (non-MX FP8 indexer, candidate logits, Triton call sites) |
| Model logic (layer math, graph, scheduler, sampler) | **0** | 0 | `csrc/` and `deepinfer/{engine,sampling_params.py,structure_output}` have no diff |
| Data | 1 | +1173 | `kernels.toml` |

Two numbers make this a "reuse with precision adapters" by size. 14 of the 17 touched `.py` files are
plumbing, and no file changes model math or the engine loop. Three facts push it toward "a fork
drifting from upstream":

- **The allowlist leaked.** D-19 allowlists 8 files (`docs/brief-sm90.md:10-15`). 18 are touched,
  so 10 are outside it. `docs/reports/group-SM90.md:116-121` records those 10 in `CHANGE-REQUESTS.md`
  by topic, but the `docs/okr.md:197` summary is stale.
- **The dependency points backwards.** `deepinfer/model_executor/models/v4_modules/attn.py:205`,
  `index_attn.py:399,552,631` and `deepinfer/platform.py:240-241` import `superinfer.kernels.*`. You
  can no longer rebase upstream DeepInfer without carrying our package along. This is the single
  largest drift signal.
- **The adapter monkeypatches DeepInfer at runtime instead of editing it.**
  `deepinfer_adapter.py:548-559` replaces `V4AttentionBase.use_fused_norm_rope_attn_rope_cast` with a
  property, and `:621` swaps `llm_engine._spawn_worker`. This keeps the diff count low, but it is
  still a modification.

## 3. Claim 2: what MPK must refuse, and what it needs that does not exist

The `Engine` protocol (`superinfer/engine/base.py:18-54`) is backend-neutral: an async per-request
stream. It does not *forbid* a persistent kernel. The MPK shape fails one layer down, at the private
`_DeviceBackend` (`mpk.py:39-51`). There, `submit(request)`, `step(request_id) -> one token` and
`release(request_id)` form a per-request launcher. `generate()` drives one `step()` per token per
request (`mpk.py:190-191`), so N concurrent requests produce N independent step calls. A persistent
kernel runs one resident loop for the whole batch.

**Methods and inputs MPK must refuse:**

| Surface | Today | Why it must refuse |
|---|---|---|
| `generate` with `disagg` | refused, `mpk.py:158` | no KV export from a resident kernel |
| `generate` with `images` | refused, `mpk.py:164` | the vision encoder is not in the megakernel |
| `generate` with `structured_output` | refused, `mpk.py:166` | the grammar bitmask has to be applied inside the compiled sampler |
| `generate` with `speculation.draft_tokens > 0` | refused, `mpk.py:170` | the draft model is not compiled in |
| `generate` with sampling knobs outside the compiled sampler (e.g. `top_k`, `top_p`, `seed`, `top_logprobs > k`) | **accepted and forwarded** (`mpk.py:42`: "submit consumes the complete sampling spec") | compiled-in sampling fixes the modes at build time; today the refusal is left to a backend that does not exist |
| `flush_cache` | returns 0, `mpk.py:242` | correct: MPK owns no prefix cache |

**What MPK needs that does not exist:**

1. A **batch step**: one call advances every resident request and returns a token per request,
   replacing `step(request_id)`.
2. A **persistent launch and request queue**: `launch()` once at `start()`, then
   `enqueue(request)` / `retire(request_id)` into the running kernel. Today `start()` (`mpk.py:95-112`)
   only constructs the backend.
3. **Backend buffer ownership**: KV/page allocation and a block table the kernel reads. Nothing exists:
   `block_size=1` (`:83`), zero KV in `load()` (`:251`), and the docstring says "no prefix retention
   or block allocator is exposed" (`:43-44`).
4. A **capability declaration** for the compiled sampling modes and `max_batch_size`, so the server
   can reject a request before submitting it. `EngineInfo` (`types.py:134-146`) has no such field.
   Adding one would widen the protocol, so it is a note.
5. A real backend: `_create_backend` raises unconditionally (`mpk.py:54-61`).

Under the corrected intent, items 1–3 are exactly what vLLM's worker boundary already defines (§8).

## 4. Claim 3: the prototype result

`docs/prototypes/vllm_engine.py` implements `Engine` over `vllm.v1.engine.async_llm.AsyncLLM`. vLLM is
imported only inside `start()`, unless a namespace is injected.

- **Imports cleanly against the protocol.** `importlib.util.find_spec("vllm") is None` in `.venv`.
  `isinstance(VLLMEngine(...), Engine)` holds, and `mypy` finds no issues, including the assignment
  `e: Engine = VLLMEngine(...)`
  (`MYPYPATH=.:docs/prototypes uvx mypy --follow-imports=silent --ignore-missing-imports`).
- **Accepted by `check_engine`** (`tests/server/engine_contract.py`) for UNIFIED, against a fake vLLM
  that mirrors the `AsyncLLM` behaviour listed in the test's docstring. To check that the test bites,
  five mutations were applied one at a time. Removing the duplicate-id check, the PROMPT_TOO_LONG
  pre-check, abort forwarding, the disagg refusal, or the load clamp **each makes the contract fail**.
- **Mapping used.** Prompts go in as `{"prompt_token_ids": …}`, with
  `RequestOutputKind.DELTA` and `detokenize=False` (`vllm/sampling_params.py:208,378,386`), so text
  stays in our server. `logprobs=k` returns the sampled token plus the top k, delta-sliced
  (`vllm/v1/engine/output_processor.py:491-498`). `top_k=-1` maps to 0 (`sampling_params.py:680`).
  Structured output maps to `StructuredOutputsParams(json|regex|grammar)` (`:102-107`). `abort` maps
  to `AsyncLLM.abort` → final `"abort"` output (`async_llm.py:948`, `output_processor.py:637-646`).
  Closing the stream lets vLLM abort the request itself (`async_llm.py:805-809`).

**Exact missing surface.** One is blocking; the rest are lossy:

| Id | Missing / lossy | vLLM side | Effect |
|---|---|---|---|
| **GAP(PD)** — blocking | `DisaggSpec` and `TokenDelta` have no `kv_transfer_params` | the decode request needs the prefill's `RequestOutput.kv_transfer_params` (`vllm/outputs.py:208`), read from `SamplingParams.extra_args` (`vllm/v1/request.py:120`) | PREFILL/DECODE cannot be built; the prototype raises `NotImplementedError` (tested). `(room, endpoint)` is minted *before* prefill runs; vLLM's handle exists only *after* it. |
| GAP(FINISH) | `FinishReason` has no `ERROR` or `REPETITION` | `vllm/v1/engine/__init__.py:49-67` | the prototype raises instead of returning a terminal delta |
| GAP(FLUSH) | `flush_cache() -> int` blocks freed | `reset_prefix_cache() -> bool` (`async_llm.py:1188-1193`) | the count is always 0 |
| GAP(LOAD) | `load()` is a synchronous, fresh snapshot | `SchedulerStats` is pushed per step to stat loggers (`vllm/v1/metrics/loggers.py:54-72`, `stats.py:223-238`) | stale; the prototype clamps it to its own in-flight set |
| GAP(SPEC) | `TokenDelta.drafted/accepted_tokens` are per step | `spec_decode_metrics` only on the terminal output and only behind a flag (`output_processor.py:527`, `stats.py:350-379`) | totals land on the last delta |
| GAP(TP) | `ParallelLayout` has no TP/PP axis (`types.py:125-131`) | `tensor_parallel_size`, `pipeline_parallel_size` (`vllm/config/parallel.py:140-142`) | dropped from `EngineInfo` |

The adapter, not vLLM, has to enforce three contract rules:
- vLLM accepts duplicate external ids (`output_processor.py:627`).
- vLLM rejects `len(prompt) >= max_model_len` with `VLLMValidationError`, which is not a `ValueError`
  (`input_processor.py:574-595`, `vllm/exceptions.py:20,28`).
- `abort` returns `None`, not a bool.

Under the owner's constraint, fixing GAP(PD) and GAP(FINISH) is a note: it needs two optional fields
and one enum value.

## 5. Claim 4: overlap table

"Today" means DeepInfer or MPK behind our server. "With vLLM attached" means vLLM as one `Engine` behind
our server, the claim-3 shape. ⚠ marks a row with two owners.

| Responsibility | Today | With vLLM attached | Two owners? | Resolve by |
|---|---|---|---|---|
| Tokenization | ours, `managers/tokenizer_manager.py`, tokenizer from `deepinfer_adapter.py:504-512`. DeepInfer loads a second instance for grammar (`deepinfer/engine/llm_engine.py:200`) | ours, plus vLLM's renderer, which needs its own tokenizer for xgrammar and its detokenizer (`vllm/v1/engine/detokenizer.py:31`) | ⚠ two instances, one encoder | discipline (same files, same vocab) |
| Chat templating | ours, `models/chat.py` | ours; vLLM's `vllm/renderers/deepseek_v4.py:101` (`DeepseekV41Renderer`) sits unused behind token-id input | no (unused) | — |
| Scheduling | DeepInfer, `llm_engine.py:267` / `csrc/engine/scheduler.hpp`. MPK: per-request admission at `mpk.py:180` | vLLM `Scheduler` (`vllm/v1/core/sched/scheduler.py:85`) | no | — |
| DP rank balancing | ours, `balance/policy.py:19` via `deepinfer_adapter.py:248-257` | vLLM `DPCoordinator` (`vllm/v1/engine/coordinator.py:23`) plus `generate(data_parallel_rank=)` (`async_llm.py:740`) | ⚠ | **contract**: the engine owns intra-instance DP |
| KV block ownership | DeepInfer native (`_worker_load`, `deepinfer_adapter.py:656-661`) | vLLM `KVCacheManager` (`vllm/v1/core/kv_cache_manager.py:131`) | no | **contract** (already) |
| Sampling / argmax | DeepInfer `Sampler` (`deepinfer/model_executor/layers/sampler.py:59`); MPK backend (`mpk.py:42`) | vLLM `Sampler` (`vllm/v1/sample/sampler.py:78`) | no. Stop-token/budget logic is repeated in `MPKEngine` (`mpk.py:176,203`) only because its backend does not own it | **contract** |
| Structured output | DeepInfer xgrammar (`deepinfer/structure_output/compiler.py:6`); MPK refuses | vLLM `StructuredOutputManager` (`vllm/v1/structured_output/__init__.py:49`) | no | **contract** |
| Prefix cache | ⚠ ours `cache/prefix_index.py` (disabled, `deepinfer_adapter.py:607-611`) **and** DeepInfer's scheduler (`scheduler.hpp:373`) | ⚠ ours **and** vLLM's (`kv_cache_manager.py:139`) | ⚠ yes, both cases | **contract**: the engine that owns the blocks owns the cache; `PrefixIndex` cannot own it |
| PD transport | ⚠ ours `disagg/transfer.py` + `orchestrate.py` **and** DeepInfer native (`llm_engine.py:801-848`, overridden to refuse) | ⚠ ours **and** vLLM `KVConnectorBase_V1` (`vllm/distributed/kv_transfer/kv_connector/v1/base.py:181`) | ⚠ yes, both cases | **contract**: the engine owns the transport; the protocol carries an opaque handle (GAP(PD)) |
| Stop strings / detokenization | ours, `tokenizer_manager.py` | ours (`detokenize=False` in the prototype) | no | — |
| Metrics | ours `observability/` (seam timings) and DeepInfer `deepinfer/engine/stats_logger.py` | ours and vLLM `vllm/v1/metrics/loggers.py` | ⚠ two layers | discipline (different granularity) |

There are two-owner rows today: **prefix cache, PD transport**, and duplicate tokenizer and metrics
instances. Attaching vLLM adds **DP balancing**. Four of the flagged rows must be settled by contract
(the engine owns it): prefix cache, PD transport, DP balancing, and KV/sampling/grammar, which stay
engine-owned. Tokenizer instances and metrics can be left to discipline.

## 6. Verdict 5: what vLLM already provides, LOC per package

`superinfer/` is **9,514 LOC** today. The owner's 8,761 predates `superinfer/kernels/fused/`
(+753, `f35577a`). The count is per file, from `git ls-files superinfer | grep .py$`.

| Package | LOC | Redundant (vLLM provides) | Partial | Keep (our core) | vLLM equivalent |
|---|---|---|---|---|---|
| `server/` | 2127 | 1553 (`app`, `protocol`, `launch`, `args`, `__main__`) | 574 (`dryrun.py`: precision and kernel-role preflight) | 0 | `vllm/entrypoints/openai/api_server.py:3-12` → `launchers.build_app`; `chat_completion/serving.py:123` |
| `managers/` | 334 | 334 | | | `output_processor.py`, `detokenizer.py:31`, renderers |
| `models/` | 1536 | 804 (`chat`, `parsers`, `tokenizer`) | 732 (`registry` 131; `ports/` 601, DeepInfer model ports) | 0 | `vllm/renderers/deepseek_v4.py:101`, reasoning/tool parsers (`chat_completion/serving.py:136`), `ModelRegistry` (`model_executor/models/registry.py:99,1171`) |
| `engine/` | 1660 | 1408 (`base`, `types`, `stub`, `ipc`, `deepinfer_adapter`) | 252 (`mpk.py`, wrong shape, §7) | 0 | `AsyncLLM` / `EngineCore` / `core_client.py` |
| `router/` | 377 | 377 | | | DP coordinator (`coordinator.py:23`); cross-instance PD routing is vLLM's separate router project (not read) |
| `balance/` | 86 | 86 | | | `coordinator.py:23` |
| `disagg/` | 560 | 560 | | | `KVConnectorBase_V1` (`kv_connector/v1/base.py:181`) |
| `cache/` | 160 | 160 | | | `KVCacheManager` prefix caching (`kv_cache_manager.py:131,139`) |
| `observability/` | 260 | 260 | | | `vllm/v1/metrics/loggers.py:54` |
| `bench/` | 998 | 279 (`serve.py`) | | 719 (`kernels.py`, `shapes.py`, CLI) | `vllm bench serve` |
| `kernels/` | 1409 | | | 1409 (`indexer/`, `fused/`, `probe`, `table`, `render`) | none; this is the decode-kernel work |
| `__init__` files | 7 | | | 7 | |
| **Total** | **9514** | **5821 (61.2%)** | **1558 (16.4%)** | **2135 (22.4%)** | |

Stated plainly: if vLLM serves, **about 5,800 LOC of `superinfer/` would be deleted**. That is 61% of
today's tree, or 66% of the 8,761 the owner quoted. Up to another 1,558 would be rewritten. What
survives is `kernels/` plus the kernel bench, 2,135 LOC, which is the decode-kernel work the owner calls
the core. Per the owner's constraint, this is a **note**: the thin API stays.

## 7. Verdict 6: MPK's shape

**The shape it has: a server-side engine.** `MPKEngine` owns these:
- request admission (`mpk.py:180`, `OUT_OF_RESOURCES` at batch 1)
- duplicate-id policing (`:160`)
- prompt-length and budget arithmetic (`:173-178`)
- stop-token and EOS detection (`:203`)
- abort and release choreography (`:132-155, 232-240`)
- health and load (`:244-252`)

It is launched as a peer of DeepInfer by `--engine mpk` (`server/launch.py:31,109-128`; one device,
UNIFIED only). vLLM's engine core and scheduler already own every one of those responsibilities. Its
device boundary (`:39-51`) never sees a batch, a block table or a buffer. D-13 chose this shape on
purpose (`docs/brief-common.md:37`, `docs/kernels.md:154-159`).

**The shape it should take: a runtime behind vLLM's worker boundary.** MPK would own the decode step
for the batch vLLM schedules: one persistent-kernel iteration per `execute_model(SchedulerOutput)`. It
would read vLLM's block tables, write into vLLM-allocated KV, and hand sampled tokens back as
`ModelRunnerOutput`. It would own no request lifecycle at all. The useful part of `mpk.py` that carries
over is the `_Step` payload (`mpk.py:32-36`, token / eos / logprob / top_logprobs), which is one row of
`ModelRunnerOutput`.

## 8. Integration surface MPK must provide inside vLLM

| Surface | vLLM `file:line` | What MPK must provide | Anything in our tree that could serve as it? |
|---|---|---|---|
| Worker entry | `ParallelConfig.worker_cls` `vllm/config/parallel.py:306` (default set at `vllm/platforms/cuda.py:330-331`); `WorkerBase` `vllm/v1/worker/worker_base.py:44`: `init_device` :135, `load_model` :170, `get_kv_cache_spec` :103, `compile_or_warm_up_model` :116, `execute_model` :174, `sample_tokens` :185; `Worker.determine_available_memory` `gpu_worker.py:641`, `initialize_from_config` :860. Out-of-tree hook: plugin groups `vllm.general_plugins` / `vllm.platform_plugins` (`vllm/plugins/__init__.py:18,23`) | a `Worker` subclass, selected through `worker_cls`, that compiles and launches the persistent kernel in `compile_or_warm_up_model` | **No.** `mpk._DeviceBackend` (`mpk.py:39-51`) is per-request. `models/ports/worker.py:20` (`register_models`) registers models into DeepInfer, not vLLM. |
| Model-runner step input | `SchedulerOutput` `vllm/v1/core/sched/output.py:232`: `scheduled_new_reqs` :236 (`NewRequestData.block_ids` :47), `scheduled_cached_reqs` :240, `num_scheduled_tokens` :244, `finished_req_ids` :260; reference runner `GPUModelRunner.execute_model` `vllm/v1/worker/gpu_model_runner.py:3906` | turn each step's new, cached and finished deltas into the persistent kernel's request-queue updates (enqueue, advance, retire) | **No.** Nothing consumes a batch delta. |
| Attention backend | `AttentionBackend` `vllm/v1/attention/backend.py:59` (`get_name` :83, `get_impl_cls` :88, `get_builder_cls` :93); `AttentionMetadataBuilder.build` :592/:686; `AttentionImpl.forward` :890/:917; `register_backend(AttentionBackendEnum.CUSTOM)` `vllm/v1/attention/backends/registry.py:348` (CUSTOM :166) | for decode, attention lives inside the megakernel; a backend is still needed so vLLM sizes and lays out KV, and for any prefill path MPK does not cover | **Partly: kernels yes, classes no.** `superinfer/kernels/indexer/paged_decode.py:99` (`triton_paged_mqa_logits`, block-table driven), `kernels/fused/topk.py:194` (`topk_remap` over `block_tables`), and `deepinfer/.../attention_backend.py:87,194` (`torch_sparse_decode`, `flashinfer_sparse_decode`) are pure functions over page tables and can become `AttentionImpl.forward` bodies. |
| KV cache interface | `KVCacheSpec` `vllm/v1/kv_cache_interface.py:187`, `MLAAttentionSpec` :714, `KVCacheTensor` :1455, `KVCacheGroupSpec` :1485; `Worker.get_kv_cache_spec` `gpu_worker.py:844`; `GPUModelRunner.initialize_kv_cache` `gpu_model_runner.py:6990` | declare per-layer page specs, including the DSA index cache, then accept vLLM-allocated tensors; vLLM's `KVCacheManager` owns the blocks | **Partly.** `deepinfer/platform.py:103-107` (`CacheFormat.index_cache_bytes`) gives the per-token bytes a custom spec needs. `superinfer/cache/prefix_index.py` must **not** serve (vLLM owns prefix reuse). |
| Sampling hand-off | `execute_model` → `None` then `sample_tokens(GrammarOutput)` (`worker_base.py:174-189`; `GrammarOutput.grammar_bitmask` `output.py:335-339`); `ModelRunnerOutput` `vllm/v1/outputs.py:267` (`req_ids`, `req_id_to_index`, `sampled_token_ids`, `logprobs`) | return the batch's compiled-in sampled tokens and logprobs; either apply the grammar bitmask in-kernel or report structured output as unsupported | **Partly.** `mpk._Step` (`mpk.py:32-36`) is one row of `ModelRunnerOutput`; there is no batch form. |
| (optional) Model registration | `ModelRegistry.register_model` `vllm/model_executor/models/registry.py:1171`; vLLM already registers `DeepseekV4ForCausalLM` (:99) | only if MPK presents itself as a model rather than a worker | `models/ports/*` targets DeepInfer's loader, not vLLM's |

## 9. What would make the owner's sentence exactly true, and how far we are

The sentence was 「复用 deepinfer，重构成 mpk 专用的引擎，上层也能接 vllm，没有任何 overlap」, as
corrected to "MPK is an execution runtime inside vLLM". For it to be exactly true, all of these must hold:

- vLLM serves: its API, scheduler, KV manager and tokenizer.
- MPK lives behind `worker_cls`, implementing the 5 surfaces in §8.
- What DeepInfer contributes is its kernels and precision adapters, consumed by MPK or a vLLM
  attention backend. It does not contribute its engine loop.
- Each responsibility in §5 has exactly one owner.

Today, in counts:
- **0 of the 5** vLLM integration surfaces are implemented. 3 have reusable kernel or payload pieces:
  attention kernels, `CacheFormat`, `_Step`.
- **5,821 LOC (61%)** of `superinfer/` duplicates vLLM serving, and another **1,558** is in the wrong
  shape.
- **2 two-owner rows** exist now (prefix cache, PD transport); attaching vLLM would add a third
  (DP balancing).
- **1** blocking protocol gap (PD) and **5** lossy ones, if vLLM were instead attached *below* our
  server as the code is built today.
- DeepInfer reuse is real by size: **14 of 17** touched files are plumbing, with **0** model-logic
  edits. The dependency direction is broken in **5** imports.

The kernel work, **2,135 LOC**, is the part that already fits the intended shape. Everything above it
was built for the opposite direction, by decision D-13. Per the owner's latest constraint, the thin
API stays as it is and these counts are recorded as notes, not work.
