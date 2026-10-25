# Interface census and freeze

Source baseline: `e37b28f`. This inventory includes every non-private package under
`superinfer/`, the top-level `lab/` Experiment package, and the native engine boundary
consumed by them. An import-free AST scan includes optional Triton definitions even
when no device libraries are installed. Counts below are qualified **source contracts**,
not a count of routes or Python runtime `dir()` attributes.

A symbol is a locally defined public function, class, constant/type alias, explicit
import alias, or package re-export. Public class methods/properties (including useful
protocol dunders) count separately. Constructors, dataclass/Pydantic fields, enum
members, defaults, class decorators, public instance attribute names and local base
contracts belong to the class signature rather than separate rows. Factory-local
classes are recorded with `<locals>` because they are returned as worker contracts.
Private implementation modules and ordinary dependency imports are not exports;
inherited third-party library methods are not owned interfaces. Native selections
include `.pyi` bindings, lazy `PLATFORM`, source-loaded indexer helpers, type/base
closure and explicitly consumed private hooks, rather than all of DeepInfer.
`native_sources`, `native_imports` and `source_loaders` in the YAML make this boundary
reviewable; the private source-loader selection tuple and source path are pinned as
metadata, outside the public-symbol counts. Explicit `__all__` lists are pinned too.

**Keep** is the approved target seam. **Merge** has an existing destination. **Hide**
remains implemented but should become private. **Delete** is zero-caller scaffolding
verified with repository-wide source searches. No cleanup is implemented this round.
The YAML keeps the target in `keep` and the exact current migration inventory in
`debt`; both are signature checked, so existing debt cannot grow new members. This
reconciles a passing current-tree freeze with the instruction not to delete code.
Retiring debt requires removing its declaration in the same reviewed change.

The guard fails on an undeclared source contract, changed signature/schema, vanished
contract, or changed native import set. Its finite native source selection and import
ledger do not infer new reflective/monkeypatched APIs, runtime decorator behavior,
C++ implementation ABI or GPU correctness; those require the existing behavior tests
and review. This is a source interface freeze, not proof that current dependencies
already satisfy the six-noun model. A new interface must delete at least two existing
ones or it is refused; manifest changes require review against the previous revision.
The test validates the committed snapshot, not the human approval of a changed snapshot.

## Counts by owning package

Nested packages count their own declarations; parent totals are not recursive.
Package re-exports intentionally count separately because another import path is an
additional surface. A zero means the package exports no owned source declarations.

| Package | Public contracts | Keep | Merge | Hide | Delete |
| --- | ---: | ---: | ---: | ---: | ---: |
| `deepinfer` | 48 | 48 | 0 | 0 | 0 |
| `deepinfer._C` | 74 | 74 | 0 | 0 | 0 |
| `deepinfer.engine` | 32 | 32 | 0 | 0 | 0 |
| `deepinfer.hugging_face` | 2 | 2 | 0 | 0 | 0 |
| `deepinfer.model_executor.layers` | 1 | 1 | 0 | 0 | 0 |
| `deepinfer.model_executor.models` | 3 | 3 | 0 | 0 | 0 |
| `deepinfer.model_executor.models.v4_modules` | 4 | 4 | 0 | 0 | 0 |
| `deepinfer.model_executor.parallel_utils` | 13 | 13 | 0 | 0 | 0 |
| `deepinfer.worker` | 20 | 20 | 0 | 0 | 0 |
| `lab` | 115 | 23 | 0 | 91 | 1 |
| `superinfer` | 0 | 0 | 0 | 0 | 0 |
| `superinfer.balance` | 14 | 6 | 0 | 8 | 0 |
| `superinfer.bench` | 70 | 4 | 0 | 66 | 0 |
| `superinfer.cache` | 9 | 9 | 0 | 0 | 0 |
| `superinfer.disagg` | 22 | 13 | 0 | 9 | 0 |
| `superinfer.engine` | 83 | 25 | 0 | 56 | 2 |
| `superinfer.kernels` | 12 | 10 | 0 | 2 | 0 |
| `superinfer.kernels.indexer` | 21 | 2 | 0 | 19 | 0 |
| `superinfer.kernels.fused` | 34 | 0 | 0 | 34 | 0 |
| `superinfer.managers` | 14 | 14 | 0 | 0 | 0 |
| `superinfer.models` | 57 | 26 | 0 | 31 | 0 |
| `superinfer.models.ports` | 49 | 34 | 3 | 12 | 0 |
| `superinfer.observability` | 22 | 0 | 0 | 22 | 0 |
| `superinfer.router` | 20 | 0 | 0 | 20 | 0 |
| `superinfer.server` | 97 | 67 | 0 | 29 | 1 |
| **TOTAL** | **836** | **430** | **3** | **399** | **4** |

**Totals: 836 source contracts; keep 430, merge 3, hide 399, delete 4.**

## Verdict per symbol

Exact signatures, one-line semantics and invariants are frozen in
[interface-surface.yaml](interface-surface.yaml). Each row below is one counted symbol;
implementation members are not exempted by a broad class/package allowlist.

### `deepinfer`

| Symbol | Verdict | Reason |
| --- | --- | --- |
| `deepinfer.PLATFORM` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.config.CacheConfig` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.config.ModelConfig` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.config.ModelConfig.get_vocab_size` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.config.ParallelConfig` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.config.SchedulerConfig` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.platform.CacheFormat` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.platform.CacheFormat.index_cache_bytes` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.platform.KernelOption` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.platform.KernelSet` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.platform.KernelSet.__getitem__` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.platform.KernelSet.names` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.platform.KernelSet.options` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.platform.KernelSet.reason` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.platform.KernelSet.select` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.platform.KernelTable` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.platform.MissingCapability` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.platform.NATIVE_FAMILY` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.platform.Platform` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.platform.Platform.gemm_sf_type` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.platform.Platform.get_distributed_options` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.platform.Platform.is_gpu` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.platform.Platform.is_npu` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.platform.Platform.pin_host_memory` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.platform.Platform.profile` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.platform.Platform.resolve_checkpoint` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.platform.Platform.unpin_host_memory` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.platform.PlatformEnum` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.platform.PlatformFacts` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.platform.PlatformFacts.has` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.platform.PlatformGPU` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.platform.PlatformGPU.get_distributed_options` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.platform.PlatformGPU.pin_host_memory` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.platform.PlatformGPU.unpin_host_memory` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.platform.Precision` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.platform.Precision.mma` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.platform.Profile` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.platform._KernelFamily` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.platform._KernelRole` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.platform._KernelSpec` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.platform.build_profile` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.platform.detect_capabilities` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.platform.load_kernel_table` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.platform.platform_facts` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.platform.resolve_cache` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.platform.resolve_kernels` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.platform.resolve_precision` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.sampling_params.SamplingParams` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |

### `deepinfer._C`

| Symbol | Verdict | Reason |
| --- | --- | --- |
| `deepinfer._C.engine.RequestOutput` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.RequestOutput.accept_tok` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.RequestOutput.clone` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.RequestOutput.confidence_score` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.RequestOutput.draft_tok` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.RequestOutput.finish_reason` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.RequestOutput.finished` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.RequestOutput.get_accept_tok` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.RequestOutput.get_confidence_score` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.RequestOutput.get_draft_tok` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.RequestOutput.get_finish_reason` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.RequestOutput.get_finished` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.RequestOutput.get_nextn_logprobs` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.RequestOutput.get_num_output_tokens` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.RequestOutput.get_prompt_len` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.RequestOutput.get_prompt_logprobs` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.RequestOutput.get_request_id` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.RequestOutput.get_sum_smaller_probs` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.RequestOutput.get_token_id` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.RequestOutput.get_token_logprobs` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.RequestOutput.get_top_logprobs` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.RequestOutput.get_top_token_ids` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.RequestOutput.max_num_batched_tokens` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.RequestOutput.nextn_logprobs` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.RequestOutput.num_output_tokens` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.RequestOutput.prompt_len` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.RequestOutput.prompt_logprobs` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.RequestOutput.request_id` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.RequestOutput.sum_smaller_probs` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.RequestOutput.token_id` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.RequestOutput.token_logprobs` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.RequestOutput.top_logprobs` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.RequestOutput.top_token_ids` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.Scheduler` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.Scheduler.abort_sequence` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.Scheduler.add_sequence` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.Scheduler.decode_perf_curve` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.Scheduler.decode_step` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.Scheduler.fork_seq` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.Scheduler.free_seq` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.Scheduler.get_num_aborted_seqs` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.Scheduler.get_num_free_gpu_blocks` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.Scheduler.get_num_preempted_seqs` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.Scheduler.get_num_unfinished_seqs` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.Scheduler.get_sum_prompt_len_chunked` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.Scheduler.get_sum_prompt_len_running` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.Scheduler.get_sum_prompt_len_waiting` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.Scheduler.has_unfinished_seqs` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.Scheduler.process_outputs` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.Scheduler.running` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.Scheduler.schedule` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.Scheduler.set_schedulable` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.Scheduler.try_allocate_seq` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.Scheduler.update_mtp_runtime` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.Scheduler.waiting` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.Sequence` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.Sequence.arrival_time` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.Sequence.block_size` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.Sequence.cached_hit_tokens` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.Sequence.chunk_checkpoints` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.Sequence.chunked_rest_len` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.Sequence.get_len` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.Sequence.get_prompt_len` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.Sequence.last_accepted_token` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.Sequence.last_copy_state_token_idx` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.Sequence.last_next_n_token` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.Sequence.last_output_token` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.Sequence.num_cached_tokens` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.Sequence.old_cached_tokens` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.Sequence.sampling_params` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.Sequence.seq_id` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.Sequence.so_status` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.Sequence.state_id` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer._C.engine.Sequence.swa_valid_start` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |

### `deepinfer.engine`

| Symbol | Verdict | Reason |
| --- | --- | --- |
| `deepinfer.engine.arg_utils.EngineArgs` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.engine.arg_utils.EngineArgs.create_engine_configs` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.engine.engine_type.EngineType` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.engine.engine_type.EngineType.default_zero_overhead_scheduling` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.engine.llm_engine.LLMEngine` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.engine.llm_engine.LLMEngine.abort_request` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.engine.llm_engine.LLMEngine.add_request` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.engine.llm_engine.LLMEngine.build_extra_metrics_log` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.engine.llm_engine.LLMEngine.close` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.engine.llm_engine.LLMEngine.do_copy_state` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.engine.llm_engine.LLMEngine.do_save_kvcache` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.engine.llm_engine.LLMEngine.finalize_seq` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.engine.llm_engine.LLMEngine.flush_inflight_reqs` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.engine.llm_engine.LLMEngine.from_engine_args` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.engine.llm_engine.LLMEngine.get_nextn_pad_token_ids` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.engine.llm_engine.LLMEngine.get_num_pendings` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.engine.llm_engine.LLMEngine.get_num_unfinished_requests` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.engine.llm_engine.LLMEngine.has_unfinished_requests` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.engine.llm_engine.LLMEngine.init_pd_split` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.engine.llm_engine.LLMEngine.pe_do_save_kvcache` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.engine.llm_engine.LLMEngine.pe_prepare_save_kvcache` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.engine.llm_engine.LLMEngine.post_process` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.engine.llm_engine.LLMEngine.post_process_model_outputs` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.engine.llm_engine.LLMEngine.post_schedule` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.engine.llm_engine.LLMEngine.pre_sampler_sync` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.engine.llm_engine.LLMEngine.process_output` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.engine.llm_engine.LLMEngine.send_processed_prompts` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.engine.llm_engine.LLMEngine.should_copy_state` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.engine.llm_engine.LLMEngine.so_builder_has_pending` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.engine.llm_engine.LLMEngine.so_matcher_builder` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.engine.llm_engine.LLMEngine.step` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.engine.llm_engine._spawn_worker` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |

### `deepinfer.hugging_face`

| Symbol | Verdict | Reason |
| --- | --- | --- |
| `deepinfer.hugging_face.tokenizer.get_hf_tokenizer` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.hugging_face.weights.quantize_sm90_weight` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |

### `deepinfer.model_executor.layers`

| Symbol | Verdict | Reason |
| --- | --- | --- |
| `deepinfer.model_executor.layers.attention_backend.decode_mla_mqa_sparse` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |

### `deepinfer.model_executor.models`

| Symbol | Verdict | Reason |
| --- | --- | --- |
| `deepinfer.model_executor.models.ModelRegistry` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.model_executor.models.ModelRegistry.get_supported_archs` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.model_executor.models.ModelRegistry.load_model_cls` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |

### `deepinfer.model_executor.models.v4_modules`

| Symbol | Verdict | Reason |
| --- | --- | --- |
| `deepinfer.model_executor.models.v4_modules.attn.V4AttentionBase` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.model_executor.models.v4_modules.index_attn._torch_candidate_mqa_chunk` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.model_executor.models.v4_modules.index_attn.candidate_token_indices` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.model_executor.models.v4_modules.index_attn.torch_candidate_mqa_logits` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |

### `deepinfer.model_executor.parallel_utils`

| Symbol | Verdict | Reason |
| --- | --- | --- |
| `deepinfer.model_executor.parallel_utils.parallel_state.PG` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.model_executor.parallel_utils.parallel_state.ParallelProcessGroup` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.model_executor.parallel_utils.parallel_state.ParallelProcessGroup.cleanup_shm_broadcast` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.model_executor.parallel_utils.parallel_state.ParallelProcessGroup.context_parallel_group` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.model_executor.parallel_utils.parallel_state.ParallelProcessGroup.cpu_data_parallel_group` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.model_executor.parallel_utils.parallel_state.ParallelProcessGroup.create_process_groups` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.model_executor.parallel_utils.parallel_state.ParallelProcessGroup.data_parallel_group` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.model_executor.parallel_utils.parallel_state.ParallelProcessGroup.engram_parallel_group` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.model_executor.parallel_utils.parallel_state.ParallelProcessGroup.expert_parallel_group` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.model_executor.parallel_utils.parallel_state.ParallelProcessGroup.get_rank` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.model_executor.parallel_utils.parallel_state.ParallelProcessGroup.init_device_groups` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.model_executor.parallel_utils.parallel_state.ParallelProcessGroup.is_within_nvl_domain` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.model_executor.parallel_utils.parallel_state.ParallelProcessGroup.world_group` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |

### `deepinfer.worker`

| Symbol | Verdict | Reason |
| --- | --- | --- |
| `deepinfer.worker.base.WorkerBase` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.worker.base.WorkerBase.clone_and_zero_states_and_blocks_on_default_stream` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.worker.base.WorkerBase.gpu_id` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.worker.base.WorkerBase.init_cache_engine` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.worker.base.WorkerBase.init_dist` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.worker.base.WorkerBase.init_engram` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.worker.base.WorkerBase.init_model` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.worker.base.WorkerBase.load_model` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.worker.base.WorkerBase.maybe_gc_collect` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.worker.base.WorkerBase.profile_num_available_blocks` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.worker.base.WorkerBase.run_workers` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.worker.base.WorkerBase.set_random_seed_with_rank` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.worker.base.WorkerBase.start_slave_worker_loop` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.worker.base.WorkerBase.stop` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.worker.base.WorkerBase.warm_up_model` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.worker.runtime_config.expose_all_gpus_to_cuda_driver` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.worker.worker.EngineCallbacks` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.worker.worker.Worker` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.worker.worker.Worker.execute_model_step` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |
| `deepinfer.worker.worker.Worker.flush_inflight_reqs` | keep | Consumed native boundary or its type/base closure; freeze compatibility without exposing it to HTTP. |

### `lab`

| Symbol | Verdict | Reason |
| --- | --- | --- |
| `lab.backends.BF16_TFLOPS` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.backends.FAKE_ACCEPTANCE` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.backends.FAKE_ACCEPTANCE_DECAY` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.backends.FAKE_DRAFT_COST` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.backends.FP8_TFLOPS` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.backends.FakeBackend` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.backends.FakeBackend.capabilities` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.backends.FakeBackend.clock` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.backends.FakeBackend.close` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.backends.FakeBackend.measure` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.backends.FakeBackend.open` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.backends.HBM_BYTES_PER_GPU` | delete | Unused capacity constant; live measurement/config paths own memory accounting. |
| `lab.backends.HBM_TBPS` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.backends.KernelBackend` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.backends.KernelBackend.capabilities` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.backends.KernelBackend.clock` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.backends.KernelBackend.close` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.backends.KernelBackend.measure` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.backends.KernelBackend.open` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.backends.MeasurementError` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.backends.NULL_SERVING` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.backends.Refused` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.backends.ServeBackend` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.backends.ServeBackend.capabilities` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.backends.ServeBackend.clock` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.backends.ServeBackend.close` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.backends.ServeBackend.measure` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.backends.ServeBackend.open` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.backends._timed_ctx_type.<locals>.TimedCtx` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.backends._timed_ctx_type.<locals>.TimedCtx.time_ms` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.compare.R` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.compare.RunError` | keep | Experiment contract or value shared across owners; retain its current semantics. |
| `lab.compare.compare_runs` | keep | Experiment contract or value shared across owners; retain its current semantics. |
| `lab.compare.kernel_diff` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.compare.load_run` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.compare.main` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.compare.render` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.config.AGGREGATES` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.config.Abort` | keep | Experiment contract or value shared across owners; retain its current semantics. |
| `lab.config.ConfigError` | keep | Experiment contract or value shared across owners; retain its current semantics. |
| `lab.config.Cost` | keep | Experiment contract or value shared across owners; retain its current semantics. |
| `lab.config.DRAFT` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.config.DRAFT_AXIS` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.config.Experiment` | keep | Experiment contract or value shared across owners; retain its current semantics. |
| `lab.config.Experiment.axes` | keep | Experiment contract or value shared across owners; retain its current semantics. |
| `lab.config.Experiment.baseline_draft` | keep | Experiment contract or value shared across owners; retain its current semantics. |
| `lab.config.Experiment.measurements` | keep | Experiment contract or value shared across owners; retain its current semantics. |
| `lab.config.Experiment.points` | keep | Experiment contract or value shared across owners; retain its current semantics. |
| `lab.config.Experiment.request_extra` | keep | Experiment contract or value shared across owners; retain its current semantics. |
| `lab.config.Experiment.server_env` | keep | Experiment contract or value shared across owners; retain its current semantics. |
| `lab.config.Experiment.sha256` | keep | Experiment contract or value shared across owners; retain its current semantics. |
| `lab.config.POINT_KEY` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.config.REPO` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.config.REQUEST_SECTIONS` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.config.ResolvedKernel` | keep | Experiment contract or value shared across owners; retain its current semantics. |
| `lab.config.ResolvedKernel.fallback` | keep | Experiment contract or value shared across owners; retain its current semantics. |
| `lab.config.Rule` | keep | Experiment contract or value shared across owners; retain its current semantics. |
| `lab.config.Rule.op` | keep | Experiment contract or value shared across owners; retain its current semantics. |
| `lab.config.Rule.passes` | keep | Experiment contract or value shared across owners; retain its current semantics. |
| `lab.config.STEP_AXES` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.config.STEP_TIMINGS` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.config.load` | keep | Experiment contract or value shared across owners; retain its current semantics. |
| `lab.config.resolve_kernels` | keep | Experiment contract or value shared across owners; retain its current semantics. |
| `lab.estimate.estimate` | keep | Experiment contract or value shared across owners; retain its current semantics. |
| `lab.estimate.main` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.estimate.table` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.report.main` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.report.render` | keep | Experiment contract or value shared across owners; retain its current semantics. |
| `lab.rules.BETTER` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.rules.INCONCLUSIVE` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.rules.WORSE` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.rules.aggregate` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.rules.compare` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.rules.evaluate` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.rules.evaluate_drafts` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.rules.measured` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.rules.metric_value` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.run.CONFIG` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.run.DirtyTree` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.run.EMPTY_MEASUREMENT` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.run.EXIT_ABORT` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.run.EXIT_FAIL` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.run.EXIT_OK` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.run.EXIT_REFUSED` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.run.R` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.run.RECORDS` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.run.SUMMARY` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.run.build_parser` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.run.exit_code` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.run.git_state` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.run.main` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.run.run_dir_for` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.run.run_experiment` | keep | Experiment contract or value shared across owners; retain its current semantics. |
| `lab.run.summary_table` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.ablation.R` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.ablation.evaluate` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.ablation.recipe_ids` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.check_experiments.CONFIGS` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.check_experiments.DOCUMENT` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.check_experiments.END` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.check_experiments.HEADER` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.check_experiments.REPORT` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.check_experiments.SEPARATOR` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.check_experiments.START` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.check_experiments.block` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.check_experiments.check` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.check_experiments.generated_table` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.check_experiments.main` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.check_experiments.priced_row` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.check_experiments.total_line` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.check_experiments.write_table` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.config.ARM_AXES` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.config.ARM_VALUES` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.config.Experiment.arms` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `lab.config.FUSION_OPERATIONS` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |

### `superinfer.balance`

| Symbol | Verdict | Reason |
| --- | --- | --- |
| `superinfer.balance.policy.DPRankPolicy` | keep | Request path contract or value shared across owners; retain its current semantics. |
| `superinfer.balance.policy.DPRankPolicy.choose` | keep | Request path contract or value shared across owners; retain its current semantics. |
| `superinfer.balance.policy.DecodeBalanceRankPolicy` | hide | Request path implementation detail; callers should use the retained contract in this package. |
| `superinfer.balance.policy.DecodeBalanceRankPolicy.choose` | hide | Request path implementation detail; callers should use the retained contract in this package. |
| `superinfer.balance.policy.InstanceLoad` | keep | Request path contract or value shared across owners; retain its current semantics. |
| `superinfer.balance.policy.InstancePolicy` | keep | Request path contract or value shared across owners; retain its current semantics. |
| `superinfer.balance.policy.InstancePolicy.choose` | keep | Request path contract or value shared across owners; retain its current semantics. |
| `superinfer.balance.policy.LeastLoadedInstancePolicy` | hide | Request path implementation detail; callers should use the retained contract in this package. |
| `superinfer.balance.policy.LeastLoadedInstancePolicy.choose` | hide | Request path implementation detail; callers should use the retained contract in this package. |
| `superinfer.balance.policy.PrefillQuotaRankPolicy` | hide | Request path implementation detail; callers should use the retained contract in this package. |
| `superinfer.balance.policy.PrefillQuotaRankPolicy.choose` | hide | Request path implementation detail; callers should use the retained contract in this package. |
| `superinfer.balance.policy.RankLoad` | keep | Request path contract or value shared across owners; retain its current semantics. |
| `superinfer.balance.policy.RoundRobinRankPolicy` | hide | Request path implementation detail; callers should use the retained contract in this package. |
| `superinfer.balance.policy.RoundRobinRankPolicy.choose` | hide | Request path implementation detail; callers should use the retained contract in this package. |

### `superinfer.bench`

| Symbol | Verdict | Reason |
| --- | --- | --- |
| `superinfer.bench.__main__.build_parser` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.__main__.main` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.kernels.Ctx` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.kernels.Ctx.gen` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.kernels.Ctx.randn` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.kernels.Ctx.sync` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.kernels.Ctx.time_ms` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.kernels.EXIT` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.kernels.FP8_MAX` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.kernels.KernelArgs` | keep | Experiment contract or value shared across owners; retain its current semantics. |
| `superinfer.bench.kernels.PAGE` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.kernels.RUNNERS` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.kernels.Refused` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.kernels.S` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.kernels.SM90` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.kernels.STEPS` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.kernels.THRESHOLDS` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.kernels.Threshold` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.kernels.Threshold.passes` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.kernels.arch_label` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.kernels.bench` | keep | Experiment contract or value shared across owners; retain its current semantics. |
| `superinfer.bench.kernels.check_arch` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.kernels.dense_masked_attention` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.kernels.dequantize_rows` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.kernels.error_stats` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.kernels.indexer_logits` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.kernels.pow2_scale` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.kernels.quantize_rows` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.kernels.run_m1` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.kernels.run_m2` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.kernels.run_m3` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.kernels.run_m7` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.kernels.topk_overlap` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.kernels.v41_kv_records` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.kernels.verdict` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.kernels.verdict_line` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.serve.BenchError` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.serve.DEFAULT_TOKEN_RANGE` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.serve.REQUEST_ID_HEADER` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.serve.RunMetrics` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.serve.ServeArgs` | keep | Experiment contract or value shared across owners; retain its current semantics. |
| `superinfer.bench.serve.bench` | keep | Experiment contract or value shared across owners; retain its current semantics. |
| `superinfer.bench.serve.git_head` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.serve.one_run` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.serve.percentile` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.serve.prompt_ids` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.serve.request_body` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.serve.run_metrics` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.serve.server_facts` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.serve.summary_line` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.shapes.ATTENTION_BATCH` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.shapes.ATTENTION_CONTEXT` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.shapes.ATTENTION_CONTEXT_CPU` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.shapes.AttentionShape` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.shapes.AttentionShape.as_json` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.shapes.Dim` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.shapes.GEMM_M` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.shapes.GemmShape` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.shapes.GemmShape.as_json` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.shapes.INDEXER_BATCH` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.shapes.INDEXER_CONTEXT` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.shapes.IndexerShape` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.shapes.IndexerShape.as_json` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.shapes.LOW_M` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.shapes.attention_shape` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.shapes.gemm_shapes` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.shapes.indexer_shape` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.shapes.load_config` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.shapes.low_m_shapes` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |
| `superinfer.bench.shapes.text_config` | hide | Experiment backend, formatting or measurement helper; keep it behind retained run/config entry points. |

### `superinfer.cache`

| Symbol | Verdict | Reason |
| --- | --- | --- |
| `superinfer.cache.prefix_index.PrefixHit` | keep | State contract or value shared across owners; retain its current semantics. |
| `superinfer.cache.prefix_index.PrefixIndex` | keep | State contract or value shared across owners; retain its current semantics. |
| `superinfer.cache.prefix_index.PrefixIndex.clear` | keep | State contract or value shared across owners; retain its current semantics. |
| `superinfer.cache.prefix_index.PrefixIndex.evict` | keep | State contract or value shared across owners; retain its current semantics. |
| `superinfer.cache.prefix_index.PrefixIndex.insert` | keep | State contract or value shared across owners; retain its current semantics. |
| `superinfer.cache.prefix_index.PrefixIndex.lookup` | keep | State contract or value shared across owners; retain its current semantics. |
| `superinfer.cache.prefix_index.PrefixIndex.num_cached_blocks` | keep | State contract or value shared across owners; retain its current semantics. |
| `superinfer.cache.prefix_index.PrefixIndex.release` | keep | State contract or value shared across owners; retain its current semantics. |
| `superinfer.cache.prefix_index.chain_hashes` | keep | State contract or value shared across owners; retain its current semantics. |

### `superinfer.disagg`

| Symbol | Verdict | Reason |
| --- | --- | --- |
| `superinfer.disagg.orchestrate.mint_room` | hide | Router orchestration detail; clients use Engine rather than a second generation API. |
| `superinfer.disagg.orchestrate.run_pd` | hide | Router orchestration detail; clients use Engine rather than a second generation API. |
| `superinfer.disagg.transfer.KVExport` | keep | State contract or value shared across owners; retain its current semantics. |
| `superinfer.disagg.transfer.KVImport` | keep | State contract or value shared across owners; retain its current semantics. |
| `superinfer.disagg.transfer.KVLayout` | keep | State contract or value shared across owners; retain its current semantics. |
| `superinfer.disagg.transfer.KVTransferBackend` | keep | State contract or value shared across owners; retain its current semantics. |
| `superinfer.disagg.transfer.KVTransferBackend.endpoint` | keep | State contract or value shared across owners; retain its current semantics. |
| `superinfer.disagg.transfer.KVTransferBackend.poll` | keep | State contract or value shared across owners; retain its current semantics. |
| `superinfer.disagg.transfer.KVTransferBackend.publish` | keep | State contract or value shared across owners; retain its current semantics. |
| `superinfer.disagg.transfer.KVTransferBackend.pull` | keep | State contract or value shared across owners; retain its current semantics. |
| `superinfer.disagg.transfer.KVTransferBackend.register` | keep | State contract or value shared across owners; retain its current semantics. |
| `superinfer.disagg.transfer.KVTransferBackend.release` | keep | State contract or value shared across owners; retain its current semantics. |
| `superinfer.disagg.transfer.KVTransferKind` | keep | State contract or value shared across owners; retain its current semantics. |
| `superinfer.disagg.transfer.LoopbackTransfer` | hide | Concrete host-memory transport; consumers use KVTransferBackend and its factory. |
| `superinfer.disagg.transfer.LoopbackTransfer.endpoint` | hide | Concrete host-memory transport; consumers use KVTransferBackend and its factory. |
| `superinfer.disagg.transfer.LoopbackTransfer.poll` | hide | Concrete host-memory transport; consumers use KVTransferBackend and its factory. |
| `superinfer.disagg.transfer.LoopbackTransfer.publish` | hide | Concrete host-memory transport; consumers use KVTransferBackend and its factory. |
| `superinfer.disagg.transfer.LoopbackTransfer.pull` | hide | Concrete host-memory transport; consumers use KVTransferBackend and its factory. |
| `superinfer.disagg.transfer.LoopbackTransfer.register` | hide | Concrete host-memory transport; consumers use KVTransferBackend and its factory. |
| `superinfer.disagg.transfer.LoopbackTransfer.release` | hide | Concrete host-memory transport; consumers use KVTransferBackend and its factory. |
| `superinfer.disagg.transfer.TransferState` | keep | State contract or value shared across owners; retain its current semantics. |
| `superinfer.disagg.transfer.make_kv_transfer` | keep | State contract or value shared across owners; retain its current semantics. |

### `superinfer.engine`

| Symbol | Verdict | Reason |
| --- | --- | --- |
| `superinfer.engine.base.Engine` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.engine.base.Engine.abort` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.engine.base.Engine.flush_cache` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.engine.base.Engine.generate` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.engine.base.Engine.health` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.engine.base.Engine.info` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.engine.base.Engine.load` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.engine.base.Engine.shutdown` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.engine.base.Engine.start` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.engine.deepinfer_adapter.DeepInferEngine` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.engine.deepinfer_adapter.DeepInferEngine.abort` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.engine.deepinfer_adapter.DeepInferEngine.flush_cache` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.engine.deepinfer_adapter.DeepInferEngine.generate` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.engine.deepinfer_adapter.DeepInferEngine.health` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.engine.deepinfer_adapter.DeepInferEngine.info` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.engine.deepinfer_adapter.DeepInferEngine.load` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.engine.deepinfer_adapter.DeepInferEngine.shutdown` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.engine.deepinfer_adapter.DeepInferEngine.start` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.engine.deepinfer_adapter.DeepInferEngineConfig` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.engine.deepinfer_adapter.engine_class_for_role` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.engine.deepinfer_adapter.engine_class_for_role.<locals>.DisaggregatedEngine` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.engine.deepinfer_adapter.engine_class_for_role.<locals>.DisaggregatedEngine.do_save_kvcache` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.engine.deepinfer_adapter.engine_class_for_role.<locals>.DisaggregatedEngine.finalize_seq` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.engine.deepinfer_adapter.engine_class_for_role.<locals>.DisaggregatedEngine.init_pd_split` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.engine.deepinfer_adapter.engine_class_for_role.<locals>.DisaggregatedEngine.pe_do_save_kvcache` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.engine.deepinfer_adapter.engine_class_for_role.<locals>.DisaggregatedEngine.pe_prepare_save_kvcache` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.engine.deepinfer_adapter.engine_class_for_role.<locals>.DisaggregatedEngine.send_processed_prompts` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.engine.deepinfer_adapter.load_tokenizer` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.engine.deepinfer_adapter.run_engine_worker` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.engine.deepinfer_adapter.to_finish_reason` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.engine.deepinfer_adapter.to_sampling_params` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.engine.deepinfer_adapter.to_token_delta` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.engine.ipc.AbortBatch` | hide | Worker transport detail; expose only Engine and neutral request/delta values to callers. |
| `superinfer.engine.ipc.CacheFlushed` | hide | Worker transport detail; expose only Engine and neutral request/delta values to callers. |
| `superinfer.engine.ipc.DeltaBatch` | hide | Worker transport detail; expose only Engine and neutral request/delta values to callers. |
| `superinfer.engine.ipc.FlushCache` | hide | Worker transport detail; expose only Engine and neutral request/delta values to callers. |
| `superinfer.engine.ipc.IpcAddresses` | hide | Worker transport detail; expose only Engine and neutral request/delta values to callers. |
| `superinfer.engine.ipc.IpcAddresses.under` | hide | Worker transport detail; expose only Engine and neutral request/delta values to callers. |
| `superinfer.engine.ipc.IpcTransport` | hide | Worker transport detail; expose only Engine and neutral request/delta values to callers. |
| `superinfer.engine.ipc.IpcTransport.close` | hide | Worker transport detail; expose only Engine and neutral request/delta values to callers. |
| `superinfer.engine.ipc.Shutdown` | hide | Worker transport detail; expose only Engine and neutral request/delta values to callers. |
| `superinfer.engine.ipc.SubmitBatch` | hide | Worker transport detail; expose only Engine and neutral request/delta values to callers. |
| `superinfer.engine.ipc.WorkerCommand` | delete | Unused union alias; commands are dispatched by concrete message class. |
| `superinfer.engine.ipc.WorkerEvent` | delete | Unused union alias; events are dispatched by concrete message class. |
| `superinfer.engine.ipc.WorkerFailed` | hide | Worker transport detail; expose only Engine and neutral request/delta values to callers. |
| `superinfer.engine.ipc.WorkerReady` | hide | Worker transport detail; expose only Engine and neutral request/delta values to callers. |
| `superinfer.engine.ipc.open_frontend` | hide | Worker transport detail; expose only Engine and neutral request/delta values to callers. |
| `superinfer.engine.ipc.open_worker` | hide | Worker transport detail; expose only Engine and neutral request/delta values to callers. |
| `superinfer.engine.mpk.MPKEngine` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.engine.mpk.MPKEngine.abort` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.engine.mpk.MPKEngine.flush_cache` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.engine.mpk.MPKEngine.generate` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.engine.mpk.MPKEngine.health` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.engine.mpk.MPKEngine.info` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.engine.mpk.MPKEngine.load` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.engine.mpk.MPKEngine.shutdown` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.engine.mpk.MPKEngine.start` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.engine.mpk.MPKEngineConfig` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.engine.stub.StubEngine` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.engine.stub.StubEngine.abort` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.engine.stub.StubEngine.flush_cache` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.engine.stub.StubEngine.generate` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.engine.stub.StubEngine.health` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.engine.stub.StubEngine.info` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.engine.stub.StubEngine.load` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.engine.stub.StubEngine.shutdown` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.engine.stub.StubEngine.start` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.engine.types.DisaggSpec` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.engine.types.EngineHealth` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.engine.types.EngineInfo` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.engine.types.EngineLoad` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.engine.types.EngineRequest` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.engine.types.EngineRole` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.engine.types.FinishReason` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.engine.types.HealthStatus` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.engine.types.ParallelLayout` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.engine.types.SamplingSpec` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.engine.types.SpeculationSpec` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.engine.types.StructuredOutputKind` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.engine.types.StructuredOutputSpec` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.engine.types.TokenDelta` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.engine.types.TokenDelta.finished` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.engine.types.TopLogprob` | keep | Engine contract or value shared across owners; retain its current semantics. |

### `superinfer.kernels`

| Symbol | Verdict | Reason |
| --- | --- | --- |
| `superinfer.kernels.probe.KernelProbe` | keep | Experiment contract or value shared across owners; retain its current semantics. |
| `superinfer.kernels.probe.ProbeStatus` | keep | Experiment contract or value shared across owners; retain its current semantics. |
| `superinfer.kernels.probe.RoleProbe` | keep | Experiment contract or value shared across owners; retain its current semantics. |
| `superinfer.kernels.probe.main` | hide | Experiment implementation detail; callers should use the retained contract in this package. |
| `superinfer.kernels.probe.probe` | keep | Experiment contract or value shared across owners; retain its current semantics. |
| `superinfer.kernels.probe.probe_roles` | keep | Experiment contract or value shared across owners; retain its current semantics. |
| `superinfer.kernels.render.main` | hide | Experiment implementation detail; callers should use the retained contract in this package. |
| `superinfer.kernels.render.render` | keep | Experiment contract or value shared across owners; retain its current semantics. |
| `superinfer.kernels.table.ProbeRow` | keep | Hardware profile contract or value shared across owners; retain its current semantics. |
| `superinfer.kernels.table.TABLE_PATH` | keep | Hardware profile contract or value shared across owners; retain its current semantics. |
| `superinfer.kernels.table.docs_sections` | keep | Hardware profile contract or value shared across owners; retain its current semantics. |
| `superinfer.kernels.table.probe_rows` | keep | Hardware profile contract or value shared across owners; retain its current semantics. |

### `superinfer.kernels.indexer`

| Symbol | Verdict | Reason |
| --- | --- | --- |
| `superinfer.kernels.indexer.engine_candidate_mqa_logits` | hide | Kernel implementation/reference detail; capability lookup uses the two package-level operator exports. |
| `superinfer.kernels.indexer.paged_decode` | hide | Kernel implementation/reference detail; capability lookup uses the two package-level operator exports. |
| `superinfer.kernels.indexer.paged_decode.BLOCK_N` | hide | Kernel implementation/reference detail; capability lookup uses the two package-level operator exports. |
| `superinfer.kernels.indexer.paged_decode.HEAD_DIM` | hide | Kernel implementation/reference detail; capability lookup uses the two package-level operator exports. |
| `superinfer.kernels.indexer.paged_decode.NUM_STAGES` | hide | Kernel implementation/reference detail; capability lookup uses the two package-level operator exports. |
| `superinfer.kernels.indexer.paged_decode.NUM_WARPS` | hide | Kernel implementation/reference detail; capability lookup uses the two package-level operator exports. |
| `superinfer.kernels.indexer.paged_decode.ROW_ALIGN` | hide | Kernel implementation/reference detail; capability lookup uses the two package-level operator exports. |
| `superinfer.kernels.indexer.paged_decode.WAVES` | hide | Kernel implementation/reference detail; capability lookup uses the two package-level operator exports. |
| `superinfer.kernels.indexer.paged_decode.triton` | hide | Kernel implementation/reference detail; capability lookup uses the two package-level operator exports. |
| `superinfer.kernels.indexer.paged_decode.triton_paged_mqa_logits` | hide | Kernel implementation/reference detail; capability lookup uses the two package-level operator exports. |
| `superinfer.kernels.indexer.reference.INDEX_ATTN` | hide | Kernel implementation/reference detail; capability lookup uses the two package-level operator exports. |
| `superinfer.kernels.indexer.reference.engine_candidate_mqa_logits` | hide | Kernel implementation/reference detail; capability lookup uses the two package-level operator exports. |
| `superinfer.kernels.indexer.reference.reference_candidate_mqa_logits` | hide | Kernel implementation/reference detail; capability lookup uses the two package-level operator exports. |
| `superinfer.kernels.indexer.reference_candidate_mqa_logits` | hide | Kernel implementation/reference detail; capability lookup uses the two package-level operator exports. |
| `superinfer.kernels.indexer.triton_candidate_mqa_logits` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.kernels.indexer.triton_mqa` | hide | Kernel implementation/reference detail; capability lookup uses the two package-level operator exports. |
| `superinfer.kernels.indexer.triton_mqa.STRIDE_ALIGN` | hide | Kernel implementation/reference detail; capability lookup uses the two package-level operator exports. |
| `superinfer.kernels.indexer.triton_mqa.Tensor` | hide | Kernel implementation/reference detail; capability lookup uses the two package-level operator exports. |
| `superinfer.kernels.indexer.triton_mqa.triton` | hide | Kernel implementation/reference detail; capability lookup uses the two package-level operator exports. |
| `superinfer.kernels.indexer.triton_mqa.triton_candidate_mqa_logits` | hide | Kernel implementation/reference detail; capability lookup uses the two package-level operator exports. |
| `superinfer.kernels.indexer.triton_paged_mqa_logits` | keep | Engine contract or value shared across owners; retain its current semantics. |

### `superinfer.kernels.fused`

| Symbol | Verdict | Reason |
| --- | --- | --- |
| `superinfer.kernels.fused.norm_quant.AMAX_CLAMP` | hide | Kernel implementation/reference detail of the in-tree Triton fusions (OPTFUSE); the engine reaches them through the kernel table. |
| `superinfer.kernels.fused.norm_quant.FP8_MAX` | hide | Kernel implementation/reference detail of the in-tree Triton fusions (OPTFUSE); the engine reaches them through the kernel table. |
| `superinfer.kernels.fused.norm_quant.Tensor` | hide | Kernel implementation/reference detail of the in-tree Triton fusions (OPTFUSE); the engine reaches them through the kernel table. |
| `superinfer.kernels.fused.norm_quant.alloc_sf` | hide | Kernel implementation/reference detail of the in-tree Triton fusions (OPTFUSE); the engine reaches them through the kernel table. |
| `superinfer.kernels.fused.norm_quant.fp8_quant` | hide | Kernel implementation/reference detail of the in-tree Triton fusions (OPTFUSE); the engine reaches them through the kernel table. |
| `superinfer.kernels.fused.norm_quant.rmsnorm` | hide | Kernel implementation/reference detail of the in-tree Triton fusions (OPTFUSE); the engine reaches them through the kernel table. |
| `superinfer.kernels.fused.norm_quant.rmsnorm_fp8_quant` | hide | Kernel implementation/reference detail of the in-tree Triton fusions (OPTFUSE); the engine reaches them through the kernel table. |
| `superinfer.kernels.fused.norm_quant.triton` | hide | Kernel implementation/reference detail of the in-tree Triton fusions (OPTFUSE); the engine reaches them through the kernel table. |
| `superinfer.kernels.fused.norm_rope_cast` | hide | Kernel implementation/reference detail of the in-tree Triton fusions (OPTFUSE); the engine reaches them through the kernel table. |
| `superinfer.kernels.fused.reference.AMAX_CLAMP` | hide | Kernel implementation/reference detail of the in-tree Triton fusions (OPTFUSE); the engine reaches them through the kernel table. |
| `superinfer.kernels.fused.reference.FP8_MAX` | hide | Kernel implementation/reference detail of the in-tree Triton fusions (OPTFUSE); the engine reaches them through the kernel table. |
| `superinfer.kernels.fused.reference.Tensor` | hide | Kernel implementation/reference detail of the in-tree Triton fusions (OPTFUSE); the engine reaches them through the kernel table. |
| `superinfer.kernels.fused.reference.norm_rope_cast_ref` | hide | Kernel implementation/reference detail of the in-tree Triton fusions (OPTFUSE); the engine reaches them through the kernel table. |
| `superinfer.kernels.fused.reference.per_token_cast_ref` | hide | Kernel implementation/reference detail of the in-tree Triton fusions (OPTFUSE); the engine reaches them through the kernel table. |
| `superinfer.kernels.fused.reference.remap_ref` | hide | Kernel implementation/reference detail of the in-tree Triton fusions (OPTFUSE); the engine reaches them through the kernel table. |
| `superinfer.kernels.fused.reference.rmsnorm_fp8_quant_ref` | hide | Kernel implementation/reference detail of the in-tree Triton fusions (OPTFUSE); the engine reaches them through the kernel table. |
| `superinfer.kernels.fused.reference.rmsnorm_ref` | hide | Kernel implementation/reference detail of the in-tree Triton fusions (OPTFUSE); the engine reaches them through the kernel table. |
| `superinfer.kernels.fused.reference.rope_ref` | hide | Kernel implementation/reference detail of the in-tree Triton fusions (OPTFUSE); the engine reaches them through the kernel table. |
| `superinfer.kernels.fused.reference.topk_ref` | hide | Kernel implementation/reference detail of the in-tree Triton fusions (OPTFUSE); the engine reaches them through the kernel table. |
| `superinfer.kernels.fused.reference.topk_remap_ref` | hide | Kernel implementation/reference detail of the in-tree Triton fusions (OPTFUSE); the engine reaches them through the kernel table. |
| `superinfer.kernels.fused.rope_cast` | hide | Kernel implementation/reference detail of the in-tree Triton fusions (OPTFUSE); the engine reaches them through the kernel table. |
| `superinfer.kernels.fused.rope_cast.Tensor` | hide | Kernel implementation/reference detail of the in-tree Triton fusions (OPTFUSE); the engine reaches them through the kernel table. |
| `superinfer.kernels.fused.rope_cast.norm_rope_cast` | hide | Kernel implementation/reference detail of the in-tree Triton fusions (OPTFUSE); the engine reaches them through the kernel table. |
| `superinfer.kernels.fused.rope_cast.triton` | hide | Kernel implementation/reference detail of the in-tree Triton fusions (OPTFUSE); the engine reaches them through the kernel table. |
| `superinfer.kernels.fused.topk` | hide | Kernel implementation/reference detail of the in-tree Triton fusions (OPTFUSE); the engine reaches them through the kernel table. |
| `superinfer.kernels.fused.topk.MAX_BLOCK` | hide | Kernel implementation/reference detail of the in-tree Triton fusions (OPTFUSE); the engine reaches them through the kernel table. |
| `superinfer.kernels.fused.topk.MAX_MERGE` | hide | Kernel implementation/reference detail of the in-tree Triton fusions (OPTFUSE); the engine reaches them through the kernel table. |
| `superinfer.kernels.fused.topk.MAX_SEGMENT` | hide | Kernel implementation/reference detail of the in-tree Triton fusions (OPTFUSE); the engine reaches them through the kernel table. |
| `superinfer.kernels.fused.topk.MIN_SEGMENT` | hide | Kernel implementation/reference detail of the in-tree Triton fusions (OPTFUSE); the engine reaches them through the kernel table. |
| `superinfer.kernels.fused.topk.Tensor` | hide | Kernel implementation/reference detail of the in-tree Triton fusions (OPTFUSE); the engine reaches them through the kernel table. |
| `superinfer.kernels.fused.topk.remap` | hide | Kernel implementation/reference detail of the in-tree Triton fusions (OPTFUSE); the engine reaches them through the kernel table. |
| `superinfer.kernels.fused.topk.topk_remap` | hide | Kernel implementation/reference detail of the in-tree Triton fusions (OPTFUSE); the engine reaches them through the kernel table. |
| `superinfer.kernels.fused.topk.triton` | hide | Kernel implementation/reference detail of the in-tree Triton fusions (OPTFUSE); the engine reaches them through the kernel table. |
| `superinfer.kernels.fused.topk_remap` | hide | Kernel implementation/reference detail of the in-tree Triton fusions (OPTFUSE); the engine reaches them through the kernel table. |

### `superinfer.managers`

| Symbol | Verdict | Reason |
| --- | --- | --- |
| `superinfer.managers.detokenizer.IncrementalDetokenizer` | keep | Request path contract or value shared across owners; retain its current semantics. |
| `superinfer.managers.detokenizer.IncrementalDetokenizer.feed` | keep | Request path contract or value shared across owners; retain its current semantics. |
| `superinfer.managers.detokenizer.IncrementalDetokenizer.finish` | keep | Request path contract or value shared across owners; retain its current semantics. |
| `superinfer.managers.detokenizer.StopStringMatcher` | keep | Request path contract or value shared across owners; retain its current semantics. |
| `superinfer.managers.detokenizer.StopStringMatcher.feed` | keep | Request path contract or value shared across owners; retain its current semantics. |
| `superinfer.managers.detokenizer.StopStringMatcher.finish` | keep | Request path contract or value shared across owners; retain its current semantics. |
| `superinfer.managers.tokenizer_manager.DecodedLogprob` | keep | Request path contract or value shared across owners; retain its current semantics. |
| `superinfer.managers.tokenizer_manager.GenerationEvent` | keep | Request path contract or value shared across owners; retain its current semantics. |
| `superinfer.managers.tokenizer_manager.PreparedRequest` | keep | Request path contract or value shared across owners; retain its current semantics. |
| `superinfer.managers.tokenizer_manager.TokenizerManager` | keep | Request path contract or value shared across owners; retain its current semantics. |
| `superinfer.managers.tokenizer_manager.TokenizerManager.prepare_chat` | keep | Request path contract or value shared across owners; retain its current semantics. |
| `superinfer.managers.tokenizer_manager.TokenizerManager.prepare_completion` | keep | Request path contract or value shared across owners; retain its current semantics. |
| `superinfer.managers.tokenizer_manager.TokenizerManager.stream` | keep | Request path contract or value shared across owners; retain its current semantics. |
| `superinfer.managers.tokenizer_manager.UsageCounts` | keep | Request path contract or value shared across owners; retain its current semantics. |

### `superinfer.models`

| Symbol | Verdict | Reason |
| --- | --- | --- |
| `superinfer.models.chat.CHAT_ENCODERS` | hide | Family implementation or marker table; retain tokenizer/encoder/parser protocols as the seam. |
| `superinfer.models.chat.ChatEncoder` | keep | Request path contract or value shared across owners; retain its current semantics. |
| `superinfer.models.chat.ChatEncoder.encode` | keep | Request path contract or value shared across owners; retain its current semantics. |
| `superinfer.models.chat.DeepSeekV41ChatEncoder` | hide | Family implementation or marker table; retain tokenizer/encoder/parser protocols as the seam. |
| `superinfer.models.chat.DeepSeekV41ChatEncoder.encode` | hide | Family implementation or marker table; retain tokenizer/encoder/parser protocols as the seam. |
| `superinfer.models.chat.EncodedPrompt` | keep | Request path contract or value shared across owners; retain its current semantics. |
| `superinfer.models.chat.GLM53ChatEncoder` | hide | Family implementation or marker table; retain tokenizer/encoder/parser protocols as the seam. |
| `superinfer.models.chat.GLM53ChatEncoder.encode` | hide | Family implementation or marker table; retain tokenizer/encoder/parser protocols as the seam. |
| `superinfer.models.chat.KimiK3ChatEncoder` | hide | Family implementation or marker table; retain tokenizer/encoder/parser protocols as the seam. |
| `superinfer.models.chat.KimiK3ChatEncoder.encode` | hide | Family implementation or marker table; retain tokenizer/encoder/parser protocols as the seam. |
| `superinfer.models.chat.ReasoningEffort` | keep | Request path contract or value shared across owners; retain its current semantics. |
| `superinfer.models.parsers.DeepSeekV41ReasoningParser` | hide | Family implementation or marker table; retain tokenizer/encoder/parser protocols as the seam. |
| `superinfer.models.parsers.DeepSeekV41ToolCallParser` | hide | Family implementation or marker table; retain tokenizer/encoder/parser protocols as the seam. |
| `superinfer.models.parsers.GLM53ReasoningParser` | hide | Family implementation or marker table; retain tokenizer/encoder/parser protocols as the seam. |
| `superinfer.models.parsers.GLM53ToolCallParser` | hide | Family implementation or marker table; retain tokenizer/encoder/parser protocols as the seam. |
| `superinfer.models.parsers.KimiK3ReasoningParser` | hide | Family implementation or marker table; retain tokenizer/encoder/parser protocols as the seam. |
| `superinfer.models.parsers.KimiK3ReasoningParser.feed` | hide | Family implementation or marker table; retain tokenizer/encoder/parser protocols as the seam. |
| `superinfer.models.parsers.KimiK3ReasoningParser.finish` | hide | Family implementation or marker table; retain tokenizer/encoder/parser protocols as the seam. |
| `superinfer.models.parsers.KimiK3ToolCallParser` | hide | Family implementation or marker table; retain tokenizer/encoder/parser protocols as the seam. |
| `superinfer.models.parsers.MESSAGE_CLOSE` | hide | Family implementation or marker table; retain tokenizer/encoder/parser protocols as the seam. |
| `superinfer.models.parsers.REASONING_PARSERS` | hide | Family implementation or marker table; retain tokenizer/encoder/parser protocols as the seam. |
| `superinfer.models.parsers.RESPONSE_CLOSE` | hide | Family implementation or marker table; retain tokenizer/encoder/parser protocols as the seam. |
| `superinfer.models.parsers.RESPONSE_OPEN` | hide | Family implementation or marker table; retain tokenizer/encoder/parser protocols as the seam. |
| `superinfer.models.parsers.ReasoningParser` | keep | Request path contract or value shared across owners; retain its current semantics. |
| `superinfer.models.parsers.ReasoningParser.feed` | keep | Request path contract or value shared across owners; retain its current semantics. |
| `superinfer.models.parsers.ReasoningParser.finish` | keep | Request path contract or value shared across owners; retain its current semantics. |
| `superinfer.models.parsers.ReasoningSplit` | keep | Request path contract or value shared across owners; retain its current semantics. |
| `superinfer.models.parsers.THINK_CLOSE` | hide | Family implementation or marker table; retain tokenizer/encoder/parser protocols as the seam. |
| `superinfer.models.parsers.THINK_OPEN` | hide | Family implementation or marker table; retain tokenizer/encoder/parser protocols as the seam. |
| `superinfer.models.parsers.TOOLS_CLOSE` | hide | Family implementation or marker table; retain tokenizer/encoder/parser protocols as the seam. |
| `superinfer.models.parsers.TOOLS_OPEN` | hide | Family implementation or marker table; retain tokenizer/encoder/parser protocols as the seam. |
| `superinfer.models.parsers.TOOL_PARSERS` | hide | Family implementation or marker table; retain tokenizer/encoder/parser protocols as the seam. |
| `superinfer.models.parsers.ToolCallFragment` | keep | Request path contract or value shared across owners; retain its current semantics. |
| `superinfer.models.parsers.ToolCallParser` | keep | Request path contract or value shared across owners; retain its current semantics. |
| `superinfer.models.parsers.ToolCallParser.feed` | keep | Request path contract or value shared across owners; retain its current semantics. |
| `superinfer.models.parsers.ToolCallParser.finish` | keep | Request path contract or value shared across owners; retain its current semantics. |
| `superinfer.models.parsers.ToolSplit` | keep | Request path contract or value shared across owners; retain its current semantics. |
| `superinfer.models.registry.AttentionKind` | keep | Request path contract or value shared across owners; retain its current semantics. |
| `superinfer.models.registry.MODEL_SPECS` | hide | Request path implementation detail; callers should use the retained contract in this package. |
| `superinfer.models.registry.ModelFamily` | keep | Request path contract or value shared across owners; retain its current semantics. |
| `superinfer.models.registry.ModelSpec` | keep | Request path contract or value shared across owners; retain its current semantics. |
| `superinfer.models.registry.StateKind` | keep | Request path contract or value shared across owners; retain its current semantics. |
| `superinfer.models.registry.resolve_family` | keep | Request path contract or value shared across owners; retain its current semantics. |
| `superinfer.models.registry.spec_for` | keep | Request path contract or value shared across owners; retain its current semantics. |
| `superinfer.models.tokenizer.ByteTokenizer` | hide | Family implementation or marker table; retain tokenizer/encoder/parser protocols as the seam. |
| `superinfer.models.tokenizer.ByteTokenizer.decode` | hide | Family implementation or marker table; retain tokenizer/encoder/parser protocols as the seam. |
| `superinfer.models.tokenizer.ByteTokenizer.encode` | hide | Family implementation or marker table; retain tokenizer/encoder/parser protocols as the seam. |
| `superinfer.models.tokenizer.ByteTokenizer.eos_token_ids` | hide | Family implementation or marker table; retain tokenizer/encoder/parser protocols as the seam. |
| `superinfer.models.tokenizer.ByteTokenizer.token_to_bytes` | hide | Family implementation or marker table; retain tokenizer/encoder/parser protocols as the seam. |
| `superinfer.models.tokenizer.ByteTokenizer.vocab_size` | hide | Family implementation or marker table; retain tokenizer/encoder/parser protocols as the seam. |
| `superinfer.models.tokenizer.Tokenizer` | keep | Request path contract or value shared across owners; retain its current semantics. |
| `superinfer.models.tokenizer.Tokenizer.decode` | keep | Request path contract or value shared across owners; retain its current semantics. |
| `superinfer.models.tokenizer.Tokenizer.encode` | keep | Request path contract or value shared across owners; retain its current semantics. |
| `superinfer.models.tokenizer.Tokenizer.eos_token_ids` | keep | Request path contract or value shared across owners; retain its current semantics. |
| `superinfer.models.tokenizer.Tokenizer.token_to_bytes` | keep | Request path contract or value shared across owners; retain its current semantics. |
| `superinfer.models.tokenizer.Tokenizer.vocab_size` | keep | Request path contract or value shared across owners; retain its current semantics. |
| `superinfer.models.tokenizer.load_hf_tokenizer` | keep | Request path contract or value shared across owners; retain its current semantics. |

### `superinfer.models.ports`

| Symbol | Verdict | Reason |
| --- | --- | --- |
| `superinfer.models.ports.glm53.Glm5NextForConditionalGeneration` | hide | Worker port implementation detail; retain model plan/runtime and profile contracts. |
| `superinfer.models.ports.glm53.build_plan` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.models.ports.h200.H200Profile` | keep | Hardware profile contract or value shared across owners; retain its current semantics. |
| `superinfer.models.ports.h200.H200Profile.select` | merge | Remove second selection entry point in favor of KernelSet.select. |
| `superinfer.models.ports.h200.KernelChoice` | merge | Fold duplicate option/fallback representation into existing KernelSet options. |
| `superinfer.models.ports.h200.KernelChoice.select` | merge | Use KernelSet.select availability filtering; preserve fallback refusal. |
| `superinfer.models.ports.h200.kernel_sets` | keep | Hardware profile contract or value shared across owners; retain its current semantics. |
| `superinfer.models.ports.h200.native_kernels` | keep | Hardware profile contract or value shared across owners; retain its current semantics. |
| `superinfer.models.ports.h200.native_precision` | keep | Hardware profile contract or value shared across owners; retain its current semantics. |
| `superinfer.models.ports.h200.precision_for` | keep | Hardware profile contract or value shared across owners; retain its current semantics. |
| `superinfer.models.ports.h200.profile_for` | keep | Hardware profile contract or value shared across owners; retain its current semantics. |
| `superinfer.models.ports.kimi_k3.KimiK3ForConditionalGeneration` | hide | Worker port implementation detail; retain model plan/runtime and profile contracts. |
| `superinfer.models.ports.kimi_k3.build_plan` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.models.ports.plan.Attention` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.models.ports.plan.ExpertConfig` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.models.ports.plan.IndexerConfig` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.models.ports.plan.KDAConfig` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.models.ports.plan.KDAConfig.conv_state_elements` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.models.ports.plan.KDAConfig.state_elements` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.models.ports.plan.LayerPlan` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.models.ports.plan.MLAConfig` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.models.ports.plan.MLAConfig.cache_width` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.models.ports.plan.ModelPlan` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.models.ports.plan.ModelPlan.dense_layers` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.models.ports.plan.ModelPlan.kda_layers` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.models.ports.plan.ModelPlan.mla_layers` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.models.ports.plan.ModelPlan.residual_blocks` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.models.ports.plan.ResidualConfig` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.models.ports.plan.layer_schedule` | hide | Worker port implementation detail; retain model plan/runtime and profile contracts. |
| `superinfer.models.ports.plan.text_config` | hide | Worker port implementation detail; retain model plan/runtime and profile contracts. |
| `superinfer.models.ports.runtime.HybridPort` | hide | Worker port implementation detail; retain model plan/runtime and profile contracts. |
| `superinfer.models.ports.runtime.HybridPort.forward` | hide | Worker port implementation detail; retain model plan/runtime and profile contracts. |
| `superinfer.models.ports.runtime.PortRuntime` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.models.ports.runtime.PortRuntime.begin_residual` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.models.ports.runtime.PortRuntime.complete` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.models.ports.runtime.PortRuntime.dense_mlp` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.models.ports.runtime.PortRuntime.embed` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.models.ports.runtime.PortRuntime.gated_mla` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.models.ports.runtime.PortRuntime.head` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.models.ports.runtime.PortRuntime.kda` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.models.ports.runtime.PortRuntime.moe` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.models.ports.runtime.PortRuntime.prepare` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.models.ports.runtime.PortRuntime.sparse_mla` | keep | Engine contract or value shared across owners; retain its current semantics. |
| `superinfer.models.ports.worker.register_models` | hide | Worker port implementation detail; retain model plan/runtime and profile contracts. |
| `superinfer.models.ports.worker.register_models.<locals>.WorkerModel` | hide | Worker port implementation detail; retain model plan/runtime and profile contracts. |
| `superinfer.models.ports.worker.register_models.<locals>.WorkerModel.allocate_output` | hide | Worker port implementation detail; retain model plan/runtime and profile contracts. |
| `superinfer.models.ports.worker.register_models.<locals>.WorkerModel.forward` | hide | Worker port implementation detail; retain model plan/runtime and profile contracts. |
| `superinfer.models.ports.worker.register_models.<locals>.WorkerModel.load_model` | hide | Worker port implementation detail; retain model plan/runtime and profile contracts. |
| `superinfer.models.ports.worker.register_models.<locals>.WorkerModel.sample` | hide | Worker port implementation detail; retain model plan/runtime and profile contracts. |

### `superinfer.observability`

| Symbol | Verdict | Reason |
| --- | --- | --- |
| `superinfer.observability.LOGGER` | hide | Observation decoration, not a second Engine protocol or admission policy. |
| `superinfer.observability.ObservedEngine` | hide | Observation decoration, not a second Engine protocol or admission policy. |
| `superinfer.observability.ObservedEngine.__getattr__` | hide | Observation decoration, not a second Engine protocol or admission policy. |
| `superinfer.observability.ObservedEngine.generate` | hide | Observation decoration, not a second Engine protocol or admission policy. |
| `superinfer.observability.RecordFormatter` | hide | Observation decoration, not a second Engine protocol or admission policy. |
| `superinfer.observability.RecordFormatter.format` | hide | Observation decoration, not a second Engine protocol or admission policy. |
| `superinfer.observability.RequestObservation` | hide | Observation decoration, not a second Engine protocol or admission policy. |
| `superinfer.observability.RequestObservation.bind` | hide | Observation decoration, not a second Engine protocol or admission policy. |
| `superinfer.observability.RequestObservation.fail` | hide | Observation decoration, not a second Engine protocol or admission policy. |
| `superinfer.observability.RequestObservation.fields` | hide | Observation decoration, not a second Engine protocol or admission policy. |
| `superinfer.observability.RequestObservation.finish` | hide | Observation decoration, not a second Engine protocol or admission policy. |
| `superinfer.observability.RequestObservation.observe` | hide | Observation decoration, not a second Engine protocol or admission policy. |
| `superinfer.observability.RequestObservation.reject` | hide | Observation decoration, not a second Engine protocol or admission policy. |
| `superinfer.observability.RequestObservation.sample` | hide | Observation decoration, not a second Engine protocol or admission policy. |
| `superinfer.observability.RequestObservation.terminal` | hide | Observation decoration, not a second Engine protocol or admission policy. |
| `superinfer.observability.ServingError` | hide | Observation decoration, not a second Engine protocol or admission policy. |
| `superinfer.observability.configure_logging` | hide | Observation decoration, not a second Engine protocol or admission policy. |
| `superinfer.observability.current_request` | hide | Observation decoration, not a second Engine protocol or admission policy. |
| `superinfer.observability.emit` | hide | Observation decoration, not a second Engine protocol or admission policy. |
| `superinfer.observability.error_code` | hide | Observation decoration, not a second Engine protocol or admission policy. |
| `superinfer.observability.instance_id` | hide | Observation decoration, not a second Engine protocol or admission policy. |
| `superinfer.observability.log_stage` | hide | Observation decoration, not a second Engine protocol or admission policy. |

### `superinfer.router`

| Symbol | Verdict | Reason |
| --- | --- | --- |
| `superinfer.router.client.InstanceClient` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.router.client.InstanceClient.abort` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.router.client.InstanceClient.base_url` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.router.client.InstanceClient.close` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.router.client.InstanceClient.flush_cache` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.router.client.InstanceClient.generate` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.router.client.InstanceClient.healthy` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.router.client.InstanceClient.server_info` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.router.engine.BackendPools` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.router.engine.BackendPools.validate` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.router.engine.RouterEngine` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.router.engine.RouterEngine.abort` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.router.engine.RouterEngine.backends` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.router.engine.RouterEngine.flush_cache` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.router.engine.RouterEngine.generate` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.router.engine.RouterEngine.health` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.router.engine.RouterEngine.info` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.router.engine.RouterEngine.load` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.router.engine.RouterEngine.shutdown` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |
| `superinfer.router.engine.RouterEngine.start` | hide | Concrete engine/worker plumbing; construction stays in build_runtime and clients use Engine. |

### `superinfer.server`

| Symbol | Verdict | Reason |
| --- | --- | --- |
| `superinfer.server.__main__.main` | hide | CLI, conversion or validation implementation; preserve external schema/route behavior behind retained entry points. |
| `superinfer.server.app.REQUEST_ID_HEADER` | hide | CLI, conversion or validation implementation; preserve external schema/route behavior behind retained entry points. |
| `superinfer.server.app.create_app` | keep | Surface contract or value shared across owners; retain its current semantics. |
| `superinfer.server.app.route_table` | hide | CLI, conversion or validation implementation; preserve external schema/route behavior behind retained entry points. |
| `superinfer.server.args.ENGINES` | hide | CLI, conversion or validation implementation; preserve external schema/route behavior behind retained entry points. |
| `superinfer.server.args.MODEL_ROLES` | hide | CLI, conversion or validation implementation; preserve external schema/route behavior behind retained entry points. |
| `superinfer.server.args.ServerArgs` | keep | Surface contract or value shared across owners; retain its current semantics. |
| `superinfer.server.args.build_parser` | hide | CLI, conversion or validation implementation; preserve external schema/route behavior behind retained entry points. |
| `superinfer.server.args.parse_args` | keep | Surface contract or value shared across owners; retain its current semantics. |
| `superinfer.server.args.validate` | keep | Surface contract or value shared across owners; retain its current semantics. |
| `superinfer.server.dryrun.Component` | hide | CLI, conversion or validation implementation; preserve external schema/route behavior behind retained entry points. |
| `superinfer.server.dryrun.DEEPINFER_DEFAULT_MAX_MODEL_LEN` | hide | CLI, conversion or validation implementation; preserve external schema/route behavior behind retained entry points. |
| `superinfer.server.dryrun.EP_CANDIDATES` | hide | CLI, conversion or validation implementation; preserve external schema/route behavior behind retained entry points. |
| `superinfer.server.dryrun.GB` | hide | CLI, conversion or validation implementation; preserve external schema/route behavior behind retained entry points. |
| `superinfer.server.dryrun.HBM_GB` | hide | CLI, conversion or validation implementation; preserve external schema/route behavior behind retained entry points. |
| `superinfer.server.dryrun.KERNEL_PACKAGES` | hide | CLI, conversion or validation implementation; preserve external schema/route behavior behind retained entry points. |
| `superinfer.server.dryrun.Layout` | hide | CLI, conversion or validation implementation; preserve external schema/route behavior behind retained entry points. |
| `superinfer.server.dryrun.Layout.gpus` | hide | CLI, conversion or validation implementation; preserve external schema/route behavior behind retained entry points. |
| `superinfer.server.dryrun.MemoryEstimate` | hide | CLI, conversion or validation implementation; preserve external schema/route behavior behind retained entry points. |
| `superinfer.server.dryrun.MemoryEstimate.fits` | hide | CLI, conversion or validation implementation; preserve external schema/route behavior behind retained entry points. |
| `superinfer.server.dryrun.MemoryEstimate.weight_bytes_per_gpu` | hide | CLI, conversion or validation implementation; preserve external schema/route behavior behind retained entry points. |
| `superinfer.server.dryrun.PLATFORMS` | delete | Unused tuple; CLI choices and profile table own the actual vocabulary. |
| `superinfer.server.dryrun.main` | hide | CLI, conversion or validation implementation; preserve external schema/route behavior behind retained entry points. |
| `superinfer.server.dryrun.port_memory` | hide | CLI, conversion or validation implementation; preserve external schema/route behavior behind retained entry points. |
| `superinfer.server.dryrun.run` | hide | CLI, conversion or validation implementation; preserve external schema/route behavior behind retained entry points. |
| `superinfer.server.dryrun.smallest_fitting_ep` | hide | CLI, conversion or validation implementation; preserve external schema/route behavior behind retained entry points. |
| `superinfer.server.dryrun.v41_memory` | hide | CLI, conversion or validation implementation; preserve external schema/route behavior behind retained entry points. |
| `superinfer.server.launch.Runtime` | keep | Surface contract or value shared across owners; retain its current semantics. |
| `superinfer.server.launch.build_runtime` | keep | Surface contract or value shared across owners; retain its current semantics. |
| `superinfer.server.protocol.AbortResponse` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.ApiFinishReason` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.AssistantMessage` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.ChatChoice` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.ChatChunkChoice` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.ChatCompletionChunk` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.ChatCompletionRequest` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.ChatCompletionResponse` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.ChatDelta` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.ChatMessage` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.ChatMessageOut` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.ChoiceLogprobs` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.CompletionChoice` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.CompletionLogprobs` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.CompletionRequest` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.CompletionResponse` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.ContentPart` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.DisaggregationParams` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.ErrorBody` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.ErrorResponse` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.FlushCacheResponse` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.FunctionCall` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.FunctionDefinition` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.GenerateChunk` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.GenerateRequest` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.GenerateResponse` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.HealthResponse` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.ImagePart` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.ImageUrl` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.JsonSchemaFormat` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.LoadInfo` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.ModelCard` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.ModelList` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.NamedFunction` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.NamedToolChoice` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.NativeFinishReason` | hide | CLI, conversion or validation implementation; preserve external schema/route behavior behind retained entry points. |
| `superinfer.server.protocol.NativeSampling` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.NativeTopLogprob` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.NativeUsage` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.ParallelInfo` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.PromptTokensDetails` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.ResponseFormat` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.ResponseFormatEbnf` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.ResponseFormatJsonObject` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.ResponseFormatJsonSchema` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.ResponseFormatRegex` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.ResponseFormatText` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.ServerInfo` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.SpeculationParams` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.SpeculationStats` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.StreamOptions` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.StructuredOutput` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.SystemMessage` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.TextPart` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.TokenLogprobEntry` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.Tool` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.ToolCall` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.ToolCallDelta` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.ToolMessage` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.TopLogprobEntry` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.Usage` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.UserMessage` | keep | Named HTTP schema or wire union used by the strict external contract. |
| `superinfer.server.protocol.api_finish_reason` | hide | CLI, conversion or validation implementation; preserve external schema/route behavior behind retained entry points. |
| `superinfer.server.protocol.delta_to_generate_chunk` | hide | CLI, conversion or validation implementation; preserve external schema/route behavior behind retained entry points. |
| `superinfer.server.protocol.native_sampling_to_spec` | hide | CLI, conversion or validation implementation; preserve external schema/route behavior behind retained entry points. |
| `superinfer.server.protocol.native_to_engine_request` | hide | CLI, conversion or validation implementation; preserve external schema/route behavior behind retained entry points. |
| `superinfer.server.protocol.speculation_spec` | hide | CLI, conversion or validation implementation; preserve external schema/route behavior behind retained entry points. |
| `superinfer.server.protocol.speculation_stats` | hide | CLI, conversion or validation implementation; preserve external schema/route behavior behind retained entry points. |
