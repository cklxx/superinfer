* **EINSUM (SM90 absorb einsum, indexer roles):** edits inside `deepinfer/`, recorded before commit:
  - `deepinfer/kernels.toml`: `absorb_einsum` gains an SM90 `fp8_einsum_bf16_out` row gated on
    `packed_scales = [false], granularity = [128]`; `torch_bf16_einsum` is deleted (no platform selects it). The
    FP4 indexer options drop `sm90`, the non-MX FP8 ones drop `sm100` (DeepGEMM `1fc9c66` `csrc/apis/attention.hpp:24,32`).
    Probe rows `deep_gemm.fp8_einsum` / `fp8_fp4_mqa_logits` / `fp8_fp4_paged_mqa_logits` list architecture 90.
  - `deepinfer/model_executor/models/v4_modules/attn.py`: the two `torch_bf16_einsum` branches are deleted; the
    `deep_gemm.fp8_einsum` recipe is `(1, gran, gran)` without packed scales (SM90 FP32 128x128 weight SFs),
    `(1, 1, gran)` otherwise — SM100 and Ascend unchanged.
  - `superinfer/kernels/probe.py` reaches the resolver through `superinfer/models/ports/h200.py::kernel_sets`
    (the BOOT-DRY workaround for `tests/server/test_engine_seam.py`). No frozen seam or vendor pin changes.

* **SPEC (speculation on the surface; docs/brief-spec.md):**
  - CR-SPEC-1, `EngineRequest`: add `speculation: SpeculationSpec | None = None`, with
    `SpeculationSpec(draft_tokens: int)` (`None` = engine policy). No existing field can carry it:
    `SamplingSpec` describes the output distribution and draft-and-verify is lossless, so a draft
    length is an execution policy, not a sampling parameter; `DisaggSpec` is PD-only and
    `arrival_time` is a timestamp. Nothing else on the request is free-form.
  - CR-SPEC-2, `TokenDelta`: add `drafted_tokens: int = 0` and `accepted_tokens: int = 0`, the draft
    positions the target model verified in the step(s) this delta covers, and how many of them it
    accepted. Summed per request by the server. No existing field can carry them: `token_ids` holds
    the *emitted* ids (accepted drafts plus the bonus token, cut at a stop or the budget), so a
    rejected draft leaves no trace in it and the drafted count is unrecoverable; `prompt_tokens` and
    `cached_tokens` are first-delta-only prompt facts.
  - CR-SPEC-3, `UsageCounts` (manager seam): add the same two defaulted counters, so the OpenAI
    routes report what `/generate` reports. `GenerationEvent.usage` is the only terminal channel.
  - All three are defaulted, so every existing constructor call and pickle over the ZMQ seam is
    unchanged. DeepInfer's draft length stays process-wide (`DEEPINFER_USE_NEXTN_DECODE`); the
    adapter rejects a request-level value that differs instead of ignoring it.

* **TOX (small-kernel toxicity; docs/brief-tox.md, docs/reports/toxicity.md):** no seam changes. Three of the
  five fusion targets need one dispatch line each inside `deepinfer/` (decision D-2), so they are recorded here
  instead of edited:
  - CR-TOX-1, `deepinfer/model_executor/layers/attention_backend.py` `decode_mla_mqa_sparse` (SM90 branch):
    a graph-capturable SM90 sparse decode option ahead of `torch_sparse_decode`. Captured decode keeps the
    torch path today because `flashinfer_sparse_decode` plans on the host; that path is 62 kernels per layer.
  - CR-TOX-2, `deepinfer/model_executor/models/v4_modules/hc.py` `_hc_fused_post_pre` / `_hc_pre`: a third
    `mhc` role option for `hc_shifted=True` that calls a fused post+apply_mix+RMSNorm+cast kernel and a fused
    reduce+split+sinkhorn kernel (7 launches per sub-layer to 3), selected through `PLATFORM.profile.kernels["mhc"]`.
  - CR-TOX-3, `deepinfer/model_executor/models/v4_modules/index_attn.py` `_compute_decode_p_sum`: the SM90
    `decode_index` torch branch builds candidate blocks over `block_tables.shape[1]`, so layer 20 (C1, index
    page 128) scans `max_model_len` every step. The `decode_index` option that replaces it (IDXD) must bound
    its scan by the device-side `klen`, keeping shapes static for CUDA graphs.

* **V41SERVE (serve V4.1 through MPK; docs/brief-v41-serve.md, docs/mpk-v41-run.md):** no `deepinfer/` edits.
  - CR-V41SERVE-1, V41BUILD builder `third_party/mirage_mpk/builders/deepseek_v4_1.py`: export
    `bind_runtime(plan, *, device: int, max_batch_size: int, max_model_len: int) -> runner` next to
    `build_v41_graph`. The runner is synchronous and owns its device buffers:
    `load_weight(name, dtype, shape, data: memoryview)` (copy once to the device, keep no reference to `data`),
    `prefill(slot, input_ids) -> logits[vocab]`, `decode(slots, token_ids, positions) -> logits rows aligned with
    slots`, `free(slot)`, `close()`. Nothing today executes a GraphPlan: the vendored Mirage runtime
    (`superinfer/engine/_mirage.py` on main) is Qwen3-only and per-request. `superinfer/engine/_mpk_v41.py`
    calls exactly this interface and refuses in one line while it is missing.
  - CR-V41SERVE-2, `docs/interface-surface.yaml` (lead declares at merge; workers do not edit it):
    `superinfer.engine.mpk.MPKEngine.execute_step` — `async def (self, batch: list[RequestState]) -> list[TokenDelta]`;
    `superinfer.engine.mpk.RequestState` — `class(); @dataclass(eq=False, slots=True); request: EngineRequest =
    <required>; prompt_tokens: int = <required>; budget: int = <required>; token_ids: list[int] =
    field(default_factory=list); aborted: bool = False; pending: asyncio.Future | None = None; cleanup:
    asyncio.Task | None = None`; `superinfer.engine.mpk.MPKEngineConfig` gains `eos_token_ids: tuple[int, ...] = ()`.
    All three are verdict `hide` like the rest of `engine.mpk`. The brief names the first two; the third carries
    the tokenizer's EOS ids to greedy sampling of logits rows. Two deletions to offset them: none proposed here.
  - CR-V41SERVE-3, merge note: main's `a9ef041` (mpk-vendor) also edits `_create_backend` and adds `_Unsupported`
    in `superinfer/engine/mpk.py`. Keep this branch's `_Unsupported` (same name and meaning), route
    `deepseek_v4_1` to `_mpk_v41.V41Backend`, and every other family to main's `_mirage._MirageBackend`; it is a
    per-request `step()` backend and runs unchanged through `_StepAdapter`.
