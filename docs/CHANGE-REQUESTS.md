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

* **MPKVENDOR (vendored Mirage MPK backend; docs/brief-mpk-vendor.md, docs/reports/mpk-vendor.md):** no seam
  or request-field changes.
  - CR-MPKVENDOR-1, `superinfer/models/registry.py` `ModelFamily`: add `QWEN3 = "qwen3"` (HF
    `architectures=["Qwen3ForCausalLM"]`, `model_type="qwen3"`). The only upstream MPK builder that compiles
    for SM90 in `online_pinned` mode is qwen3, but `launch._build_mpk` resolves the family through the
    registry, so `--engine mpk` cannot reach it. Workaround: construct `MPKEngine(MPKEngineConfig(...))` directly
    with the qwen3 family and `max_model_len` at most 4096, as the opt-in SM90 test does.

* **V41LEAD (V4.1-on-MPK lead, branch v41-mpk; docs/reports/v41-mpk.md):** v41-mpk carries the `mpk-vendor` merge
  (4 commits, 148 files), because the V4.1 builder, the kernel-name test and the serve path read
  `superinfer/mpk/runtime/` and `superinfer/engine/_mirage.py`, which main does not have. Requests for files this lead
  does not own:
  - CR-V41LEAD-1, `docs/reports/mpk-vendor.md:35,71,133,149,220`: `scripts/check_vocabulary.py --known
    docs/reports/fact-lint.md` reports 5 new violations (1 under the model-family rule, 4 under the rule for the S-word) once the file is on the branch, so
    `scripts/gate.sh` stops at its vocabulary step on v41-mpk. Fix by rewording those lines, or by regenerating the
    known block in `docs/reports/fact-lint.md` at the platform merge. No rule should change.
  - CR-V41LEAD-2, `tests/server/kernels/test_mpk.py:697`: the skip reason reads "requires opt-in SM90 GPU, Qwen3
    checkpoint and built Mirage core". The V4.1 program's rule is that every device skip says "needs a device";
    proposed text: "needs a device: opt-in SM90 GPU, Qwen3 checkpoint and built Mirage core". Test body unchanged.
  - CR-V41LEAD-3, withdrawn: the builders moved to `superinfer/mpk/builders/`, so `superinfer/mpk/runtime/` is
    upstream only again and both vendor-tree tests pass unchanged. `NOTICE` records the origin; the runtime is now maintained in place.
  - CR-V41LEAD-4, `docs/interface-surface.yaml`: `tests/server/test_interface_freeze.py::test_interface_freeze`
    fails on v41-mpk with 4 differences. Three come from V41SERVE and are spelled out in CR-V41SERVE-2:
    `MPKEngine.execute_step`, `RequestState`, `MPKEngineConfig.eos_token_ids`. The fourth comes from V41ORACLE:
    `lab.config.Experiment` gains `engine: str = 'deepinfer'` and `model_revision: str | None = None` (defaulted;
    `lab/configs/s3_mpk.yaml` and `lab/compare.py --rows` read them). The owner of the manifest declares all four
    at the platform merge. No code change is proposed.

* **V41INDEX (SM90 sparse attention for Mirage; docs/brief-v41-index.md, docs/mpk-v41-run.md):** no edits inside
  `deepinfer/`. The capability the Mirage path needs:
  - CR-V41INDEX-1, `deepinfer/kernels.toml` `[capabilities]` (after `flashinfer_mla_sparse`, line 17): add
    `mirage_sparse_mla_sm90 = "the SM90 Mirage tasks v41_sm90_{index_logits_fp8,index_topk_merge,sparse_mla_split,sparse_mla_merge} are built on a CUDA runtime"`.
  - CR-V41INDEX-2, `deepinfer/platform.py:238` `_BUILD_CAPABILITIES`: add
    `"mirage_sparse_mla_sm90": ("cuda_runtime", "superinfer.mpk.builders.v41_attention", ("sparse_mla_decode", "SM90_SPARSE_MLA_TASKS"))`.
    The module imports without a GPU (numpy only); `SM90_SPARSE_MLA_TASKS` is bound only when the device tasks
    load, so the capability is never detected from the import alone. Lead note: the module now lives under
    `superinfer/`, so this row would be a `deepinfer/` → `superinfer/` import, which `docs/vllm-seam.md` rule 4
    forbids. Do not apply it as written; the module needs a home below `deepinfer/` first, or detection by
    module name without importing it.
  - Not requested yet: a `deepseek_v4_1` attention option `mirage_sparse_mla_sm90` (`requires = ["mirage_sparse_mla_sm90"]`,
    ahead of `torch_sparse_attention`, `kernels.toml:74`). `attention_backend.py:443` `decode_mla_mqa_sparse` has no
    branch that could dispatch it, and the tasks do not exist; request it with that branch once they do.

* **V41SERVE (serve V4.1 through MPK; docs/brief-v41-serve.md, docs/mpk-v41-run.md):** no `deepinfer/` edits.
  - CR-V41SERVE-1, V41BUILD builder `superinfer/mpk/builders/deepseek_v4_1.py`: export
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


* **KX-candidate_index (`candidate_index` on an adapted public kernel; docs/brief-kx-candidate_index.md,
  docs/reports/kx-candidate_index.md):** the role still resolves to `triton_candidate_mqa_logits` on SM90 and the
  engine import path (`index_attn.py:399`) is unchanged; the symbol is now vLLM's Triton MQA-logits kernel
  (`vllm-project/vllm@6f51433838b858a9cd0478b2ffee4d2c610a1712`, `vllm/v1/attention/ops/rocm_aiter_mla_sparse.py`
  L542-692, Apache-2.0) adapted in `superinfer/kernels/upstream/vllm/`. Text inside `deepinfer/` that is now stale:
  - CR-KXCI-1, `deepinfer/kernels.toml:151`: "the in-tree Triton kernel scores just the candidate columns
    (docs/reports/index-idxc.md)" should read "vLLM's Triton MQA-logits kernel, adapted to the candidate columns
    (`superinfer/kernels/upstream/vllm/`, vllm `6f51433`), scores just the candidate columns".
  - CR-KXCI-2, `deepinfer/kernels.toml:18`: `triton_indexer` says "both in-tree Triton indexer kernels"; the candidate
    kernel is an upstream adaptation now, so "both Triton indexer kernels".
  - CR-KXCI-3, `deepinfer/kernels.toml:667`: the fallback cites `vllm/model_executor/layers/sparse_attn_indexer.py` as
    the "vLLM Triton indexer". At vllm `6f51433` that file runs DeepGEMM `fp8_fp4_mqa_logits` and only masks
    candidates in Triton (`:723-762`); the Triton logits kernel is `vllm/v1/attention/ops/rocm_aiter_mla_sparse.py:542`.
  - CR-KXCI-4 (conditional on the H200 microbench): if `dense_gather`
    (`superinfer.kernels.indexer.dense_gather.deepgemm_dense_candidate_mqa_logits`, DeepGEMM dense SM90 logits plus
    the engine's `gather_candidate_logits`) wins a shape regime, `kernels.toml:152` gains an SM90 option ahead of or
    after `triton_candidate_mqa_logits` with `probe = "deep_gemm.fp8_fp4_mqa_logits"`, `when = { index_dtype = ["fp8"] }`,
    and `index_attn.py:396-408` gains its dispatch branch (today it knows only the torch and triton names). No
    change until measured; the command is in docs/kernel-matrix-v41.md.


## Retired branch: v41-mpk (2026-10-25)

Its last four commits declared the batch-call symbols in `docs/interface-surface.yaml` and moved the builders to
`superinfer/mpk/_builders/`. Both are superseded: the freeze test that read the surface file is gone under the black-box
policy, and the builders now live in `superinfer/mpk/builders/` with the copied runtime in `superinfer/mpk/runtime/`.
The branch was deleted; its diff was 17 files, 83 insertions, 49 deletions.

## Retired branches: bb-tests, bb-shrink (2026-10-25)

Both were merged once and then kept receiving bookkeeping commits after the merge ("0 tests removed" tallies, a
duplicate-prefix guard in `tests/conftest.py`, small tweaks to two http tests). Diffs against main were 32 and 328 lines.
The branches were deleted to keep one branch alive; the guard they carried is not worth a second integration pass.
