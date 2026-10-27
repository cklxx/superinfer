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
  `superinfer/mpk/adapters/mirage/runtime/` and `superinfer/engine/_mirage.py`, which main does not have. Requests for files this lead
  does not own:
  - CR-V41LEAD-1, `docs/reports/mpk-vendor.md:35,71,133,149,220`: `scripts/check_vocabulary.py --known
    docs/reports/fact-lint.md` reports 5 new violations (1 under the model-family rule, 4 under the rule for the S-word) once the file is on the branch, so
    `scripts/gate.sh` stops at its vocabulary step on v41-mpk. Fix by rewording those lines, or by regenerating the
    known block in `docs/reports/fact-lint.md` at the platform merge. No rule should change.
  - CR-V41LEAD-2, `tests/server/kernels/test_mpk.py:697`: the skip reason reads "requires opt-in SM90 GPU, Qwen3
    checkpoint and built Mirage core". The V4.1 program's rule is that every device skip says "needs a device";
    proposed text: "needs a device: opt-in SM90 GPU, Qwen3 checkpoint and built Mirage core". Test body unchanged.
  - CR-V41LEAD-3, withdrawn: the builders moved to `superinfer/mpk/builders/`, so `superinfer/mpk/adapters/mirage/runtime/` is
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
* **KX-index_topk (`index_topk` on SGLang's DeepSeek-V4 top-k; docs/brief-kx-index_topk.md):** no `deepinfer/` edit
  made; the shipped path changes behind `superinfer.kernels.fused.topk.topk_remap`, the symbol deepinfer already imports.
  - CR-KXTOPK-1, `deepinfer/kernels.toml:239`: rename the option `triton_topk_remap` to `sglang_topk_v2_remap`, and the
    matching string in `deepinfer/model_executor/models/v4_modules/index_attn.py:629`; the kernel is no longer Triton.
    Point the import at `index_attn.py:631` to the same symbol (unchanged path) or to
    `superinfer.kernels.upstream.sglang_dsv4_topk` directly.
  - CR-KXTOPK-2, capability, `deepinfer/platform.py:241` and `deepinfer/kernels.toml:19,241`: the role now needs
    tvm-ffi (shipped with flashinfer) and nvcc at first call (JIT, cached under ~/.cache/tvm-ffi), not Triton. Split
    `index_topk`'s `requires` from `triton_fused_small` into a new `sglang_topk` capability checked as
    `("cuda_runtime", "superinfer.kernels.upstream.sglang_dsv4_topk", ("topk_transform_paged_v2",))`, so a box with
    Triton but no tvm-ffi falls back to `topk+convert_kv_index` instead of failing at the first decode step.
  - CR-KXTOPK-3, contract, `deepinfer/kernels.toml:233-245` comment: the fused output is the selected set, unordered
    (the unfused chain's `deep_select.topk(sorted_index=True)` returns it ascending); -1 still fills slots
    `[min(k, end), k)`. Sparse attention reads the slots as a set; the summation order inside it changes, so outputs
    match the unfused chain to rounding, not bitwise. Preconditions the Triton path did not have: `block_size`
    (`kv_cache.shape[1]`, `index_attn.py:600`) a power of two, `p_sum` row stride a multiple of 4 floats,
    `0 <= topk_lens <= p_sum.shape[1]` (Triton clamped `end` to the width).
  - CR-KXTOPK-4, warm-up: the first call compiles (about 10 s on SM89). It must happen before CUDA-graph capture;
    deepinfer's eager warm-up step does this if it runs the decode index path once.
  - CR-KXTOPK-5, packaging, `setup.py:88`: add `"superinfer.kernels.upstream.sglang_dsv4_topk": ["csrc/**/*.cuh",
    "include/**/*.h", "include/**/*.cuh", "NOTICE", "LICENSE"]` so a non-editable install ships the headers.
## Retired branch: v41-mpk (2026-10-25)
Its last four commits declared the batch-call symbols in `docs/interface-surface.yaml` and moved the builders to
`superinfer/mpk/_builders/`. Both are superseded: the freeze test that read the surface file is gone under the black-box
policy, and the builders now live in `superinfer/mpk/builders/` with the copied runtime in `superinfer/mpk/adapters/mirage/runtime/`.
The branch was deleted; its diff was 17 files, 83 insertions, 49 deletions.
## Retired branches: bb-tests, bb-shrink (2026-10-25)
Both were merged once and then kept receiving bookkeeping commits after the merge ("0 tests removed" tallies, a
duplicate-prefix guard in `tests/conftest.py`, small tweaks to two http tests). Diffs against main were 32 and 328 lines.
The branches were deleted to keep one branch alive; the guard they carried is not worth a second integration pass.
* **KX-decode_index (`decode_index` on the best public SM90 kernel; docs/brief-kx-decode_index.md):** no seam or
  request-field changes. `superinfer.kernels.indexer.paged_decode.triton_paged_mqa_logits` keeps its name and
  signature; it now dispatches to vLLM `6f51433` / SGLang `c00e7e1` ports in `superinfer/kernels/upstream/`
  (default `vllm`). With `triton_indexer` detected, SM90 already resolves `decode_index` to it for page 128 and
  for candidates at page 64; dense rows at page 64 resolve to DeepGEMM `sm90_fp8_paged_mqa_logits`.
  - CR-KXDI-1, `deepinfer/kernels.toml:174-184`: to make `decode_index` resolve to `triton_paged_mqa_logits` on
    every SM90 fact set, move the `triton_paged_mqa_logits` option (:180-184) above the SM90
    `fp8_fp4_paged_mqa_logits` option (:174-178). Apply only if the H200 run in docs/kernel-matrix-v41.md
    (decode_index row) shows the vLLM port at or below DeepGEMM's p50 on the dense page-64 shapes; otherwise
    keep the order and close this request.
  - CR-KXDI-2, `deepinfer/kernels.toml:18` and `:179` (text only): the
    `triton_indexer` text says "in-tree Triton indexer kernels"; `triton_paged_mqa_logits` is now vLLM's
    `_fp8_paged_mqa_logits_decode_kernel` adapted (SGLang `_fp4_index_logits_paged_kernel` port behind
    `variant="sglang"`). Suggested :179 text: "Any page size, dense or candidates; vLLM 6f51433 paged FP8 MQA
    logits adapted (superinfer/kernels/upstream/NOTICE); reads only the candidate keys, skips tiles past klen."
  - CR-KXDI-3, note for CR-TOX-3: both ports skip every tile whose columns are all past the device-side `klen`
    (no loads, no MMA), so the dense call's scan is bounded by `klen`; only the `-inf` stores span the full
    static width.
* **KX-ATTENTION (V4.1 `attention` on SM90; docs/brief-kx-attention.md, docs/kernel-matrix-v41.md):** no `deepinfer/`
  edits. The resolver already picks `flashinfer_mla_sparse_sm90` when `flashinfer.mla` imports; what ships beside it is
  `superinfer.kernels.attention.sparse_attention` over the copies in `superinfer/kernels/upstream/`.
  - CR-KXA-1, `deepinfer/model_executor/layers/attention_backend.py:15-16,268-331`: the SM90 prefill imports
    `flashinfer.mla` itself and builds its own page_size=1 page table (`flashinfer_page_table`,
    `flashinfer_sparse_attention`). Replace the prefill call at `:413-414` with
    `superinfer.kernels.attention.sparse_attention(query, kv_a_with_mqa, index_topk, softmax_scale, attn_sink,
    index_length, impl=...)`; same arguments and `(output, lse)` contract (base-e LSE, `-inf` on empty rows, sink
    folded as `sigmoid(lse - sink)`). Decode (`:478`, the captured `_FlashInferGraphState` path) stays as is: it
    reads the V4.1 FP8 records, which the entry point does not.
  - CR-KXA-2, `deepinfer/kernels.toml:69-73`: if the microbench names `flashmla` the prefill winner, add an option
    `flashmla_sparse_sm90` (`platforms=["sm90"]`, `requires=["flashmla_sparse_sm90"]`) ahead of
    `flashinfer_mla_sparse_sm90`, and a build capability in `deepinfer/platform.py:238-242`:
    `"flashmla_sparse_sm90": ("cuda_runtime", "superinfer.kernels.attention", ("sparse_attention",))` plus an
    import-time build check. Not proposed before a measurement.
  - CR-KXA-3, `deepinfer/kernels.toml:873` (`flashinfer.mla_sparse_sm90` probe row, `source`): name the pins this
    branch read: FlashInfer `beabf50` (v0.7.2.post1) and vLLM `4e59165`, not "FlashInfer ≥ 0.6.18".
* **KX-rope_cast (`rope_cast` on vLLM's kernel; docs/brief-kx-rope_cast.md):** no table or capability change is
  needed: `triton_rope_cast` still resolves on SM90 with `triton_fused_small`, whose probe symbols
  (`deepinfer/platform.py:241`, `norm_rope_cast`, `topk_remap`) are unchanged. Two comments go stale:
  - CR-KXRC-1, `deepinfer/kernels.toml:217-221`: the role's first option is no longer an in-tree fusion. Proposed
    wording for the `rope_cast` lines: "rope_cast: `_wv_and_o_proj`'s inverse RoPE + per_token_cast when attention
    is not the SM100 fused kernel, through vLLM's `fused_inv_rope_fp8_quant` (vllm-project/vllm@6f51433,
    superinfer/kernels/upstream/vllm). It writes FP32 scales only, hence packed_scales = false."
  - CR-KXRC-2, `docs/kernels-ranking.md:93` (outside this brief): the source column says in-tree
    `superinfer/kernels/fused/rope_cast.py`; it should name `vllm-project/vllm@6f51433`
    `vllm/models/deepseek_v4/common/ops/fused_inv_rope_fp8_quant.py`.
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
* **FIXSERVE (black-box serving tests; docs/archive/brief-fixserve.md):** no production code changed. Two requests:
  - CR-FIXSERVE-1, product, "MPK load refuses unused checkpoint tensors": `superinfer/mpk/builders/bind.py:76-77`
    (`BoundRuntime.load_weight`) raises `KeyError` for a tensor not in `ParameterMap.entries`, while
    `superinfer/engine/_safetensors.py:57` (`load_checkpoint`) streams every tensor of every shard header. The map
    reports the tensors no plan op reads in `unused_tensors`; for the project's own `weights --synthetic` checkpoint
    that is `attn.attn_sink`, `attn.kv_norm.weight`, `ffn.gate.bias_vl` and the six `hc_*` mixers per layer, so
    `--engine mpk` on that checkpoint (and on the release checkpoint, which stores the same names,
    docs/checkpoint-v41.md) fails at `engine.start()` with
    `KeyError: 'bound runtime: checkpoint tensor layers.0.attn.kv_norm.weight is not in the parameter map'`.
    Reproduce on CPU: `python -m superinfer.mpk.builders.weights --synthetic /tmp/v41 --layers 1 --experts 6`, set
    `"tokenizer_compatibility": "native"` in its config.json, then `SUPERINFER_MPK_RUNTIME=cpu` and start an
    `MPKEngine` on it. Suggested fix, one of: `load_checkpoint` skips names in `pmap.unused_tensors` (the backend
    holds the map), or `load_weight` ignores names listed there instead of raising. Until then
    `tests/mpk/test_serve_path.py` drops the unused names from its synthetic checkpoint's headers; once fixed that
    step should go.
  - CR-FIXSERVE-2, tests, `tests/mpk/test_bind.py` (outside this brief, not edited): all three cases pass alone and
    fail in `pytest tests`. `tests/mpk/_checkpoint.py::stub_weights` replaces
    `superinfer.mpk.builders.weights` only in `sys.modules`, but `test_v41_weights.py` imports the real module at
    collection, which sets the `weights` attribute on the package; `_mpk_v41.py:99`
    (`from superinfer.mpk.builders import weights`) reads that attribute, so the real mapper runs against the
    three-tensor fixture and refuses (`520 plan ops have no checkpoint tensor`). Rewriting them the same way as
    test_serve_path.py (real `write_synthetic` checkpoint, `stub_weights` deleted) clears the last 3 failures in
    `pytest tests`; it is blocked on CR-FIXSERVE-1 only for the header-trim step it would share.
* **MPKWIRE (glue ops with no SM90 task; superinfer/mpk/adapters/mirage/wire.py `UNWIRED_GLUE`):** 236 of 841 V4.1 plan ops
  cannot be wired. Each kind below needs four edits to copied or upstream code that this repo may not change:
  (1) a TaskType before `TASK_STATIC_TASK_END` (`superinfer/mpk/adapters/mirage/runtime/include/mirage/persistent_kernel/runtime_header.h:252`);
  (2) an impl header `superinfer/mpk/adapters/mirage/runtime/tasks/hopper/<task>.cuh`, plus its include in `tasks/hopper/task_header.cuh`;
  (3) the name → TaskType mapping in upstream mirage `src/kernel/graph.cc` and the emit branch in `src/kernel/task_register.cc`;
  (4) a `PersistentKernel` layer method that registers the name at target_cc 90 (`superinfer/mpk/adapters/mirage/runtime/persistent_kernel.py`).
  After that, `wire.GLUE_KERNELS` gains one entry and `wire.REGISTRARS` one function.
  - CR-WIRE-attend_split (40 ops): task `v41_sm90_sparse_mla_split`, split-KV MQA over the top-k gathered rows. Closest:
    `paged_attention_split_kv_layer` persistent_kernel.py:1437. It registers `paged_attention_split_kv_hopper` (:1523),
    which no tasks/hopper header implements, and it reads the paged cache, not selected rows.
  - CR-WIRE-attend_merge (40 ops): task `v41_sm90_sparse_mla_merge`. Closest: `paged_attention_split_kv_merge_layer`
    persistent_kernel.py:1527 (registers `paged_attention_split_kv_merge_sm100`, :1566). It needs an LSE from the split
    pass, so the plan's `partial` must carry one.
  - CR-WIRE-attn_inverse_rope (40 ops): a conjugate-RoPE task on the last `qk_rope_head_dim` lanes of each head of
    `attn_out`. Closest: `dflash_norm_rope_layer` persistent_kernel.py:1009 (registers `dflash_norm_rope`, :1030, with
    TASK_DFLASH_NORM_ROPE_SM100 only), which applies RMSNorm + forward NeoX RoPE.
  - CR-WIRE-router_topk (40 ops): an SM90 sqrtsoftplus + noaux_tc top-k router with correction bias, norm_topk_prob
    and routed_scaling_factor, writing fp32 `topk_weight`. Closest: `moe_topk_sigmoid_routing_layer`
    persistent_kernel.py:1997 (registers `moe_topk_sigmoid_sm100`, :2031). That task scores with sigmoid and its
    header is not in the Hopper build.
  - CR-WIRE-index_logits (38 ops): task `v41_sm90_index_logits_fp8`. No copied layer is close. The reference is
    `superinfer/mpk/builders/v41_attention.py:180` `_index_logits`.
  - CR-WIRE-index_topk (38 ops): task `v41_sm90_index_topk_merge`. No copied layer is close. The reference is
    `superinfer/mpk/builders/v41_attention.py:232` `index_topk`.

## CR-MPKRT-1: the MPK runtime becomes a pinned upstream dependency (2026-10-26)

`superinfer/mpk/adapters/mirage/runtime/` currently holds a copy of Mirage's Python tree, and we were building its native pieces by hand
(`cargo` for two crates, `cython_setup.py` for `_native/core`, plus header paths for cutlass and nlohmann). Two environment
mismatches proved this is the wrong shape: CUDA 13.4 collides with Mirage's `vector_types.h` (`dim3` redefined) and gcc
16.2.1 aborts CMake with `target_compile_features no known features for CXX compiler`.

Proposal: depend on upstream `mirage-project` at a pinned commit, installed with its documented `pip install -e . -v` inside
the toolchain its `docker/Dockerfile` pins (CUDA 12.x, gcc 12–14). `superinfer/mpk/adapters/mirage/runtime` becomes an adapter that imports
the installed package and asserts the pin; the copied tree and the hand-built `.so` files are deleted. The node image must
match that toolchain, and `S0.0` must verify `import mirage.mpk.persistent_kernel` before any GPU step.
