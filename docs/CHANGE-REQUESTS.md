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

* **V41INDEX (SM90 sparse attention for Mirage; docs/brief-v41-index.md, docs/mpk-v41-run.md):** no edits inside
  `deepinfer/`. The capability the Mirage path needs:
  - CR-V41INDEX-1, `deepinfer/kernels.toml` `[capabilities]` (after `flashinfer_mla_sparse`, line 17): add
    `mirage_sparse_mla_sm90 = "the SM90 Mirage tasks v41_sm90_{index_logits_fp8,index_topk_merge,sparse_mla_split,sparse_mla_merge} are built on a CUDA runtime"`.
  - CR-V41INDEX-2, `deepinfer/platform.py:238` `_BUILD_CAPABILITIES`: add
    `"mirage_sparse_mla_sm90": ("cuda_runtime", "third_party.mirage_mpk.builders.v41_attention", ("sparse_mla_decode", "SM90_SPARSE_MLA_TASKS"))`.
    The module imports without a GPU (numpy only); `SM90_SPARSE_MLA_TASKS` is bound only when the device tasks
    load, so the capability is never detected from the import alone. Needs the repository root on `sys.path`
    (`third_party` is a namespace package).
  - Not requested yet: a `deepseek_v4_1` attention option `mirage_sparse_mla_sm90` (`requires = ["mirage_sparse_mla_sm90"]`,
    ahead of `torch_sparse_attention`, `kernels.toml:74`). `attention_backend.py:443` `decode_mla_mqa_sparse` has no
    branch that could dispatch it, and the tasks do not exist; request it with that branch once they do.
