- **LOG-CR1 — logging configuration (A/C/D):** `ServerArgs` has `log_level` but
  no `log_format`. Propose a defaulted `log_format="text"` field for launchers
  that configure structured logging. The LOG brief authorizes the CLI flag;
  the frozen dataclass remains unchanged pending cross-group sign-off. The
  executable reads this CLI-only option from argparse's namespace separately.
  No Engine, IPC, HTTP schema, or other frozen signature/field changes.

* **SM90 / D-19 compatibility extensions:** Record edits outside the task's initial
  allowlist before implementation: `deepinfer/model_executor/models/v4_modules/hc.py`
  (profile-gated mega-mHC), `engram.py` (profile-owned CUDA host views),
  `deepinfer/model_executor/model_metadata_utils.py` and `deepinfer/worker/cache_engine.py`
  (profile-consistent FP8 index cache allocation),
  `deepinfer/model_executor/layers/attention_backend.py` (portable sparse attention
  over the existing V4.1 FP8 cache, including sinks and extra SWA/CA slots), and
  `deepinfer/model_executor/models/deepseek.py` (accurate precision logging).
  CPU tests must pin existing SM100 behavior for each extension. No frozen Engine
  seam, native code, dependency pin or vendor file changes are proposed.
  SM90 validation/report additions live in `tests/server/sm90/` and
  `docs/reports/group-SM90.md`. These do not change any frozen interface.
* **SM90 attention import boundary:** also edit
  `deepinfer/model_executor/input_metadata/input_metadata.py` and `dflash.py` to
  obtain the schedule type from the selected attention backend. The portable
  profile must not import the SM100-only FlashMLA extension to create unused
  scheduling objects. SM100 keeps its original FlashMLA schedule class.

* **ORT (orthogonality round, lead-approved; design in `docs/ortho.md`):**
  - CR-ORT-1: new data file `deepinfer/kernels.toml`, the one kernel table, read with stdlib
    `tomllib` (no new dependency). `setup.py` gains `package_data={"deepinfer": ["kernels.toml"]}`
    so a wheel carries it. No code in this file.
  - CR-ORT-2: ORT-C re-edits the six SM90 extension files already recorded above (`hc.py`,
    `engram.py`, `model_metadata_utils.py`, `cache_engine.py`, `attention_backend.py`,
    `deepseek.py`), and also `index_attn.py:358,412` (`PLATFORM.is_npu`). The edits are limited to
    replacing `PLATFORM.precision_profile.*` / `is_npu` reads with `PLATFORM.profile.{precision,kernels,cache,platform}`.
    SM100 decisions stay identical, pinned by `tests/server/sm90` (expected values unchanged) and
    by the old==new parity test that is green before the old object is deleted.
  - CR-ORT-3: `tests/server/sm90` keeps its expected values. Only the way a test injects the
    profile changes (`precision_profile=` → `profile=`).

* **BOOT-V3 (stage telemetry):** `queue_ms` cannot include engine-internal scheduler wait and
  `handoff_ms` stays null off the unified role, because the frozen Engine seam (`TokenDelta`,
  `EngineLoad`) carries no per-request scheduler-admission or KV-transfer start/end timestamps;
  a seam change (e.g. optional `scheduled_time` / `handoff_ms` on the first `TokenDelta`) is
  needed to split `prefill_ms` and fill `handoff_ms`. No seam was changed.
* BOOT-ENG: `deepinfer/model_executor/models/v4_modules/engram.py` `gather_sf` / `EngramRuntime.allocate` gather FP32 1x`granularity` Engram scales unpacked with `num_sf_packs = n_embed_per_head // granularity` when `precision.packed_scales` is false — profile-gated, SM100 unchanged.
* BOOT-ENG: `deepinfer/model_executor/models/v4_modules/containers.py` `prepare_meta_fp8` Engram width assertion uses `4 * block` only with packed scales and `block` (= granularity) otherwise — profile-gated, SM100 unchanged.
* **BOOT-BENCH:**
  - CR-BENCH-1: `tests/server/test_engine_seam.py::test_only_adapter_and_worker_ports_import_deepinfer` should also
    allow `superinfer/bench/kernels.py`. The offline kernel harness (M1/M2) must call deepinfer's own
    `quantize_sm90_weight` and `attention_backend.decode_mla_mqa_sparse`; it never runs in the HTTP process. Until
    then it reaches deepinfer through one `importlib` helper (`kernels._deepinfer`), which the AST check does not see.
    **Approved by the boot lead:** the seam test now allowlists `superinfer/bench/` and the `importlib` helper is
    deleted; bench imports deepinfer inside functions only (`test_no_module_level_heavy_imports` still guards it).
* BOOT-DRY: `superinfer/server/dryrun.py` needs DeepInfer's V4.1 precision/kernel resolution, but `tests/server/test_engine_seam.py` allows deepinfer imports only in the adapter and `superinfer/models/ports/`; worked around with `native_precision`/`native_kernels` in `superinfer/models/ports/h200.py` (owned). Lead may instead add `dryrun.py` to the seam allowlist and inline them.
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
