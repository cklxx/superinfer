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
