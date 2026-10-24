D-CR1 — `GenerateChunk.usage` / `TokenDelta.cached_tokens`: the frozen native SSE contract sends
usage only on the terminal chunk, while the Engine seam requires `cached_tokens` on the first delta.
A streaming router cannot translate a nonzero cache hit accurately without buffering the whole
response and losing incremental delivery. Proposal: permit native usage on the first chunk as well
as the terminal chunk; affected owners/consumers A, D, B and F must sign off before any seam change.
No frozen files changed here: D supports zero-cache streaming, accepts early metadata if supplied,
and raises a clear RuntimeError when nonzero cache usage first arrives after the first delta rather
than silently report zero.

F-CR1 — `KVLayout` lacks pool strides and a separate state pointer, and `KVTransferBackend` has no
read channel for `KVExport` metadata; C/F consumers need an approved layout/metadata extension for
heterogeneous device pools. D-1 workaround: one packed host arena (all blocks, then all state
slots), with role adapters encoding first-token/continuation metadata in the transferred opaque
payload. Frozen signatures are unchanged.

- **C-1 — native prefix ownership bridge (C/D/E, owner approval required):** `run_engine_worker(config, dp_rank, addresses)` can use the frozen `PrefixIndex` API unchanged, but `csrc/engine/pybind_sequence.cpp` does not expose `Sequence.cache.block_table`, and Python has no exact recurrent-checkpoint ownership/restore bridge. `Scheduler.fork_seq` and `BlockManager.pin_blocks` exist, but cannot safely retain/restore an arbitrary indexed prefix with the available metadata. Request an owner-approved native binding/retention bridge that exposes block tables and checkpoint ownership before C wires reuse; do not change `Engine` or `PrefixIndex`. No native files were edited. The current adapter retains no prefixes, reports zero cached tokens, returns zero from flush, and raises a clear error for `SUPERINFER_PREFIX_CACHE=1`.

- **C-2 — PD device layout and first-token metadata (C/F/D, owner approval required):** `engine_class_for_role(role, kv_transfer)` cannot safely implement real PD with the current Python bindings and frozen `KVTransferBackend`: sequence block tables are unavailable (C-1), no registered `KVLayout` is exposed for each CP worker's device pools, and `pull()`/`poll()` do not return the prefill `KVExport` descriptor/first sampled token needed for decode's first delta. Loopback is documented as same-process, while the adapter spawns separate DP processes. Request an owner-approved device-layout/retention bridge plus a process-safe loopback metadata exchange (for example, a reviewed `describe(room) -> KVExport` backend addition); any backend seam change requires F and consuming-group sign-off with code/docs/tests together. The adapter refuses PD before loading weights; role subclasses expose the hooks and descriptor conversions but do not claim functioning transfer.

- **C-3 — import-guard traversal defect (A; test-only request):** `tests/server/test_engine_seam.py::test_no_module_level_heavy_imports` says function-local imports are allowed, but walks every descendant of each top-level function, rejecting lazy imports too. Request that A skip function bodies when checking module-level imports, while keeping the adapter-only import guard. C works around this with function-local `import_module()` calls; importing any superinfer module still loads no torch/DeepInfer. No A-owned test was changed.

* **E / D-2, approved by owner in the group-E brief:** Extend the deepinfer-import allowlist
  in `tests/server/test_engine_seam.py` from `superinfer/engine/deepinfer_adapter.py` to also
  permit `superinfer/models/ports/`. No module-level heavy imports are permitted, and runtime
  port registration is restricted to the spawned worker. This lets the C adapter register E's
  models in memory without editing `deepinfer/` or its model registry file. Affected owners and
  consumers: A (import guard), C (worker registration), E (ports). The approval is D-2 itself;
  the import guard and `docs/internal-api.md` are updated together with the port code.
  The same change corrects the guard's AST traversal: it previously descended into function
  bodies and rejected the lazy worker imports that its own docstring and D-2 require. Module,
  class and conditional import bodies remain checked; a regression test covers each case.

* **E / C integration, pending H200:** `deepinfer.hugging_face.config.load_model_config` rejects
  every model_type except `deepseek_v41` and builds V4.1-specific config/metadata/cache layouts.
  Port registration alone cannot run GLM/Kimi. C must supply family config/metadata/cache and
  a checkpoint/kernel runtime factory from the worker side, cooperating with G; no changes to
  frozen Engine signatures or `deepinfer/` are proposed. Keep both new families'
  `engine_architecture=None` until this path and the numerical/serving checks work.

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
