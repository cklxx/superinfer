# Change requests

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
