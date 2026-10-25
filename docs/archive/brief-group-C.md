# superinfer worker brief — group C: DeepInfer adapter

Read `docs/brief-common.md` first. Your section of `docs/parallel-plan.md` is the authority.

## Your job

Implement every task `T-C*`: `DeepInferEngine` (all `Engine` methods), `load_tokenizer`,
`run_engine_worker`, `engine_class_for_role`, `to_sampling_params`, `to_token_delta`,
`to_finish_reason`, and `_build_deepinfer` in `superinfer/server/launch.py`.

`deepinfer` is importable only inside `superinfer/engine/deepinfer_adapter.py` and inside tests
marked `@pytest.mark.gpu`. This box has no torch and no H200, so the CPU acceptance covers the
conversions, the IPC round trip against a fake worker process, and the T-A1 conformance suite
against a fake engine that implements the same conversions.

Group D's `DPRankPolicy` is merged into `main`; your worktree is cut from `a96d390` and does not
have it. Use the frozen signature from `docs/internal-api.md` and keep your tests free of group D's
imports.

Owner decisions that bind you: D-17 (force the unfused attention path from the adapter side with a
config flag inside `superinfer/`; if impossible, write a change request and make the flag raise a
clear error) and D-18 (precision is a profile field; the H200 dequant path is documented, not
claimed).

## Acceptance

```sh
scripts/gate.sh && .venv/bin/pytest -q tests/server/adapter && ! grep -rn 'NotImplementedError("group C")' superinfer/
```

## Report

`docs/reports/group-C.md`, per `docs/brief-common.md`.
