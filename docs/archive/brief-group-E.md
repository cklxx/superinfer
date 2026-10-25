# superinfer worker brief — group E: model families

Read `docs/brief-common.md` first. Your section of `docs/parallel-plan.md` is the authority.

## Your job

Implement every task `T-E*`: `resolve_family` over checked-in `config.json` fixtures, the
`ModelSpec` facts still marked `TODO(research)`, and the GLM-5.3-Flash and Kimi-K3 model ports.

Owner decision D-2: `deepinfer/` is never edited and no files are added there. The ports live in
`superinfer/models/ports/`, are imported only by the engine worker process, and that directory is
added to the deepinfer-import allowlist in `tests/server/test_engine_seam.py`. That allowlist change
is a seam change: write it to `docs/CHANGE-REQUESTS.md` and make it, because D-2 already says yes.

Owner decision D-4, verified from both checkpoints' `config.json`:
`KimiK3ForConditionalGeneration` / `kimi_k3`, and `Glm5NextForConditionalGeneration` / `glm5_next`.
Cite that as the source in a comment.

The layer plans are the CPU-testable part and must be exact: GLM-5.3-Flash 45 layers = 34 KDA + 11
sparse MLA; Kimi-K3 93 layers = 69 KDA + 24 gated MLA + 1 dense. Take the remaining numbers from
`docs/kernels.md` and `docs/research/`, and mark what you cannot settle `TODO(h200)`.

## Acceptance

```sh
scripts/gate.sh && .venv/bin/pytest -q tests/server/models
```

## Report

`docs/reports/group-E.md`, per `docs/brief-common.md`, plus the exact `TODO(h200)` list.
