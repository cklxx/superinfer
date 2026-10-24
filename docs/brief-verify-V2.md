# Verify brief — V2: O2 models plus O3 kernels and precision

Read `docs/verify-protocol.md` first; it carries the evidence bar and the report shape.
Repo `~/projects/superinfer`; your worktree is cut from `main`. You change no source file.

## Scope

Grade O2 (three model families) and O3 (kernel table, probe, SM90 precision conversion) in `docs/okr.md`. For O3 run `python -m superinfer.kernels.probe` and check the row count against `deepinfer/kernels.toml`; state plainly that every row is no_device here and that this proves routing, not kernel execution. For the SM90 precision path, read `deepinfer/platform.py` and `hugging_face/weights.py` and grade by code completeness: which conversions exist, which raise. For O2, verify `resolve_family` against the three real config.json fixtures and confirm the layer plans by running the plan tests. Acceptance: pytest -q tests/server/models tests/server/sm90 tests/server/kernels.

## Hard rules

- Every grade needs a command you ran here and its real output.
- No H200 on this machine: anything hardware-gated is unverified, never 完成.
- If you find a defect, record it under "Why not higher" with file:line. Do not fix it.
- Commit only your report under `docs/verify/`.
