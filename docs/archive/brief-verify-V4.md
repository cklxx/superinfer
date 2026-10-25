# Verify brief — V4: O5 orthogonality plus O6 MPK

Read `docs/verify-protocol.md` first; it carries the evidence bar and the report shape.
Repo `~/projects/superinfer`; your worktree is cut from `main`. You change no source file.

## Scope

Grade O5 (three axes, one kernel table, drift tests) and O6 (MPK engine and audit) in `docs/okr.md`. For O5, read the drift tests and state exactly what they assert; run `grep -rn PLATFORM.is_gpu deepinfer/model_executor/models/v4_modules/` and report the count. For O6, confirm with grep that no source calls Mirage and that `_create_backend` raises. Acceptance: pytest -q tests/server/kernels tests/server/sm90, plus the ortho tests if they exist.

## Hard rules

- Every grade needs a command you ran here and its real output.
- No H200 on this machine: anything hardware-gated is unverified, never 完成.
- If you find a defect, record it under "Why not higher" with file:line. Do not fix it.
- Commit only your report under `docs/verify/`.
