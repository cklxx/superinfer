# Verify brief — V1: O1 service layer plus public API end to end

Read `docs/verify-protocol.md` first; it carries the evidence bar and the report shape.
Repo `~/projects/superinfer`; your worktree is cut from `main`. You change no source file.

## Scope

Grade O1 in `docs/okr.md`: the 8 routes, groups A/B/D/F work, structured logging, the integration fix, and the request-validation rules. Then run the full public-API check: all 8 routes, streaming, and at least 4 negative cases (n>1, unknown model, malformed body, abort of an unknown id). Paths to inspect: superinfer/server/, superinfer/managers/, superinfer/balance/, superinfer/router/, superinfer/disagg/, superinfer/observability/. Acceptance: scripts/gate.sh, plus pytest -q tests/server/http tests/server/text tests/server/router tests/server/disagg tests/server/observability.

## Hard rules

- Every grade needs a command you ran here and its real output.
- No H200 on this machine: anything hardware-gated is unverified, never 完成.
- If you find a defect, record it under "Why not higher" with file:line. Do not fix it.
- Commit only your report under `docs/verify/`.
