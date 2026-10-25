# Verify brief — V3: O4 operability: logging and PD

Read `docs/verify-protocol.md` first; it carries the evidence bar and the report shape.
Repo `~/projects/superinfer`; your worktree is cut from `main`. You change no source file.

## Scope

Grade O4 in `docs/okr.md`: structured logging, PD room lease, KV layout fingerprint, the three failure tests, and the capability self-report. Prove the logging by starting the server with `--log-format json`, sending one request, and pasting the actual JSON lines. Prove the PD items by running the disagg suite and by reading the failure tests to confirm they exercise a real subprocess where the doc claims one. Grade cross-node KV transport and prefix reuse as absent, and say what exactly blocks each. Acceptance: pytest -q tests/server/disagg tests/server/observability.

## Hard rules

- Every grade needs a command you ran here and its real output.
- No H200 on this machine: anything hardware-gated is unverified, never 完成.
- If you find a defect, record it under "Why not higher" with file:line. Do not fix it.
- Commit only your report under `docs/verify/`.
