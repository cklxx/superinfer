# superinfer worker brief — group A: HTTP layer and protocol

Read `docs/brief-common.md` first. It carries the frozen-contract rules, the owner decisions, and
the report format. Your section of `docs/parallel-plan.md` is the authority on owned paths, items to
fill and must-not-touch.

## Your job

Implement every task `T-A*` so the 8 routes answer for real against `StubEngine`, and so the engine conformance suite exists and passes. The OpenAI routes need group B's `TokenizerManager`; until it exists in your worktree, code against its frozen signature from `docs/internal-api.md` and keep those two tests marked `@pytest.mark.seam`.

## Acceptance command (must exit 0 before you report)

`scripts/gate.sh && .venv/bin/pytest -q tests/server/http && ! grep -rn 'NotImplementedError("group A")' superinfer/`

## Notes that are yours alone

- Work only in your worktree. `git status` on the main checkout must stay clean.
- The stubs of other groups keep raising `NotImplementedError("group <other>")`. Do not fill them.
- If your acceptance command exposes a defect in the round-1 skeleton, fix it inside your owned
  paths and record it under item 7 of the report.
