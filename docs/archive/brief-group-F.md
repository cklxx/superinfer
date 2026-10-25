# superinfer worker brief — group F: PD disaggregation

Read `docs/brief-common.md` first. It carries the frozen-contract rules, the owner decisions, and
the report format. Your section of `docs/parallel-plan.md` is the authority on owned paths, items to
fill and must-not-touch.

## Your job

Implement every task `T-F*`: `LoopbackTransfer` over host buffers, `make_kv_transfer`, `mint_room`, `run_pd`, and the PD role hook wiring that group C consumes. Loopback is the only backend this round (D-1). `run_pd` is proven against two stub-engine instances whose PREFILL and DECODE roles the stub emulates.

## Acceptance command (must exit 0 before you report)

`scripts/gate.sh && .venv/bin/pytest -q tests/server/disagg && ! grep -rn 'NotImplementedError("group F")' superinfer/`

## Notes that are yours alone

- Work only in your worktree. `git status` on the main checkout must stay clean.
- The stubs of other groups keep raising `NotImplementedError("group <other>")`. Do not fill them.
- If your acceptance command exposes a defect in the round-1 skeleton, fix it inside your owned
  paths and record it under item 7 of the report.
