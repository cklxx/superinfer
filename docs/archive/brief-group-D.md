# superinfer worker brief — group D: balancing, prefix index, router

Read `docs/brief-common.md` first. It carries the frozen-contract rules, the owner decisions, and
the report format. Your section of `docs/parallel-plan.md` is the authority on owned paths, items to
fill and must-not-touch.

## Your job

Implement every task `T-D*`: the four policies, `chain_hashes`, `PrefixIndex`, `BackendPools.validate`, `RouterEngine`, `InstanceClient`, `_build_router`. Router tests spawn real `python -m superinfer.server --engine stub` processes on free ports and drive them through a `--engine router` instance. Group A's routes may still be stubs in your worktree; use `/health`, `/server_info` and `/v1/models`, which work today.

## Acceptance command (must exit 0 before you report)

`scripts/gate.sh && .venv/bin/pytest -q tests/server/balance tests/server/cache tests/server/router && ! grep -rn 'NotImplementedError("group D")' superinfer/`

## Notes that are yours alone

- Work only in your worktree. `git status` on the main checkout must stay clean.
- The stubs of other groups keep raising `NotImplementedError("group <other>")`. Do not fill them.
- If your acceptance command exposes a defect in the round-1 skeleton, fix it inside your owned
  paths and record it under item 7 of the report.
