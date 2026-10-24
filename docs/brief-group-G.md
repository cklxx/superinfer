# superinfer worker brief — group G: kernels and MPK

Read `docs/brief-common.md` first. It carries the frozen-contract rules, the owner decisions, and
the report format. Your section of `docs/parallel-plan.md` is the authority on owned paths, items to
fill and must-not-touch.

## Your job

Implement every task `T-G*`: `superinfer.kernels.probe` (prints one row per `Probe key` in `docs/kernels.md`, `no_device` on this box), and `MPKEngine` behind the frozen `Engine` seam plus `_build_mpk`. `MPKEngine` must pass the engine conformance suite using a deterministic fake device backend; it must not require Mirage, CUDA or a model to pass its CPU tests. Also settle every `TODO(research)` cell in `docs/kernels.md` that can be settled from the two research reports in `docs/research/`, and leave the rest marked.

## Acceptance command (must exit 0 before you report)

`scripts/gate.sh && .venv/bin/python -m superinfer.kernels.probe && .venv/bin/pytest -q tests/server/kernels && ! grep -rn 'NotImplementedError("group G")' superinfer/`

## Notes that are yours alone

- Work only in your worktree. `git status` on the main checkout must stay clean.
- The stubs of other groups keep raising `NotImplementedError("group <other>")`. Do not fill them.
- If your acceptance command exposes a defect in the round-1 skeleton, fix it inside your owned
  paths and record it under item 7 of the report.
