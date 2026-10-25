# Worker brief — CX-CONV: the convergence round (reassigned; the previous attempt produced nothing)

Repo `~/projects/superinfer`, worktree cut from `main`. Read `docs/brief-convergence.md` — it is your
full specification. This note only restates what must exist on disk when you finish.

Deliverables, all of them, no substitutes:

1. `docs/convergence.md` — the six-noun model (Surface, Engine, Request path, State, Hardware profile,
   Experiment), each with its public symbols, invariants, allowed imports and forbidden knowledge.
2. `docs/interface-census.md` — public symbol counts per package and a keep / merge / hide / delete
   verdict per symbol with a one-line reason, plus the totals line.
3. `docs/interface-surface.yaml` — the frozen keep set, with the rule in its header: a new interface
   must delete at least two existing ones or it is refused.
4. `tests/server/test_interface_freeze.py` — the guard: fails on an undeclared public symbol, on a
   changed signature, on a vanished declared symbol. Show it failing on a deliberately added symbol
   and passing on the real tree, both pasted.
5. `docs/convergence-plan.md` — ordered items with owned symbols, LOC and acceptance command, for the
   integrator to execute later. Do not execute them.
6. `docs/mpk-inside-the-seam.md` — how MPK evolves inside the frozen `Engine` protocol: methods it may
   implement, the single internal backend boundary with its exact signature, capability differences as
   data, and the four things it must never do.

Do not add features. Do not delete code. `scripts/gate.sh` must stay green.

## Report

`docs/reports/cx-conv.md`: the census counts, the keep/merge/hide/delete split, the guard's two runs,
and the one place the six-noun model does not fit.
