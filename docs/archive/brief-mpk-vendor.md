# Worker brief — MPKVENDOR: bring Mirage MPK into our tree and make the backend real

Repo `~/projects/superinfer`, worktree cut from `main`. Read `docs/brief-common.md`.

## What exists on this machine already

- `~/projects/mirage-mpk` — `mirage-project/mirage`, branch `mpk`, cloned through the proxy. Read it,
  do not modify it.
- Our MPK engine: `superinfer/engine/mpk.py`, 252 lines, whose `_create_backend` raises on purpose.
  The Engine contract is already tested with an injected fake backend (34 tests).

## Owner's instruction

「尽可能抄就行不用引用」 and 「让 Codex 复原」 — copy what works, do not write attribution essays.

## Your job

1. **Vendor the working parts** into `third_party/mirage_mpk/`, keeping upstream paths so a reviewer can
   diff against `~/projects/mirage-mpk`:
   - `include/mirage/persistent_kernel/tasks/hopper/*.cuh` (6,402 lines: linear, linear_swapAB,
     moe_linear_swapAB, multitoken_paged_attention, rmsnorm, norm_linear, rotary_embedding, silu_mul,
     embedding, allreduce, smem_layout_tma, task_header)
   - `python/mirage/mpk/persistent_kernel.py` (3,622), `online_pinned_runtime.py` (384), `mpk.py` (515),
     `model_registry.py`, `models/` builders you actually need, `speculative.py`
   - one comment line at the top of each vendored file: source repo + branch + commit. Nothing more.
2. **Make `_create_backend` real**: it must construct the vendored runtime for a model that upstream
   supports (`qwen3` builder), map our `EngineRequest` to its submit/step/release calls, and keep the
   engine's capability differences explicit (batch 1, unified only, compiled-in sampling).
3. **Keep the seam**: no change to the `Engine` protocol, no new request fields. If a field is missing,
   write `docs/CHANGE-REQUESTS.md` and work around it.
4. **Prove what can be proven here** (no H200 on this box, one SM89 4070 Ti):
   - vendored files import cleanly (`python -c "import third_party.mirage_mpk..."`) where they do not
     require CUDA,
   - the backend constructs against a fake device and passes the existing Engine contract suite,
   - a dry-run path prints the plan: model, layers, tasks per layer, and the SM90 arch flags it would
     compile with (`compute_90a`),
   - the 34 existing MPK tests still pass.
5. Report honestly which steps need an H200 and the exact command for each.

## Constraints

- No downloads inside the worktree; the vendored tree comes from `~/projects/mirage-mpk` (read-only).
- Do not touch `vendor/` submodules. Do not break `scripts/gate.sh`.
- Disk is tight (33 GB): do not build Mirage's C++ if it needs more than a few GB; if a build is
  required to prove imports, say so and stop instead of filling the disk.

## Acceptance

```sh
scripts/gate.sh && .venv/bin/python -m pytest -q tests/server/kernels -k mpk
```

## Report

`docs/reports/mpk-vendor.md`: the vendor tree (files, LOC), what `_create_backend` now does, the dry-run
output, the H200-only steps with commands, and every upstream file you decided NOT to vendor with the
reason.
