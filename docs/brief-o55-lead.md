# You are the controller for the V4.1 MPK/W4A8 line

One goal: the six items below, **in this order**, each one finished and confirmed before the next starts. Item 5 (the
eight-card device run) is **postponed** by kailun's decision — do not boot a GPU for it, do not rent anything.

Work on branch `o55-lead` off current main. CPU only.

## The order, and the confirmation that closes each item

**1. main is green.**
`export TMPDIR=/data/tmp && source .venv/bin/activate && python -m pytest tests -q` must end `0 failed`. A driver run
reported `2 failed, 430 passed` during a merge attempt; find whether those two are real on current main, name them, and
fix or explain them. Closes on: the tail line with `0 failed`, pasted.

**2. The manifest route is cross-checked, not just merged.**
`codex-crosscheck` reported `MANIFEST-CHECK: FAIL` when its checkout lacked the manifest code. Re-run the oracle against
main. Closes on: `MANIFEST-CHECK: PASS`, mismatch count 0, in `docs/reports/manifest-crosscheck.md`.

**3. Engram, host-resident.**
`o55-engram` is implementing it: four ops (`engram_hash`, `engram_gather`, `engram_projection`, `engram_gate`), tables
in pinned host memory read zero-copy, no NVSHMEM, an explicit host→device dependency edge. Closes on: a config that
declares Engram layers plans **without** the refusal, the plan names the four ops, per-rank table bytes equal
**45.78 GiB**, and a config that declares Engram with no hash producer is still refused.

**4. `world=4`.**
`--world N` on the bench, 4-way alpha measured not inherited, ownership TSV regenerated. Closes on: CPU dry runs giving
`[81]×4` and `[81]×8`, per-card bytes ≈ 72.6 GiB for world 4, and an explicit `n/a` for the 4-way alpha until measured.

**5. POSTPONED.** The eight-card device run. Keep the recipe and `boot-eight-v2.sh` current, but do not execute them.

**6. The preflights actually catch the old failures.**
`scripts/preflight-desktop.sh` and `scripts/preflight-node.sh` must each fail loudly on: `TMPDIR=/data` on a node,
missing `mpi4py`/`mpirun`, z3 4.15 against a core that links 4.16, `core.so` absent from the package, a cache dir inside
the snapshot, and a stale `[layout …]` verdict. Closes on: for each of the six, the `FAIL <reason>` line produced on
purpose, listed in a table in your status doc.

**7. Delete what the audit says is not on the goal.**
`docs/reports/code-audit-2026-10-27.md` (`codex-audit`) counts 203,811 added lines and flags non-goal code. Start with
`scripts/convert-w4a8.py` (the release is already W4A8: `0 requantised groups`) and the rank-copy path if the manifest
route replaced it. Closes on: the deletions, `0 failed` afterwards, and the eight-card dry-run verdict unchanged
(`BENCH-eight-W4A8: PASS dry-run planning only`).

## How to run it

- Keep `docs/reports/lead-status.md` current: one line per item, `done|doing|blocked` plus the confirming line. This file
  is what kailun reads; update it before you report.
- You own the merge order. Merge only after the item's confirmation exists. Rebase a branch on main before merging it;
  a branch that reports `ahead=0` because it does not exist is an error, not a pass.
- Other sessions are working: `cm`/`cc`/`ca` (Codex) and `o55PLAN` (Engram). Do not rewrite their files; message me
  instead with what you need.
- A driver script (`~/.hermes/scripts/worker-driver.sh`) commits and merges in the background every 10 minutes. If it
  merges something out of order, say so in `lead-status.md`.

## Hard rules

- **The Vast account is a shared team account** (`JS Team`). Other people's instances appear in the list (e.g.
  `GLMKernel-measure-hyeonseop`). Never create, stop or destroy an instance whose label does not start with `mpk-`.
- No GPU rental, no `vastai` calls at all while item 5 is postponed.
- `python -m pytest tests -q` stays green; the REPORT schema and verdict lines do not change.
- Every claim in `lead-status.md` carries the command that produced it.
