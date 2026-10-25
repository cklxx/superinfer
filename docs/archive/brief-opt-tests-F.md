# OPT-F: harness and registry for the operator numerics tests

Read `docs/brief-opt-tests-common.md` first. Its rules are part of this brief. Your bucket has no
kernel rows. You own the machinery that keeps the other five buckets unique and turns their runs into
the report.

Worker id: `OPT-F`. Branch: `opt-tests-f`.

## Your paths

**You may create or edit only the files listed here. A test outside your paths is a defect you report,
not a file you edit.**

- `scripts/check_test_uniqueness.py`
- `scripts/kernel-numerics-report.sh`
- `tests/server/kernels/test_registry.py` (new)
- `docs/kernel-test-map.md`: **prose only**. Do not change any row of the "Role rows" or the "Other test
  functions" tables. The lead edits row statuses while merging OPT-A … OPT-E, and your branch merges
  last.
- `docs/reports/opt-tests-F.md`

## Tasks

1. **`tests/server/kernels/test_registry.py`** (shared venv, no torch needed, runs in the gate):
   - the real tree passes the checker in default mode with 0 errors;
   - the map's role rows equal the distinct `(family, role, kernel)` options of `deepinfer/kernels.toml`,
     and the count printed by the checker equals the toml's;
   - every defect class is refused, each on a synthetic tree in `tmp_path`: (a) the same test name in
     two files and twice in one file; (b) a covered row with no function, a gap row whose function
     exists, a pending row whose function exists, and a pending row under `--final`; (c) a missing
     `kernel_role` marker, a marker naming another bucket's row, and a marker naming a row of the right
     bucket but a different function; (d) an unlisted numerics file and an unlisted function in a
     listed file; plus a row whose file is outside its owner's glob;
   - `--worker OPT-X` counts only OPT-X's pending-with-test rows as covered.
   To make the synthetic trees possible, refactor `check()` to take the root, or the map, toml and
   tests paths, as parameters. Keep the CLI and its output format unchanged: the gate and the lead
   parse the last line, `kernel test map: N option rows, …; K errors`. Test function names must be
   unique under `tests/server/kernels/` (the checker enforces this).
2. **`scripts/kernel-numerics-report.sh`**: join each recorded result to its map row through the test
   function name, and add `owner` and `map status` columns. After the table, list the map rows that
   produced no result in this run (`not run`), and the `gap:` rows with their reasons. Keep `$PYTHON`
   overriding the interpreter. Today the script prefers `.venv-gpu` in the worktree, and none exists
   here. Document running it with `PYTHON=/home/ckl/projects/superinfer-wt/MERGE3/.venv-gpu/bin/python
   PYTHONPATH=$PWD`. Do not create a venv.
3. **Checker hardening.** Read the checker critically. Fix real holes: parametrized tests,
   `Test*` classes, async tests, a marker passed as a variable instead of literals, a map cell with
   stray spaces. Add a test for every fix. Do not loosen any of the four rules.

## Done means

The common brief's checklist, with `check_test_uniqueness.py` (no `--worker`) at 0 errors on your branch.
Your report also gives the checker's output on your branch, and the report script's output from the
CUDA venv on your branch (legacy rows only, since the other buckets are not merged yet).
