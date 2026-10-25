# Operator numerics tests: rules shared by OPT-A … OPT-F

Repo `~/projects/superinfer`. You are one of six Codex workers. Each works in its own worktree on its own
branch, and all six run at the same time. The owner's request: add the missing operator (kernel) tests
now, in parallel, and keep them **unique**. Unique means no duplicate test names, no two workers
covering the same kernel, and no worker editing another worker's file.

## Read first

- `docs/kernel-test-map.md`: the map. One row per distinct `(family, role, kernel)` option in
  `deepinfer/kernels.toml`. Each row fixes the test file, the **exact test function name**, the owner
  and the status. Your rows are listed in your own brief.
- `scripts/check_test_uniqueness.py`: enforces the map. The gate runs it.
- `tests/server/kernels/numerics/_fixture.py` and the legacy files `test_attention.py`, `test_moe.py`,
  `test_gate.py`, `test_mhc.py`, `test_index.py`, `test_absorb_einsum.py`. Follow their style:
  `env.kernel(role)`, `definitions()` / `load_file()` to run the engine's own adapter code, `env.check()`,
  and `skip()` / `no_runner()` for recorded skips.
- `docs/reports/kernel-numerics.md`: how the existing suite was built and what it observed.

## Uniqueness

**You may create or edit only the files listed here. A test outside your paths is a defect you report,
not a file you edit.**

Your paths are listed in your own brief. In particular, do not edit `_fixture.py`, `conftest.py`, any
legacy test file, `deepinfer/kernels.toml`, `docs/kernel-test-map.md`, `pyproject.toml` or
`scripts/gate.sh`. If you need a fixture helper, put it in your own file. If it belongs in the shared
fixture, say so in your report. Use only the function names the map gives you. Do not add other
`test_*` functions: the checker refuses any test that is not a map row. Plain helper functions are
fine.

## Test rules

- **Numerics only.** Each test compares the engine's selected kernel against a float32 torch reference
  on small deterministic inputs. It asserts a tolerance declared in a fixture with a one-line
  justification, and prints the observed error. Concretely:
  - declare a module-level `TOLERANCES = {(row, kernel): Tolerance(bound, "one-line reason"), ...}` in
    your file (`Tolerance` is from `._fixture`);
  - call `env.check(row, kernel, reference, candidate, case=..., tolerance=TOLERANCES[(row, kernel)])`,
    which records and prints `observed …, tolerance …`;
  - generate inputs with `env.randn(shape, salt, dtype)`, using a distinct salt per tensor.
- **Kernel the engine would call.** Exercise the code path the engine runs for that option (the
  deepinfer/superinfer adapter, loaded with `definitions()` / `load_file()` as the legacy tests do), not
  a re-implementation of the kernel. If the option is not what `env.kernel(role)` selects on the pinned
  profile, call the option's path directly and say so in the module docstring.
- **No CUDA on the runner.** Every file sets `pytestmark = pytest.mark.numerics`, and every test function
  carries `@pytest.mark.kernel_role("<family>", "<role>", "<kernel>")` with the exact strings of its map
  row. Take the `env` fixture: it skips cleanly without torch or CUDA. Use `skip(row, kernel, reason,
  env.label)` when the kernel's package is not importable or the arch is too old, so the suite runs on a
  laptop and the same tests run on H200 (SM90).
- **A test must fail on the old code where the code it covers changed. If it cannot, say why.** For each
  covered row, give evidence in your report. Either (1) cite the commit that changed the covered code
  and show the test failing at its parent, or (2) run a local mutation of the covered adapter (wrong
  scale, dropped term, off-by-one page) and show the failure, then revert the mutation before you
  commit. Say which one you did.
- **No hollow tests.** Some options have no call site in deepinfer/superinfer, no importable package and
  no source in the tree (`vendor/` submodules are empty here). A test for one of those could only ever
  skip and pins nothing. Do not write it. Propose `gap: <reason>` for that row in your report, and the
  lead writes it into the map.
- **No network, no downloads, no venv, no `vendor/` edits, no `pip install`, no `git fetch`.**

## Environment (measured headroom: 6 workers; the disk is 95% full)

- The shared venv is `.venv`, a symlink to `/home/ckl/projects/superinfer/.venv`. It has no torch, so
  the numerics tests skip there. That is the laptop path and it must stay green. Use it for the gate:
  `scripts/gate.sh`.
- For device runs, use an existing CUDA venv **read-only** (do not install anything into it):

      PYTHONPATH=$PWD /home/ckl/projects/superinfer-wt/MERGE3/.venv-gpu/bin/python -m pytest -q -m numerics -p no:cacheprovider -rs <your files>

  It has torch 2.14.1+cu130, Triton 3.8 and tile_kernels. It has no deep_gemm, flash_mla, flashinfer
  or fla. The GPU is one RTX 4070 Ti SUPER (SM89, 16 GB), shared by six workers. Keep tensors small
  and runs short. SM89 runs under the SM90 profile pinned by `make_env`, and deep_gemm rows skip
  there by design.

## Done means

1. Your test files exist, contain exactly the map's function names for the rows you cover, and pass or
   skip-with-reason on the shared venv and on the CUDA venv.
2. `.venv/bin/python scripts/check_test_uniqueness.py --worker <your id> -v` reports 0 errors.
3. `scripts/gate.sh` is green. Copy its last line into your report.
4. `docs/reports/opt-tests-<letter>.md` has one line per row you own:
   `family/role/kernel | covered or gap: <reason> | observed error and device, or skip reason |
   fails-on-old-code evidence`. List any defect you found outside your paths.
5. Commit on your branch. Do not push and do not merge.
