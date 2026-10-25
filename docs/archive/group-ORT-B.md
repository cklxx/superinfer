# ORT-B report

Completed on `ort-b`, 2026-10-25, from freeze `f101439`. No push, merge, or edits in the main checkout.
Validation used the supplied `$PYTHON` (Python 3.12 shared server venv, no torch/GPU).

## Work completed

1. Appended 57 probe rows in document order, four documentation header sections, and the GLM/Kimi
   H200 roles to `deepinfer/kernels.toml`. The original 7,216-byte table prefix is byte-for-byte
   unchanged. Before removing `_KERNELS`, compared all 56 existing rows' family, key, module,
   symbol, and architecture tuples with the migrated data; all matched. Counts are DeepSeek 24,
   GLM 18, Kimi 14, MPK 1. The new TF32 row follows `deep_gemm.mega_mhc`.
2. Added the frozen `ProbeRow`, `TABLE_PATH`, `probe_rows()`, and `docs_sections()` interfaces.
   `find_spec("deepinfer")` locates the data without importing the package. Removed `_Kernel` and
   `_KERNELS`; the probe reads the table and preserves its public types and JSON-lines format.
3. Added whole-table rendering between family markers, including headers. The CLI supports
   `--check` and an optional path; stale output produces a unified diff and exit 1. Updated the
   docs from TOML, retaining the existing table cells and surrounding prose.
4. Added AST name coverage, family/probe-reference validation, ordered 57-row parity, rendering
   parity and CLI stale-copy/repair coverage, H200 parity for GLM EP false/true and Kimi, alternate
   table-path coverage, and a fresh-process check for absence of heavy imports. Moved
   `test_matrix_parity` into `test_table.py`; probe unit tests now patch `probe_rows`.
5. Added `package_data={"deepinfer": ["kernels.toml"]}` in `setup.py`, using recorded CR-ORT-1.

## Drift found while building the tests

- `deepinfer/model_executor/models/v4_modules/mhc_ops.py:6` imports
  `deep_gemm.tf32_hc_prenorm_gemm`, absent from the original 56-row inventory. Ran the new
  `test_code_names` against the migrated 56 rows before adding the new entry: it exited 1 with
  exactly this missing name (`1 failed`). Adding row 57 fixes it; the final AST scan passes.
- No other source-name, role/probe, documentation-cell, or H200-profile drift was found.
  Deliberately stale header/computation cells in the CLI test are temporary test inputs, not
  repository defects; the check rejects them and rendering repairs them while preserving prose.

The brief mentions two prose occurrences of “56 rows”; this checkout has one in
`docs/kernels.md:25` before editing, now updated at `docs/kernels.md:27`. Both old test count
assertions were also updated to 57 (the matrix assertion moved with its test).

## Test counts

| Command scope | Before | After |
|---|---|---|
| `PYTHON=$PYTHON scripts/gate.sh` | 653 passed, 69 skipped, 1 warning | 662 passed, 69 skipped, 1 warning |
| `$PYTHON -m pytest -q tests/server/kernels tests/server/models` | 109 passed, 1 warning | 118 passed, 1 warning |

`test_table.py` contains 10 collected cases, including the moved matrix-parity case: net gain
9 tests. The warning is the existing Starlette/AnyIO deprecation. The gate imports 44 serving
modules and validates 8 routes. No H200 execution, correctness, or performance claim is made.

## Acceptance

Ran the exact required chain, with stdout/stderr captured in `/tmp/ort-b-acceptance.log`:

```sh
PYTHON=$PYTHON scripts/gate.sh \
 && $PYTHON -m pytest -q tests/server/kernels tests/server/models \
 && $PYTHON -m superinfer.kernels.render --check \
 && test "$($PYTHON -m superinfer.kernels.probe | wc -l)" = 57 \
 && test -z "$(git diff --name-only main -- deepinfer | grep -v '^deepinfer/kernels.toml$')" \
 && git diff main -- deepinfer/kernels.toml | grep '^-' | grep -v '^---' | wc -l | grep -qx 0
```

Real exit code: **0**. Output tail:

```text
662 passed, 69 skipped, 1 warning in 24.35s
........................................................................ [ 61%]
..............................................                           [100%]
=============================== warnings summary ===============================
../../superinfer/.venv/lib/python3.12/site-packages/starlette/testclient.py:45
  /home/ckl/projects/superinfer/.venv/lib/python3.12/site-packages/starlette/testclient.py:45: DeprecationWarning: The anyio.abc.BlockingPortal alias is deprecated, use anyio.from_thread.BlockingPortal instead.
    _PortalFactoryType = Callable[[], AbstractContextManager[anyio.abc.BlockingPortal]]

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
118 passed, 1 warning in 1.01s
```

The remaining chain stages are silent on success: rendered docs are current, probe output has
57 lines, `deepinfer/` differs only in the table, and the table diff removes zero lines.

## Files changed

Added/deleted counts are from `git diff main --numstat` scoped to the owned files; total lines
are the resulting file lengths.

| File | Added | Deleted | Total lines |
|---|---:|---:|---:|
| `deepinfer/kernels.toml` | 912 | 0 | 1091 |
| `docs/kernels.md` | 20 | 1 | 201 |
| `setup.py` | 1 | 0 | 92 |
| `superinfer/kernels/probe.py` | 3 | 73 | 79 |
| `superinfer/kernels/render.py` | 57 | 0 | 57 |
| `superinfer/kernels/table.py` | 43 | 0 | 43 |
| `tests/server/kernels/test_probe.py` | 10 | 28 | 85 |
| `tests/server/kernels/test_table.py` | 184 | 0 | 184 |
| `docs/reports/group-ORT-B.md` | 112 | 0 | 112 |

Exact `git diff main --stat -- docs/kernels.md`:

```text
 docs/kernels.md | 21 ++++++++++++++++++++-
 1 file changed, 20 insertions(+), 1 deletion(-)
```

That diff contains only marker lines and their blank-line spacing, row 57, the rendered-source
sentence, and the row-count prose update. No pre-existing table cell was rewritten.

## Change requests and waiting on

No new exceptions or change requests. CR-ORT-1 already authorizes the packaging change.
Nothing blocks this brief. H200 measurement/build questions and the existing D-n research
decisions remain outside this CPU-only task. ORT-C will rewire `h200.py`; it is untouched here.
