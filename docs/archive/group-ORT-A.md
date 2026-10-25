# ORT-A: orthogonal profile construction

Implemented on `ort-a`, from frozen base `f101439`, without dependencies or GPU execution.

## Implemented

- Added every value object and construction function in `docs/ortho.md` §4, including
  capability-derived precision, independent cache derivation, and immutable kernel-table data.
- The TOML loader caches the default path, validates schema/capability/platform/condition references
  and role/option keys, preserves utility and probe links, and ignores top-level probe/docs metadata.
- Kernel resolution filters platform and precision conditions before construction. Ordered selection
  checks the exact declared call facts and optional available kernels; failures name the role/facts.
- Added `Platform.profile` beside the legacy API, populated both profiles in GPU construction and
  checkpoint resolution, and retained the legacy checkpoint return value.
- Preserved the old `PrecisionProfile`, `resolve_precision_profile`, `precision_profile`, and
  `gemm_sf_type`: a direct AST comparison against `main` confirmed all four definitions unchanged.
- Added 196 test cases: 193 run without torch; three GPU-detection cases use CPU torch and mocked
  capabilities. Coverage includes all requested checkpoint/scale/cache-flag combinations, refusal
  messages, MoE/decode selectors, absorb-einsum equivalences, axis independence, immutable value
  equality/hashing, construction failures, and loader validation using temporary TOML files.

## Test counts

| Scope | Before | After |
|---|---|---|
| Shared venv, SM90 before / ortho + SM90 after | 28 passed, 66 skipped | 221 passed, 69 skipped |
| CPU-torch venv, same scope, `-p no:cacheprovider` | 94 passed | 290 passed |
| Shared venv, full `scripts/gate.sh` | 653 passed, 69 skipped | 846 passed, 72 skipped |

Every run above exited 0. Each emitted the existing Starlette/AnyIO deprecation warning.
No GPU correctness or performance claim is made.

## Acceptance

Executed from this worktree root, with the shared `$PYTHON` supplied by the environment:

```sh
PYTHON=$PYTHON scripts/gate.sh \
 && $PYTHON -m pytest -q tests/server/ortho tests/server/sm90 \
 && /home/ckl/projects/superinfer-wt/SM90/.venv/bin/python -m pytest -q -p no:cacheprovider tests/server/ortho tests/server/sm90 \
 && test -z "$(git diff --name-only main -- deepinfer | grep -v '^deepinfer/platform.py$')"
```

Final real exit code: **0**. Output includes `imported 42 modules`, `8 routes`, and these
suite summaries:

```text
846 passed, 72 skipped, 1 warning in 23.45s
221 passed, 69 skipped, 1 warning in 0.26s
290 passed, 1 warning in 1.98s
```

The final output tail, verbatim:

```text
........................................................................ [ 24%]
........................................................................ [ 49%]
........................................................................ [ 74%]
........................................................................ [ 99%]
..                                                                       [100%]
=============================== warnings summary ===============================
../SM90/.venv/lib/python3.12/site-packages/starlette/testclient.py:45
  /home/ckl/projects/superinfer-wt/SM90/.venv/lib/python3.12/site-packages/starlette/testclient.py:45: DeprecationWarning: The anyio.abc.BlockingPortal alias is deprecated, use anyio.from_thread.BlockingPortal instead.
    _PortalFactoryType = Callable[[], AbstractContextManager[anyio.abc.BlockingPortal]]

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
290 passed, 1 warning in 1.98s
```

## Interpretations of §4

- The worker brief explicitly overrides the final `Platform` signatures: the old profile and
  checkpoint return type remain beside the new profile until ORT-C.
- `PlatformFacts.has` uses plain `ValueError` for an unknown capability. Its closed vocabulary is
  the canonical default table's `[capabilities]`; the frozen two-field value object carries no
  separate vocabulary. Custom tables can alter platform capability memberships.
- `KernelTable`'s unspecified internal containers are frozen dataclasses, read-only mappings,
  tuples, and a capability frozenset. Public profile parts are hashable; the internal table need
  not be hashable.
- `precision=None` is legal only when no option anywhere in the requested family names a
  Precision field, including options for another platform. Otherwise resolution raises `ValueError`.
- An unknown kernel family raises `ValueError`. Precision and cache resolution reject every
  non-native family with the port-ownership message required by §4.
- Tuple-valued Precision conditions use nested TOML arrays, normalized recursively to tuples.
  Explicit paths reload independently; only the default-path load is cached.

## Defect caught and corrected

The first full acceptance run exited 1: `test_cpu_conversions_import_no_native_modules` failed
because the new tests imported `deepinfer` during collection (845 passed, 72 skipped). Deferred
imports to test execution, following the existing SM90 fixture convention; the focused adapter
and ortho run then passed (215 passed, 3 skipped), followed by the full successful acceptance above.
No defect in the frozen kernel rows required a change.

## Files and line counts

`git diff --stat main` at report time (`main` = `4f511ea`):

```text
 deepinfer/platform.py                | 339 ++++++++++++++++++++++++++++++++-
 docs/brief-ortho-C.md                | 117 ------------
 docs/reports/group-ORT-A.md          | 116 ++++++++++++
 tests/server/ortho/__init__.py       |   0
 tests/server/ortho/test_axes.py      | 350 +++++++++++++++++++++++++++++++++++
 tests/server/ortho/test_parity.py    | 126 +++++++++++++
 tests/server/ortho/test_selectors.py |  14 ++
 7 files changed, 944 insertions(+), 118 deletions(-)
```

The `docs/brief-ortho-C.md` deletion shown in that comparison is a base difference: `main`
advanced to add that file after this worktree was cut at `f101439`. ORT-A never edited or deleted
it. Comparing ORT-A commits with `f101439` shows only the owned platform, tests, and report paths.
`deepinfer/kernels.toml`, the existing SM90 tests, and all consumer files are untouched.

Change requests: none. Waiting on: none for ORT-A; the legacy API deletion and consumer migration
remain ORT-C's work. No push, merge, rebase, pull, or cherry-pick was performed.
