# Main into lead3, 2026-10-27

Branch `lead3-main`, worktree `/data/tmp/wt-merge2`. Merge parents: lead3
`d3deae54076ace5b9002748c6314f52dec3e13ac` and main
`e8f0e674a115fc12b1273a0c5c4eca462c3e484e`.

## Resolutions

- `single_card.py` retains main's shared `target_plan` / `dry_run` / `bench`
  architecture. Exactly one definition of each remains, along with one
  `device_problem(cards, need_bytes)`. All callers, including determinism, use
  that device-check signature. Lead3's `release_cut(world, protocol=None)` is
  retained unchanged. `dry_run_cut` is a one-return wrapper into `dry_run` with
  the release cut. Release-header cuts are checked against the shared target
  before measurement. Numeric layout 8 retains lead3's three-layer CPU
  rehearsal (7 collectives); named eight retains main's forty-layer rehearsal
  (81 collectives). Reports distinguish measured CPU counts from release
  target counts. Numeric diagnostics retain the plain prefix; named layouts
  retain card labels. Existing every-rank guards reject altered target, CPU
  measurement and device-model collective counts before measurement or launch.
- `run_preflight.py` keeps both `--ranks` and `--smoke-checkpoint`, the head-only
  checkpoint budget check, and release-header capacity accounting.
- `dspark_bench.py` keeps `release_cut` and `dry_run_cut`, CPU observations with
  unavailable device durations, and release-derived device collective counts.
- `cpu/runtime.py` combines `rank_slice`, `LOAD_DTYPES`, and one `fuse_weights`
  import. Packed Engram rows, DSpark observations and rollback, and main's
  request reset behavior survive.
- Alpha report parsing remains at `scripts/bench_w4a8.py:measured_alpha`.
  `single_card.py` accepts numeric alpha, with the existing numeric default,
  and retains fail-closed validation of invalid injected values.
- Both conflicting reports preserve each parent's entire text under dated,
  revision-labelled snapshots. The earlier integration report remains intact.

## Test preservation

Both numeric and named layout cases remain, including all assertions for timing
scope, deterministic IDs, Engram refusal, and collective accounting. Shared
cases that exercise different CLI spellings have distinct names so pytest
collects both. API adaptations unpack the new target dictionary and three-value
rehearsal result. The Engram-drop test supplies an explicit Engram fixture,
because the generated default correctly declares no Engram; it checks the exact
omitted layers on every rank. The source-provenance judge receives a real commit.
Both planners and both rehearsal entry points are exercised. The layout module
has 12 test functions and 53 assertions (lead3: 9 / 47; main: 6 / 28).

## Acceptance

CPU/offline only. Used the existing project virtual environment and CUDA 12.8
libraries; `.venv` in this worktree is an ignored symlink to that environment.
The ignored native extension and its three shared libraries were copied from the
existing lead3 worktree (`/home/ckl/projects/superinfer-wt/LEAD3`); no rebuild or
download was needed. No checkpoint download, device execution, GPU rental, push
or main-branch update.

```bash
export PYTHONPATH=. SUPERINFER_RUN_GPU=0 CUDA_VISIBLE_DEVICES= TMPDIR=/data/tmp
export CUDA_HOME=/home/ckl/.cache/superinfer/cuda-12.8
export LD_LIBRARY_PATH=/home/ckl/.cache/superinfer/cuda-12.8/lib64
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
P=/home/ckl/projects/superinfer/.venv/bin/python
$P -m pytest tests/mpk -q -p no:cacheprovider | tail -3
$P -m pytest -q -m portable -p no:cacheprovider | tail -3
```

Focused integration validation: `95 passed in 486.95s (0:08:06)`.

Portable acceptance: `150 passed, 422 deselected, 2 warnings in 109.62s (0:01:49)` (exit 0).

Tracked library Python source scan: 0 prohibited-word matches.

The first full MPK run found one smoke summary regression (missing card label)
and four missing-native-library setup failures in the new worktree. Restoring
`summary(..., include_layout=True)` for smoke and supplying the existing ignored
lead3 build artifacts made those exact five cases pass:
`5 passed in 16.79s`. Both acceptance suites were then rerun on the final source
and complete local build environment.

Final full MPK acceptance: `411 passed, 81 skipped, 2 warnings in 791.32s (0:13:11)` (exit 0).

Final acceptance summaries:

```text
411 passed, 81 skipped, 2 warnings in 791.32s (0:13:11)
150 passed, 422 deselected, 2 warnings in 109.62s (0:01:49)
```

Both suites have zero failures. The existing GPU skip policy is unchanged.
The two warnings are the Starlette/AnyIO deprecation and PyTorch's non-writable
checkpoint-buffer warning. The native-plan cases actually ran and passed.
