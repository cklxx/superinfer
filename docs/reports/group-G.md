# Group G — kernels and MPK

## 1. Tasks done

- **T-G1:** Implemented `probe()` and JSON-lines `main()`, with an independent inventory of all
  56 `(model_family, Probe key)` pairs. CPU/no-device paths import no kernel packages. Missing
  symbols, missing packages, ABI/import errors, source-backed architecture allowlists, and
  unknown architecture coverage have explicit results/details. MPK uses family `mpk` because
  no real target model is established.
- **T-G2 (authorized CPU/research scope):** Compared both checked-in research reports, settled
  native FP4 restrictions in three indexer status cells, identified the separate SM90 FP8 paged
  path/Triton fallback, and selected a known per-expert BF16 fallback. Every unresolved question
  stays marked and has a reason in the matrix's research settlement ledger. No vendor pins moved.
  H200 build/numerical checks and the original no-`not_built` GPU criterion remain unverified.
- **T-G3 (D-13 revised scope):** Implemented every frozen `MPKEngine` method, private cancellable
  device boundary, and `_build_mpk`. The deterministic allocation-tracking fake passes all six
  frozen Engine contract items plus lifecycle, failure, concurrency and cancellation checks.
  The shared T-A1 helper does not exist in this worktree; the owned `check_engine` executes all
  six items locally. Runtime construction uses the existing E/B registry/tokenizer seams and
  validates UNIFIED/single-device constraints directly. No public signatures or config fields
  changed. The default factory explicitly fails until a verified Mirage model adapter exists;
  it never substitutes fake output. No real model serving or GPU latency claim is made.

Commits before this report:

- `b8acc0b` Implement kernel probe and matrix parity checks
- `9de6d06` Implement MPK engine contract with an injectable device boundary
- `3d9369d` Settle source-backed SM90 findings and record remaining research

## 2. Tests added, before and after

Baseline `scripts/gate.sh`: **75 passed**, one existing Starlette/AnyIO deprecation warning.
Before: **0** tests in `tests/server/kernels/`. After: **49** kernel/MPK/launcher cases;
full server gate: **124 passed**, the same warning.

- Probe: **12** cases — exact ordered table parity/uniqueness, no-device behavior, JSONL,
  CUDA discovery, architecture coverage, missing/broken packages and missing entry points.
- MPK: **24** cases — six-item Engine conformance, deterministic tokens/logprobs, full sampling
  forwarding, explicit stop versus ignored EOS, context cap, zero budget, empty input, idempotent
  lifecycle, suspended and pending-work shutdown, abort, task cancellation, admission limits,
  request isolation, immediate id reuse, failed startup/device work, unsupported requests, and
  abort racing terminal cleanup. Fake allocations are released exactly once.
- Launcher: **13** cases — argument mapping, local/nested config, family seam, context override,
  and early rejection of unsupported roles/parallelism/missing metadata/invalid limits.

Python is **3.12.13**. Created worktree-local `.venv` using `requirements-server.txt` (24 cached
server/test packages); no torch, Mirage, CUDA, model or GPU installation. The console pytest
entry point also needs this worktree on its import path; the local venv has a
`superinfer-worktree.pth` containing this worktree's absolute path. This is local environment
setup, not a change to another group's files. A newly provisioned venv needs the same path
setup, for example:

```sh
.venv/bin/python -c 'import pathlib, site; pathlib.Path(site.getsitepackages()[0], "superinfer-worktree.pth").write_text(str(pathlib.Path.cwd()) + "\n")'
```

## 3. Acceptance command, actual exit and output tail

Ran in `/home/ckl/projects/superinfer-wt/G`:

```sh
scripts/gate.sh && .venv/bin/python -m superinfer.kernels.probe && .venv/bin/pytest -q tests/server/kernels && ! grep -rn 'NotImplementedError("group G")' superinfer/
```

**Actual exit code: 0.** Gate imported **33 modules**, printed **8 routes**, and passed
**124 tests**. Probe printed **56 JSON rows**, all `no_device`, all with null capability;
its detail reports that torch is absent. The final grep found no group-G stubs. Output tail:

```text
{"model_family": "mpk", "kernel": "mirage.persistent_kernel", "status": "no_device", "device_capability": null, "detail": "CUDA device unavailable: ModuleNotFoundError: No module named 'torch'"}
.................................................                        [100%]
=============================== warnings summary ===============================
.venv/lib/python3.12/site-packages/starlette/testclient.py:45
  /home/ckl/projects/superinfer-wt/G/.venv/lib/python3.12/site-packages/starlette/testclient.py:45: DeprecationWarning: The anyio.abc.BlockingPortal alias is deprecated, use anyio.from_thread.BlockingPortal instead.
    _PortalFactoryType = Callable[[], AbstractContextManager[anyio.abc.BlockingPortal]]

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
49 passed, 1 warning in 0.08s
```

## 4. Files changed, with line counts

Counts are additions/deletions against worker baseline `a96d390`; frozen seam remains `61bfbc7`.

| File | Added | Deleted |
|---|---:|---:|
| `superinfer/kernels/probe.py` | 113 | 3 |
| `superinfer/engine/mpk.py` | 213 | 24 |
| `superinfer/server/launch.py` (`_build_mpk` body only) | 37 | 1 |
| `tests/server/kernels/test_probe.py` | 103 | 0 |
| `tests/server/kernels/test_mpk.py` | 367 | 0 |
| `tests/server/kernels/test_launch.py` | 72 | 0 |
| `docs/kernels.md` | 66 | 5 |
| `docs/reports/group-G.md` | 128 | 0 |

The main checkout's `git status --porcelain` was empty before and after the work. Other groups'
`NotImplementedError("group <other>")` bodies remain untouched; no deepinfer/csrc/vendor edits,
no push, merge, rebase, pull or cherry-pick.

## 5. CHANGE-REQUESTS entries

None. The frozen Engine/config/probe/launcher signatures were sufficient. D-13 explicitly
permits CPU contract proof without claiming a real Mirage model integration.

## 6. Waiting on

- **D-3:** recurrent state snapshot cadence; no KDA prefix-reuse safety claim.
- **D-6:** two-node capacity/bandwidth targets; deferred H200 work, no CPU blocker.
- **D-12:** multi-node model sizing/profile (notably Kimi); no model loaded here.
- **D-15:** KV precision/layout compatibility at the untouched FlashMLA pin; not device-verified.
- **D-16:** vision scope and preprocessing; preliminary MPK rejects images explicitly.
- **D-18:** profile-specific FP4/FP8 conversion, accuracy and cost still require H200 validation.
- **D-13 GPU follow-up:** verified Mirage model adapter/API, SM90 coverage, actual model serving
  and comparison latency. The revised CPU-contract deliverable is complete.
- Group **E/B** registry resolution/tokenizer loading are still their original stubs in this
  worktree; launcher tests replace those dependencies without filling their code.

D-14's vendor pins are unchanged. These waiting items do not block the authorized CPU acceptance.

## 7. Skeleton defect / defects caught

No additional round-1 source defect outside G's stubs was exposed by the gate. The initial
standalone console `.venv/bin/pytest` failed with `ModuleNotFoundError: superinfer` because the
skeleton is not installed in the new venv; local `.pth` environment setup fixed it without
editing shared configuration. The new MPK tests also guard an implementation race: abort may
arrive while the final token's backend release awaits; the terminal result must be ABORT rather
than LENGTH. The fix and regression test are entirely in owned MPK paths. No change to another
group's stub engine was required.
