# STATUS — MPK V4.1 gates

Measured on `lead3-main2` at `1787dce` (main `bae744a` merged into the lead3 line), 2026-10-27 05:05-06:15 CST.
Worktree `/data/tmp/wt-merge3`. Environment: `PYTHONPATH=. SUPERINFER_RUN_GPU=0 CUDA_VISIBLE_DEVICES=`, `CUDA_HOME=~/.cache/superinfer/cuda-12.8`, `LD_LIBRARY_PATH=$CUDA_HOME/lib64`, and a `.venv` link to the main checkout's venv.

| gate | number | threshold | pass | commit | measured (CST) |
|---|---|---|---|---|---|
| G1 coverage | `901` ops, `901` wired, `unwired={}`, `plan_gaps={}`, `refused` = the Engram refusal | every plan op mapped or named | PASS | 1787dce | 05:07 |
| G2 launch path | `0` | `grep -c NotImplementedError superinfer/mpk/builders/bind.py` = 0 | PASS | 1787dce | 05:07 |
| G3 wall | `0` hits outside `adapters/mirage/` | hits only under `adapters/mirage/` | PASS | 1787dce | 05:07 |
| G4 two real adapters | tracked-python `fake` `0`; full suite `479 passed, 103 skipped, 0 failed` in 1311.93 s (run 1, four suites contending), run 2 exit `0`, run 3 exit `0`; portable `150 passed, 1 skipped, 431 deselected` in 113.08 s | fake 0, full suite green three times | PASS | 1787dce | 05:46 |
| G5 build env | exit `1`, 4 REFUSED (CUDA 13.4 `dim3`, gcc 16 `target_compile_features`, no python 3.12 at /workspace/v312, no `libz3.so`) | refuses on the measured mismatch | PASS | 1787dce | 05:07 |
| G6 CPU path | `tests/mpk/test_serve_path.py` `2 passed` in 8.93 s | one HTTP request returns prompt-dependent ids | PASS | 1787dce | 05:04 |
| G7 device smoke | plan half `4 passed` at `d3deae5`, where the native core is built; on `1787dce` the same four skip until `scripts/build-mirage-native.sh` installs `libabstract_subexpr.so`. Device half unchanged: 8 tokens at 4 layers, 427.57 tok/s warm | tokens return and the peak stays inside 0.85 x 141 GB | PLAN MEASURED at d3deae5, DEVICE BLOCKED: needs card | 1787dce | 05:48 |
| G8 measured run | `scripts/bench-eight-w4a8.sh` landed from `codex-eight` (`bae744a`); the four metrics, the per-kernel table and the 32-token diff still need the eight cards | four metrics + per-kernel table + 32-token diff on 8 cards | BLOCKED: needs a card | 1787dce | 06:15 |

## Notes that change a decision

- The merge ruling held: `single_card.py` keeps main's one `dry_run(protocol, *, world, cut, ...)`, one `target_plan`, one `device_problem(cards, need_bytes)` and one `bench()`; lead3's `release_cut(world, protocol)` is unchanged and `dry_run_cut` is a two-line wrapper onto `dry_run`. `tests/mpk/test_bench_layouts.py` went from 9 to 12 test functions and lost none. `run_preflight.py` keeps both `--ranks` and `--smoke-checkpoint`.
- `scripts/build-mirage-native.sh`: the `$ROOT`/`$Z3LIB` red-on-arrival from `2d744a2` is fixed in `cadf007`. The packed-codegen check now runs after the install, with the node `$PY` (`scripts/check-mirage-packed.py` needs torch, which the build venv lacks). `bash -n scripts/build-mirage-native.sh` exits 0; real build not re-run (no change in `si-green`).
- The G4 `fake` count scans tracked and untracked-but-not-ignored `.py` only, so the gitignored `runtime/deps/` (225 cutlass hits after a native build) is not counted: `git ls-files -co --exclude-standard superinfer tests | grep '[.]py$' | xargs grep -li fake | wc -l` -> `0`, also with a planted `runtime/deps/cutlass/test/probe.py` containing the word (the old `grep -rni fake superinfer/ tests/ --include=*.py` counts it: `1`). `tests/mpk/test_cpu_runtime.py::test_no_python_file_mentions_the_deleted_runtime` already lists files the same way.
- Item 1 (main green) closes on the black-box gate, not a full suite (rule change 12:20). `bash /data/tmp/si-briefs/bb-gate.sh` on `si-green` `700347d` (main `36bc44a` + `64e3ddd` + `700347d`) -> `BB-GATE: PASS at 700347d` in 15.7 s (http-contract `14 passed, 0 failed`, 3 synthetic smokes, `BENCH-eight-W4A8: PASS dry-run`, `SMOKE-W4A8: DRY-RUN PASS`). The stale `test_local_snapshot_is_linked_not_copied...` now follows the manifest route (`64e3ddd`, stricter asserts `700347d`); the `test_manifest_crosscheck.py` copy-journal failure is fixed on `si-manifest`.
- A worktree needs the `.venv` link and `LD_LIBRARY_PATH`. Without the venv link, 22 dspark tests fail on `/data/tmp/wt-merge3/.venv/bin/python: no such file`; that is a worktree artifact, not a code verdict.
- `main` moved outside the merge window three times today: `1015bd1` (04:41, re-applies the `test_tma_native_plan` skip that `e8f0e67` reverted at 04:12), `295e616` (04:48), `bae744a` (04:52). Recorded as violations. The window merge then took `main` = `bae744a`.
- ckl box (`RTX 4070 Ti SUPER` 16 GB, gcc 16.2.1, CUDA 13.4): unsupported environment, so its result is an environment verdict, not a code verdict.
- Engram stays a code gap, not a card gap: 29.5 GiB of headroom per rank with both tables resident.
