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

## 2026-10-27 PR merges

Snapshot through PR #49, from `gh pr list --repo cklxx/superinfer --state merged --limit 100 --json number,title,mergedAt,body,mergeCommit`. Verdicts below are the merged PRs' recorded evidence, not new device runs. The original gate table above is historical and unchanged.

| PR | Merged step | Recorded verdict / limit |
|---|---|---|
| [#2](https://github.com/cklxx/superinfer/pull/2) | Repository inventory and archive tags | `ARCHIVE-TAGS: PASS`: 14 tips preserved; 19 worktrees, zero removals |
| [#3](https://github.com/cklxx/superinfer/pull/3) | Archive briefs and index docs | 14 moves, 56 valid links, 46 root docs indexed; docs only |
| [#4](https://github.com/cklxx/superinfer/pull/4) | Local snapshot follows manifest route | `BB-GATE: PASS at 700347d`; payload checks follow the default no-copy route |
| [#5](https://github.com/cklxx/superinfer/pull/5) | Gate status and tracked-file fake scan | `BB-GATE: PASS at 69e7189`; ignored runtime dependencies excluded from the scan |
| [#6](https://github.com/cklxx/superinfer/pull/6) | Copy oracle plus manifest payload oracle | Historical targeted run: 5 passed; 184 tensor/rank pairs per variant, zero mismatches |
| [#7](https://github.com/cklxx/superinfer/pull/7) | Real release-header manifest cross-check | `MANIFEST-CHECK: PASS 0 mismatches over 8 ranks of 95819 release text tensors`; headers, not payload numerics |
| [#8](https://github.com/cklxx/superinfer/pull/8) | Four host-resident Engram ops | `BB-GATE: PASS at ea4519f`; SM90 registration/compile only, device path UNTESTED |
| [#9](https://github.com/cklxx/superinfer/pull/9) | Host/decoder Engram CLI verdict | `ENGRAM-PLAN: PASS host`; `ENGRAM-PLAN: REFUSED decoder`; 188.83 GiB host FP8, 0 B table HBM/rank |
| [#10](https://github.com/cklxx/superinfer/pull/10) | World 4/8 planning | `BENCH-eight-W4A8: PASS dry-run planning only`; `[81]×4`, 70.82 GiB device weights/rank, four-rank alpha n/a; world-4 device run refused |
| [#11](https://github.com/cklxx/superinfer/pull/11) | Node TMPDIR selection and refusal | Deliberately invalid TMPDIR produces FAIL; `BB-GATE: PASS at 86d2140` |
| [#12](https://github.com/cklxx/superinfer/pull/12) | MPI failure coverage | Missing mpirun or mpi4py produces FAIL; script-boundary evidence in `reports/preflight-failure-modes.md` |
| [#13](https://github.com/cklxx/superinfer/pull/13) | Built core and linked z3 checks | Missing core.so and incompatible z3 produce FAIL; same report |
| [#14](https://github.com/cklxx/superinfer/pull/14) | Snapshot/cache separation | Cache inside W4A8_LOCAL_DIR produces FAIL before build; same report |
| [#15](https://github.com/cklxx/superinfer/pull/15) | Desktop final-line layout verdict | Trailing noise or wrong single-card layout fails rehearsal; same report |
| [#16](https://github.com/cklxx/superinfer/pull/16) | Stale layout evidence guard | Another layout/run's verdict produces FAIL; same report |
| [#17](https://github.com/cklxx/superinfer/pull/17) | Preflight failure evidence table | All six failures captured; 32 script-boundary checks passed, `BB-GATE: PASS at 86d2140` |
| [#18](https://github.com/cklxx/superinfer/pull/18) | Test reduction inventory | 393 functions classified: 87 keep, 18 mixed, 288 drop; no deletions in this step |
| [#19](https://github.com/cklxx/superinfer/pull/19) | Actual TMPDIR in bench log | `TMPDIR=/data/tmp` from environment; `BENCH-eight-W4A8: PASS dry-run planning only` |
| [#20](https://github.com/cklxx/superinfer/pull/20) | Explicit Engram-drop rank registration | `REGISTER-ONLY PASS: 984 of 984 ops registered`, 81 allreduces; no flag still refuses; `BB-GATE: PASS at 86d61b7` |
| [#21](https://github.com/cklxx/superinfer/pull/21) | DSpark observation contract | Docs-only fields/units/producers checked against reducer requirements; release block size 5 vs cap 8 flagged |
| [#22](https://github.com/cklxx/superinfer/pull/22) | Remove unused GLM/Kimi executors | `BB-GATE: PASS at 6a13a41`; memory planners retained for server dry-run callers |
| [#23](https://github.com/cklxx/superinfer/pull/23) | Release-shape host Engram placeholders | `REGISTER-ONLY PASS: 8 of 8 ops registered`; MAP_NORESERVE avoids allocation refusal, full rank decoder still lacks producers |
| [#24](https://github.com/cklxx/superinfer/pull/24) | OKR evidence refresh | `BB-GATE: PASS`; goals unchanged, host Engram PASS distinguished from decoder REFUSED |
| [#25](https://github.com/cklxx/superinfer/pull/25) | Initial merged-PR ledger | 19 merged PRs #2–#20 checked against GitHub metadata; historical gate table unchanged |
| [#26](https://github.com/cklxx/superinfer/pull/26) | Remove three off-goal small benches | `BB-GATE: PASS at af812bb`; eight-card dry-run PASS, 295 lines removed |
| [#27](https://github.com/cklxx/superinfer/pull/27) | Remove deleted port interface entries | `BB-GATE: PASS at a2f1cd2`; 21 entries removed, GLM/Kimi planner keep ruling recorded |
| [#28](https://github.com/cklxx/superinfer/pull/28) | Single-rank manifest load-only dry run | `LOAD-ONLY: DRY-RUN PASS rank 0`: 12,778 tensors, 64,776,101,632 B; short slice FAIL; sparse data, no device |
| [#29](https://github.com/cklxx/superinfer/pull/29) | DSpark device entry and shared observations writer | `DSPARK-EXEC: REFUSED no CUDA device`; CPU observations byte-identical, with-card branch UNTESTED |
| [#30](https://github.com/cklxx/superinfer/pull/30) | DSpark uses observations' own layouts | `DSPARK-BENCH: PASS` with observation file and no explicit layout; dry-run layouts remain 1/4/8 |
| [#31](https://github.com/cklxx/superinfer/pull/31) | Single-rank CUDA load-only path | `LOAD-ONLY: REFUSED no CUDA device`; CPU upload-set check 38,958,947,328 B, zero mismatches; device UNTESTED |
| [#32](https://github.com/cklxx/superinfer/pull/32) | Remove unused Qwen3 MPK backend/builder | `BB-GATE: PASS at 02a8d15`; single/eight dry-runs PASS, Qwen3 CLI already refused before deletion |
| [#33](https://github.com/cklxx/superinfer/pull/33) | DSpark device-plan dry run | `DSPARK-PLAN: PASS`: 8-rank draft 77 + target 984 tasks/rank, 88 collectives/step; 3 SM90 task bodies missing, timing UNMEASURED |
| [#34](https://github.com/cklxx/superinfer/pull/34) | Load-only supports sparse copy rank directories | `LOAD-ONLY: DRY-RUN PASS rank 2`; missing fetch-journal coverage gives FAIL instead of reading holes as valid bytes |
| [#35](https://github.com/cklxx/superinfer/pull/35) | Remove KV reuse arithmetic oracle/test | `BB-GATE: PASS at e74f125`; 298 lines removed, unrelated Ascend extension retained with reason |
| [#36](https://github.com/cklxx/superinfer/pull/36) | Remove four unused arithmetic scripts | `BB-GATE: PASS at f2c0468`; eight-card dry-run PASS, 514 lines removed |
| [#37](https://github.com/cklxx/superinfer/pull/37) | NVSHMEM/MPI compile-path overrides | Missing nvshmem.h names `MPK_NVSHMEM_INC` remedy; explicit compile arguments still override environment |
| [#38](https://github.com/cklxx/superinfer/pull/38) | Include Hopper allreduce task body | `COMPILE-ONLY PASS`: 984-op rank-0 plan, 21,420,504 B library; 1+8 tokens, not bench 2048+256; no device launch |
| [#39](https://github.com/cklxx/superinfer/pull/39) | Remove unused vLLM engine prototype | `BB-GATE: PASS at 28f5cb6`; eight-card dry-run PASS, 488 prototype/test lines removed |
| [#40](https://github.com/cklxx/superinfer/pull/40) | Single-real budget and load-only evidence | Credit $6.18 REFUSED / $6.19 PASS; DRY-RUN and REFUSED load-only lines remain `LAUNCH-EVIDENCE single-real: NOT GREEN` |
| [#41](https://github.com/cklxx/superinfer/pull/41) | Four-card launch stage | Credit $64.80 REFUSED / $64.81 PASS; `BB-GATE: PASS at f9a2448`; CPU rehearsal only, no device run |
| [#42](https://github.com/cklxx/superinfer/pull/42) | Single-real launch instructions | Docs-only commands/evidence/limits recorded; stored-byte loading is not Mirage fused-buffer execution, device UNTESTED |
| [#43](https://github.com/cklxx/superinfer/pull/43) | Remove unused prefix index | `BB-GATE: PASS at b5ad293`; 160 lines and 9 interface entries removed, all 19 audit modules handled |
| [#44](https://github.com/cklxx/superinfer/pull/44) | Shared compile-path resolver and CLI | Bare desktop `COMPILE-PATHS: FAIL`; wheel/OpenMPI PASS; autodiscovered rank-0 `COMPILE-ONLY PASS`, no device launch |
| [#45](https://github.com/cklxx/superinfer/pull/45) | Non-goal deletion summary and keep rulings | `BB-GATE: PASS at 5e878c4`; 15 modules deleted whole, 2 partly, 2 retained; 3,091 lines plus 30 interface entries removed |
| [#46](https://github.com/cklxx/superinfer/pull/46) | Bootstrap NVSHMEM wheel | Fresh local venv `COMPILE-PATHS: PASS`; wheel 3.8.0 and host-library link installed; `BB-GATE: PASS at 7eae10b` |
| [#47](https://github.com/cklxx/superinfer/pull/47) | Node compile-dependency preflight | Bare desktop `FAIL compile-paths`; wheel/OpenMPI `OK compile-paths`; actual Ubuntu node discovery UNTESTED |
| [#48](https://github.com/cklxx/superinfer/pull/48) | DSpark plan/cut cross-check | `DSPARK-BENCH: PASS` with 88 collectives/step (7 draft + 81 target); tampered target count 80 gives FAIL; timing is an estimate |
| [#49](https://github.com/cklxx/superinfer/pull/49) | H200 DSpark requirements | Docs-only SM90 missing-body/head/step-graph checklist; release block size 5 vs cap-8 decision remains open, no device evidence |

Current limits: Engram's host module exists, but the full decoder still lacks token-window/trunk producers; the older blanket code-gap note below does not describe the module. Eight-card device timing/determinism/fabric remain unmeasured and the device run is postponed. Synthetic smokes and CPU dry-runs do not close those gaps.

## Notes that change a decision

- The merge ruling held: `single_card.py` keeps main's one `dry_run(protocol, *, world, cut, ...)`, one `target_plan`, one `device_problem(cards, need_bytes)` and one `bench()`; lead3's `release_cut(world, protocol)` is unchanged and `dry_run_cut` is a two-line wrapper onto `dry_run`. `tests/mpk/test_bench_layouts.py` went from 9 to 12 test functions and lost none. `run_preflight.py` keeps both `--ranks` and `--smoke-checkpoint`.
- `scripts/build-mirage-native.sh`: the `$ROOT`/`$Z3LIB` red-on-arrival from `2d744a2` is fixed in `cadf007`. The packed-codegen check now runs after the install, with the node `$PY` (`scripts/check-mirage-packed.py` needs torch, which the build venv lacks). `bash -n scripts/build-mirage-native.sh` exits 0; real build not re-run (no change in `si-green`).
- The G4 `fake` count scans tracked and untracked-but-not-ignored `.py` only, so the gitignored `runtime/deps/` (225 cutlass hits after a native build) is not counted: `git ls-files -co --exclude-standard superinfer tests | grep '[.]py$' | xargs grep -li fake | wc -l` -> `0`, also with a planted `runtime/deps/cutlass/test/probe.py` containing the word (the old `grep -rni fake superinfer/ tests/ --include=*.py` counts it: `1`). `tests/mpk/test_cpu_runtime.py::test_no_python_file_mentions_the_deleted_runtime` already lists files the same way.
- Item 1 (main green) closes on the black-box gate, not a full suite (rule change 12:20). `bash /data/tmp/si-briefs/bb-gate.sh` on `si-green` `700347d` (main `36bc44a` + `64e3ddd` + `700347d`) -> `BB-GATE: PASS at 700347d` in 15.7 s (http-contract `14 passed, 0 failed`, 3 synthetic smokes, `BENCH-eight-W4A8: PASS dry-run`, `SMOKE-W4A8: DRY-RUN PASS`). The stale `test_local_snapshot_is_linked_not_copied...` now follows the manifest route (`64e3ddd`, stricter asserts `700347d`); the `test_manifest_crosscheck.py` copy-journal failure is fixed on `si-manifest`.
- A worktree needs the `.venv` link and `LD_LIBRARY_PATH`. Without the venv link, 22 dspark tests fail on `/data/tmp/wt-merge3/.venv/bin/python: no such file`; that is a worktree artifact, not a code verdict.
- `main` moved outside the merge window three times today: `1015bd1` (04:41, re-applies the `test_tma_native_plan` skip that `e8f0e67` reverted at 04:12), `295e616` (04:48), `bae744a` (04:52). Recorded as violations. The window merge then took `main` = `bae744a`.
- ckl box (`RTX 4070 Ti SUPER` 16 GB, gcc 16.2.1, CUDA 13.4): unsupported environment, so its result is an environment verdict, not a code verdict.
- Engram stays a code gap, not a card gap: 29.5 GiB of headroom per rank with both tables resident.
