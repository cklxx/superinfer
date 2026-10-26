# STATUS — MPK V4.1 gates

Measured on `lead3` at `87761a3`, 2026-10-27 03:00-03:20 CST.
Two merges land in this cycle: `cx2-integrate-main` (T6 smoke rehearsal, preflight `--smoke-checkpoint`) and
`cx-engram-plan-audit` (CPU DSpark executor and bench). `lenv` = `CUDA_HOME=~/.cache/superinfer/cuda-12.8`, `lib64` on
`LD_LIBRARY_PATH`, because the native emitter links `libcudart.so.12` and this box ships CUDA 13.4.

| gate | number | threshold | pass | commit | measured (CST) |
|---|---|---|---|---|---|
| G1 coverage | `901` ops, `901` wired, `unwired={}`, `plan_gaps=[]`, `refused` = the Engram refusal | every plan op mapped or named | PASS | 87761a3 | 03:05 |
| G2 launch path | `0` | `grep -c NotImplementedError superinfer/mpk/builders/bind.py` = 0 | PASS | 87761a3 | 03:14 |
| G3 wall | `0` hits outside `adapters/mirage/` | hits only under `adapters/mirage/` | PASS | 87761a3 | 03:14 |
| G4 two real adapters | portable `150 passed, 398 deselected` in 96.53 s; full suite `463 passed, 102 skipped, 0 failed` in 572.37 s; tracked-python `fake` `0` | fake 0 and portable green | PASS | 87761a3 | 03:14 |
| G5 build env | exit `1`, 4 REFUSED (CUDA 13.4 `dim3`, gcc 16 `target_compile_features`, no python 3.12 at /workspace/v312, no `libz3.so`); the wrapper exits 0 and prints `ENV REFUSED: 4 problem(s)` | refuses on the measured mismatch | PASS | 87761a3 | 02:52 |
| G6 CPU path | dry run `lab/runs/mpk-20261026T190723Z-87761a3/run.jsonl` `2927` rows, `status complete`; two-prompt HTTP check PASS, 32 ids each, prompt 1 starts `2319,13571,18189`, prompt 2 starts `32073,22920,9647`; blackbox `14 passed, 0 failed`; ledger row `dry pending device`, `0` GPU-min | one HTTP request returns prompt-dependent ids and writes a run log | PASS | 87761a3 | 03:08 |
| G7 device smoke | plan half green: `test_tma_native_plan.py` `4 passed` (allocation-base assertions), `test_smoke_rehearsal.py` `9 passed` (head-plan and 66 GB budget audited before any device query), `test_run_preflight.py` `5 passed` | tokens return and the peak stays inside 0.85 x 141 GB | PLAN PASS, DEVICE BLOCKED: needs card | 87761a3 | 03:10 |
| G8 measured run | `weights.FusedLoader` holds one buffer per plan weight; the probe projects 63.04 GB against a 66 GB target; four metrics, per-kernel table and 32-token diff still need the 8 cards | four metrics + per-kernel table + 32-token diff on 8 cards | BLOCKED: needs a card | 87761a3 | 03:10 |

## Notes that change a decision

- **G4's literal command is now 225, not 0.** All 225 hits live in an untracked vendored CUTLASS tree under
  `superinfer/mpk/adapters/mirage/runtime/deps/cutlass/`; `git ls-files` tracks none of it. Tracked python is `0`.
  The gate text must add `--exclude-dir=deps` or read `git ls-files`, else the next cycle reports a red that is not code.
- `cx-engram-plan-audit` and `lead3` each added `superinfer/mpk/adapters/mirage/dspark_bench.py` from scratch, so a
  merge cannot keep both. Took the branch's CPU-capable file and changed one line: `sc.dry_run` returns four values on
  `lead3` (`_, base, reason, refused`), three on the branch, so the dry-run path had `FAIL too many values to unpack`.
  Now `27 passed`.
- `run_preflight.py` needed a two-sided resolve: `--ranks` (capacity audit) beside `--smoke-checkpoint` and
  `--budget-gb` (T6 head-only audit). `14 passed`.
- `cx1-g4-tma-plan-fix` `41ff5db` merges `main` into itself. Merging it into `lead3` drags `main` in, which is the
  lead's open ruling, so it stays unmerged. `gate-diagnostic` `fe9fd88` is based on `main` and stays unmerged too.
- The lead session is quota-blocked until 04:02 UTC; `cx-1`, `cx-2`, `cx-3` are idle after their briefs end.
- **The window merge is not mechanical.** I rehearsed `git merge lead3` into `main` in a throwaway worktree at
  `/data/tmp/merge-check` (main untouched): 59 files, 5197 insertions, and five conflicted files — `single_card.py`,
  `test_bench_layouts.py`, `cpu/runtime.py`, `dspark_bench.py`, `run_preflight.py`. `single_card.py` is a real API fork:
  `main` has `dry_run(protocol, cut=...)` and `measured_alpha`, `lead3` has `dry_run_cut` and `release_cut`.
  No side is a superset. A stale rerere record resolved that file to `main`'s side, which drops `release_cut` and
  breaks `run_preflight`'s and `dspark_bench`'s imports. I moved the record to
  `/data/tmp/quarantine/rr-stale-single_card` and aborted the rehearsal, so the window starts clean.
  This is the lead's open ruling: which `single_card` API survives. The lead session is quota-blocked until 04:03 UTC.
