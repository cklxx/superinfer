# STATUS — MPK V4.1 gates

Supervisor cycle on `lead3`, 2026-10-26 19:18–19:55 CST (UTC+08:00), measured at `7277e13`.
The commit column identifies the exact source revision measured, not a later documentation commit.
Commands use the worktree venv, `PYTHONPATH=.`, `SUPERINFER_RUN_GPU=0`, hidden CUDA devices and `TMPDIR=/data/tmp`.

| gate | number | threshold / command | pass | commit | measured (CST) |
|---|---|---|---|---|---|
| G1 coverage | `901` ops, `wired 901`, `unwired {}`, `plan_gaps {}`, Engram still refused, exit `0` | `python -m superinfer.mpk.adapters.mirage.wire --coverage tests/server/models/checkpoints/deepseek_v4_1/config.json` | PASS | 7277e13 | 19:24 |
| G2 launch path | `0` | `grep -c NotImplementedError superinfer/mpk/builders/bind.py` | PASS | 7277e13 | 19:19 |
| G3 wall | `0` hits outside `adapters/mirage/` | `git grep -n mirage -- 'superinfer/**/*.py' ':!superinfer/mpk/adapters/mirage/**'` | PASS | 7277e13 | 19:19 |
| G4 two real adapters | portable `114 passed, 281 deselected` in 368.38 s, exit `0`; Python `fake` hits `0` in tracked code | `pytest -q -m portable`; `git grep -ni fake -- 'superinfer/**/*.py'` | PASS | 7277e13 | 19:27–19:48 |
| G5 build env | exit `1`, 4 REFUSED: CUDA 13.4, gcc 16, no `/workspace/v312/bin/python`, no `libz3.so` | `env -u PY bash scripts/build-mirage-vendor.sh --check-env` | PASS (expected refusal) | 7277e13 | 19:19 |
| G6 CPU path | preflight exit `0`; `/health` 200 after 10 s; first request 32 ids; blackbox `14 passed, 0 failed`; ledger "no stop rule applies", `0` GPU-min | `bash scripts/run-v41-mpk.sh --dry-run` | PASS (CPU synthetic only) | 7277e13 | 19:27–19:31 |
| G7 device smoke | device reached kernel launch, then faulted: `TASK_LINEAR_SWAPAB_HOPPER` (`155`) hands a TMA descriptor `base=0x…c02`, a 2-byte step, `dims=[1,1,8]`. `8` tokens served on the 4-layer fixture; the 2048+256 fixture OOMd at `133.9 GB` peak | `bash scripts/run-v41-mpk.sh --smoke` on H200 | FAIL (TMA alignment) | 7277e13 | device run 08:00 today |
| G8 measured run | `0` 8-card measurements; tables fit at `82.09/111.62 GiB` per rank, `29.52 GiB` headroom | `bash scripts/run-v41-mpk.sh <V4.1>` on 8 H200 | BLOCKED by G7 | 7277e13 | 19:50 |

## The single blocker

The first device fault is not Engram. It is TMA alignment on task type `155`
(`TASK_LINEAR_SWAPAB_HOPPER`): the kernel is handed a bf16 slice base that advances `2` bytes per task, so
`make_tma_copy` refuses it. `wire.py:300-330` already documents the 16-byte rule and the device still saw `0x…c02`,
so a guard misses a path or a column slice is passed as a base. This is fixable on CPU and it is dispatched to `cx-1`.

Engram stays refused by `G1` and no guard was relaxed. Memory is not the blocker.

## Review and evidence

- `lead3` is pushed: `origin/lead3` and `amd/lead3` both at `7277e13`, 8 commits ahead of `fe4580c`.
- `main` took `d4707d8` (19:05) and `da724a2` (19:20) outside the merge window. Both are preserved on `audit-main`.
  `git merge main` into `lead3` conflicts in `scripts/bench-w4a8.sh`,
  `superinfer/mpk/adapters/mirage/single_card.py` and `tests/mpk/test_single_card.py`: `main` carries an MPI rank path,
  `lead3` carries the `world=` cut through `bind_runtime` plus the REFUSED verdict. Aborted, handed to the lead as a design decision.
- `G6` first read FAIL at 19:26: preflight refused the dirty worktree (`?? scripts/dspark/`). The artifacts were a worker's
  uncommitted output, moved to `/data/tmp/dspark-artifacts-7277e13`; no code changed and the gate then passed.
- Dispatched `q-cx1/sup-tma155.md` (TMA alignment, plan-level test asserting `base % 16 == 0`) and
  `q-cx3/sup-drop-engram-accounting.md` (per-rank dropped bytes, `subset_bytes + dropped_bytes == wired_bytes`).
- Killed `CX4`: its prompt was superseded and it sat at `ef75283` for 88 minutes.
