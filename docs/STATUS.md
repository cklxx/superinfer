# STATUS — MPK V4.1 gates

Supervisor cycle on `lead3`, 2026-10-26 18:19–19:43 CST (UTC+08:00). Accepted code remains through `7277e13`;
`f0b2d6d` is a concurrent ledger-only commit. Reviewed candidate `b7d3e5f` is **not merged**.
The revision column identifies the exact source measured. CPU-only environment: existing Python 3.12 venv on PATH,
`PY` set to its Python, `PYTHONPATH=.`, `SUPERINFER_RUN_GPU=0`, hidden CUDA, one-thread CPU libraries and offline HF.
Every shell invocation in this supervisor cycle starts with `export TMPDIR=/data/tmp`.

| gate | number | threshold / command | pass | commit | measured (CST) |
|---|---|---|---|---|---|
| G1 coverage | `901/901`; `unwired={}`; `plan_gaps={}`; full Engram path refused | `export TMPDIR=/data/tmp; python -m superinfer.mpk.adapters.mirage.wire --coverage tests/server/models/checkpoints/deepseek_v4_1/config.json` — every emitted op mapped or named | PASS | 22d7c78; also b7d3e5f (unmerged) | 18:46; 19:33 |
| G2 launch path | `0` NotImplementedError sites | `export TMPDIR=/data/tmp; grep -c NotImplementedError superinfer/mpk/builders/bind.py` — count 0; grep exits 1 for no match | PASS | fe4580c; file unchanged in b7d3e5f | 18:20; 19:33 |
| G3 wall | `0` lowercase Python hits outside the Mirage adapter | `export TMPDIR=/data/tmp; git grep -n mirage -- 'superinfer/**/*.py' ':!superinfer/mpk/adapters/mirage/**'` — no hits | PASS | 22d7c78; also b7d3e5f (unmerged) | 18:46; 19:33 |
| G4 two real adapters | Accepted source: MPK `238 passed, 77 skipped` / 284.07 s; portable `114 passed, 281 deselected` / 109.04 s. Unmerged candidate: MPK `249 passed, 77 skipped` / 603.94 s; portable `117 passed, 289 deselected` / 124.77 s. Python `fake` hits `0` | `export TMPDIR=/data/tmp; pytest tests/mpk -q`; `export TMPDIR=/data/tmp; pytest -q -m portable`; `export TMPDIR=/data/tmp; git grep -ni fake -- 'superinfer/**/*.py'` — both suites green, no Python hits | PASS (candidate suites also green) | 22d7c78 accepted; b7d3e5f unmerged | 18:45–18:50; 19:12–19:22 |
| G5 build env | exit `1`, 4 REFUSED: CUDA 13.4, gcc 16, missing `/workspace/v312/bin/python`, missing `libz3.so` | `export TMPDIR=/data/tmp; env -u PY bash scripts/build-mirage-vendor.sh --check-env` — explicit environment refusal | PASS (expected refusal) | fe4580c; environment unchanged | 18:20 |
| G6 CPU path | Baseline: HTTP `200`, `32` IDs, blackbox `14/0`, run log `490125` bytes / `2895` records, exit `0`. Candidate: HTTP `200`, `32` IDs, blackbox `14/0`, only `3/5` S3 measurements; exit `1`; no collected `run.jsonl`, `summary.json` or comparison; `0 GPU-min` | `export TMPDIR=/data/tmp; bash scripts/run-v41-mpk.sh --dry-run` (baseline); `export TMPDIR=/data/tmp; RUNS=/data/tmp/lead3-supervisor/final-subset-runs MPK_PORT=30931 DEEPINFER_PORT=30930 bash scripts/run-v41-mpk.sh --dry-run --drop-engram-layers` (candidate) — real HTTP tokens plus non-empty collected run log | Baseline PASS; candidate RED / ESCALATED; held unmerged | fe4580c baseline; b7d3e5f candidate | 18:24–18:26; 19:25–19:38 |
| G7 device smoke | `0` device runs in this CPU-only cycle; historical four-layer H200 report records a TMA alignment fault, without a tested revision | `export TMPDIR=/data/tmp; bash scripts/run-v41-mpk.sh --smoke` on H200 — tokens and device runtime required; not executed this cycle | BLOCKED / escalated | current release guard verified at b7d3e5f; historical report added by 9992496 | 19:33; historical report 08:33 |
| G8 measured run | `0` 8-card measurements; release tables plus weights `82.09/111.62 GiB` per rank; `29.52 GiB` headroom | `export TMPDIR=/data/tmp; bash scripts/run-v41-mpk.sh <V4.1>` on 8 H200 — four metrics, per-kernel table and 32-token diff; not executed | BLOCKED / escalated | 0f4e3c2 header arithmetic; full guard also b7d3e5f | 18:36; 19:33 |

## The single release blocker

Full release Engram integration/device execution remains absent: the decoder HC integration, SM90 row gather and gate,
and `engram_nvshmem_get` across ranks. Host hashing matches 36000 independent reference IDs; local BF16 gather,
KV projection and gate execute through explicit CPU module subplans with supplied inputs. Those subplans do not
establish full release decoder or device support. Memory is not the blocker.

G7/G8 remain escalated, with no device attempt authorized. The preflight/subset candidate also has an explicitly
escalated **G6 candidate acceptance failure**: its second bounded CPU workload attempt did not collect the required
run artifacts. It is held outside `lead3`, and no third attempt was launched. No accepted code was reverted or weakened.

## Review and evidence

- Merged `cx-engram2` hash commit `0a3c705` as `2c8ae2f`; merged through `22d7c78` as `0474f17`.
  Both merge commits quote the supervisor's personally run MPK and portable suite tails.
- Reviewed `cx-runpreflight` through `7a3c9ba` in detached candidate `b7d3e5f`, including integration guards,
  exact capacity arithmetic and failed-server cleanup. Its exact tested tree is `f1ab6c4b2e20169f749c5fb845f7507e3ecd2029`.
  The candidate's suites passed; its full CPU subset rehearsal did not. The later worker four-layer change `e50951f`
  is not merged or covered by the candidate's test results. Review is supervisor-owned, no longer queued as pending.
- Candidate default dry preflight correctly refused with exit `3`, printed `STEP preflight ... PASS (expected Engram
  refusal; no model loaded)`, and charged `0 GPU-min`. The explicit subset retained dropped layers `[1,14]` in the
  plan and session. Three S3 measurements returned 256 tokens each before the 720 s workload cap; the MPK step ended
  `exit=1 824s FAIL` after server cleanup. Collection/comparison were not reached. Failure cleanup exited without
  leaving its server alive. The ledger's failure text is only the CPU-cap announcement, not a precise timeout code.
- Header arithmetic: 984 ops/rank, 81 collectives/rank, 393227699200 table bytes = 366.22 GiB total / 45.78 GiB per
  rank, plus 36.32 GiB weights/rank. Exact bytes round to 82.09 GiB; 82.10 sums rounded components.
- Concurrent commit `f0b2d6d` preserved an earlier H200 TMA report and dispatches to CX1/CX3. The report at
  `docs/reports/h200-run-2026-10-26.md` was added at 08:33 by `9992496`; it describes a four-layer fixture and does
  not identify its tested commit. Task type 155 is `TASK_LINEAR_SWAPAB_HOPPER`, but the historical fault is not a
  device measurement of `7277e13` (created at 18:50), nor proof that the full release passes the Engram guard.
  The concurrent portable rerun log independently contains `114 passed, 281 deselected` in 368.38 s; its CPU
  script log confirms HTTP/blackbox success but, when inspected, had no final collection/exit evidence.
- The concurrent audit reported remote pushes and a main/lead3 merge conflict in the bench, single-card adapter
  and tests. Those actions were not performed in this supervisor cycle. Existing main commits and worker dispatches
  are preserved; no main merge, rebase, pull, dependency installation, rental or checkpoint download was performed here.
- Python `fake` hits are 0; the 22 pre-existing vendored C++ occurrences are outside that scan. Unrelated files were
  not modified by this cycle. Full commands, suite tails and artifact paths: `docs/reports/lead3-supervisor.md`.
