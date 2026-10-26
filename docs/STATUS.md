# STATUS — MPK V4.1 gates

Supervisor cycle 2026-10-26 23:29-00:00 CST. Two measured revisions: **main `7e25ae4`**, the tree the first H200 run used,
and **`lead3` `2498bb3`**, the integration head after the cx-1 reset merge and the main merge.
Command prefix: `export TMPDIR=/data/tmp SUPERINFER_RUN_GPU=0 CUDA_VISIBLE_DEVICES=` and
`PY=/home/ckl/projects/superinfer/.venv/bin/python`.

| gate | number | threshold | pass | commit | measured |
|---|---|---|---|---|---|
| G1 coverage | `901/901` wired, `unwired={}`, `plan_gaps={}`, Engram refused | PASS | 7e25ae4 | 23:36 |
| G2 launch path | `NotImplementedError` count `0` | PASS | 7e25ae4 | 23:36 |
| G3 wall | `0` mirage hits outside the adapter | PASS | 7e25ae4 | 23:36 |
| G4 adapters, main | `280 passed, 77 skipped` 459.68 s; portable `115 passed, 322 deselected` 105.48 s; Python `fake` `0` | PASS | 7e25ae4 | 23:41 |
| G4 adapters, lead3 | `337 passed, 81 skipped, 4 failed` 626.95 s; portable `126 passed, 376 deselected` 97.66 s; Python `fake` `0` | **RED**, 4 named TMA tests | 2498bb3 | 00:07 |
| G5 build env | exit `1`, four REFUSED: CUDA 13.4, gcc 16, no `python 3.12` at the pinned path, no `libz3.so` | PASS as expected refusal | 7e25ae4 | 23:36 |
| G6 CPU path | `/health` 200, prompt-dependent ids, `run.jsonl` 2895 records / 490125 B, ledger `0 GPU-min` | PASS, evidence at fe4580c, not re-run | fe4580c | 18:26 |
| G7 device smoke | **FAIL.** One H200: 113.59 tok/s, ITL p50 8.804 ms, TTFT 17978.3 ms, peak HBM 62823202816 B, drift warmup 1 to 8, report `commit` null | FAIL | 38fcc03 | 22:01 |
| G8 measured run | `0` eight-card runs; tables `82.10 / 111.62 GiB` per rank, `29.52 GiB` headroom | BLOCKED, needs eight cards | 7e25ae4 | 23:45 |

## G7 cause, found and fixed in code

`WiredKernel.generate` already called `init_request_func`, which resets request ids, steps, qo/kv indptr and the page queue.
The separately allocated model buffers were never cleared: `swa_cache`, `kv_cache_c`, `kv_state`, `kv_c`, index `k`, `k_scale`, `2,831,872 B` per request.
The index logits task scores a static context extent during prefill, so it read rows the current request had not written yet: uninitialized `cudaMalloc` on launch 1, the previous request after that.
`9f94976` clears those buffers before every launch and keeps their addresses. Drift from warmup 1 is exactly what this predicts.

Device evidence in `9f94976` is a real SM89 card: stale index cache changes gathered rows, and the reset restores fresh rows bit for bit, `4 passed in 38.79 s`.
H200 acceptance of the fix is **unmeasured**. No card was rented and none will be.

## Corrections to the previous STATUS

The 18:19 STATUS and the run report listed four suspects for the drift. Suspect 1 said no reset existed anywhere; that was wrong, the kernel-level reset existed and the gap was in the model buffers.
The device peak `62.82 GB` also closes the memory question: the static ledger `62.19 GB` was right and the old `133.9 GB` was per-launch residue.

## Review debt and workers

`lead3` `08d0ae0` and `main` `bebc290` have diverged. `lead3` holds the refactor stack and the reset fix; `main` holds the device smoke switch and the H200 report.
Merging `main` into `lead3` conflicts in `adapters/cpu/runtime.py`, `adapters/mirage/single_card.py`, `tests/mpk/test_bench_layouts.py`, `tests/mpk/test_bench_w4a8.py`. cx-2 holds that brief as `q-cx2/13.md`.
`main` took three more merges outside the window tonight: `8dd17ba`, `cbdfb22`, `bebc290`. That is the fourth violation.
The four TMA failures are pre-existing on `lead3`: `tests/mpk/test_tma_native_plan.py` gives `4 failed in 1.32 s` at `2dd78a4` in a detached tree. They are not caused by the cx-1 merge.

The single blocker stays G7: an eight-card benchmark taken on a path whose single-card output is not yet reproduced on H200 is not evidence.
Nothing was merged into `main`. The window is closed.
