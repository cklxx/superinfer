# STATUS — MPK V4.1 gates

Supervisor cycle 2026-10-26 23:29-23:45 CST. Measured revision: **main `7e25ae4`**, the tree the first H200 run used.
Command prefix for every row: `export TMPDIR=/data/tmp PYTHONPATH=. SUPERINFER_RUN_GPU=0 CUDA_VISIBLE_DEVICES=`
and `PY=/home/ckl/projects/superinfer/.venv/bin/python`.

| gate | number | threshold / command | pass | commit | measured |
|---|---|---|---|---|---|
| G1 coverage | `901/901` wired, `unwired={}`, `plan_gaps={}`, Engram still refused | `$PY -m superinfer.mpk.adapters.mirage.wire --coverage tests/server/models/checkpoints/deepseek_v4_1/config.json` | PASS | 7e25ae4 | 23:36 |
| G2 launch path | `0` | `grep -c NotImplementedError superinfer/mpk/builders/bind.py` | PASS | 7e25ae4 | 23:36 |
| G3 wall | `0` hits outside the adapter | `git grep -n mirage -- "superinfer/**/*.py" ":!superinfer/mpk/adapters/mirage/**"` | PASS | 7e25ae4 | 23:36 |
| G4 two real adapters | `280 passed, 77 skipped` in 459.68 s; portable `115 passed, 322 deselected` in 105.48 s; Python `fake` hits `0` | `$PY -m pytest tests/mpk -q` and `$PY -m pytest -q -m portable` and `git grep -ni fake -- "superinfer/**/*.py"` | PASS | 7e25ae4 | 23:41 |
| G5 build env | exit `1`, four REFUSED: CUDA 13.4, gcc 16, no `python 3.12` at the pinned path, no `libz3.so` | `env -u PY bash scripts/build-mirage-vendor.sh --check-env` | PASS as expected refusal | 7e25ae4 | 23:36 |
| G6 CPU path | `/health` 200, request returns prompt-dependent ids, `run.jsonl` 2895 records / 490125 B, ledger `0 GPU-min` | `bash scripts/run-v41-mpk.sh --dry-run` | PASS, not re-run this cycle, evidence at fe4580c | fe4580c | 18:26 |
| G7 device smoke | **FAIL, not admissible.** One H200 ran the W4A8 subset: 113.59 tok/s, ITL p50 8.804 ms, TTFT 17978.3 ms, peak HBM 62823202816 B, drift on warmup 1 to 8, `commit` field null | `W4A8_DROP_ENGRAM=1 bash scripts/smoke-w4a8.sh` on one H200 | FAIL | 38fcc03 | 22:01 |
| G8 measured run | `0` eight-card runs. Tables fit `82.10 / 111.62 GiB` per rank with `29.52 GiB` headroom | `bash scripts/run-v41-mpk.sh <V4.1>` on eight H200 | BLOCKED, needs eight cards | 7e25ae4 | 23:45 |

## The single blocker

G7 is red and it is red for one reason: two requests in one process return different token ids on the device.
The CPU path of the same protocol returns identical ids, so the drift is device-only.
A per-request reset does not exist on the device path: `_generate_device` calls `runtime.kernel().generate` and nothing frees or resets, while `_generate_cpu` calls `runtime.free` after every request.
An eight-card benchmark taken on this path would produce numbers nobody can reproduce, so G8 cannot start.

Memory is no longer a question. The device peak is 62.82 GB against a static ledger of 62.19 GB, so the old 133.9 GB figure was per-launch residue, not capacity.

## Review debt and workers

`main` `7e25ae4` and `lead3` `f587ed9` have diverged. `lead3` holds ten commits `main` lacks; `main` holds the device smoke switch and the H200 report.
Merging `main` into `lead3` conflicts in `adapters/cpu/runtime.py`, `adapters/mirage/single_card.py`, `tests/mpk/test_bench_layouts.py` and `tests/mpk/test_bench_w4a8.py`. cx-2 holds that brief as `q-cx2/13.md`.
cx-3 holds `q-cx3/04.md`: a report must name its source revision with no `.git` present, and the verdict must refuse a report that cannot.
cx-1 is active on the device drift: `superinfer/mpk/adapters/mirage/determinism.py` runs A then B in one process, A in two processes, and A after a runtime rebuild, with logits capture.
Its CPU synthetic run at `60f0806` shows 0 differing ids in all three comparisons, so the harness works and the device half needs the card.

No gate other than G7 is red. Nothing was merged into `main`; the window is closed.
