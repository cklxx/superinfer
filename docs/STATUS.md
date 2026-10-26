# STATUS — MPK V4.1 gates

Measured on `lead3` at `6ce49cf` (the `merge-main-into-lead3` fast-forward, 36 commits), 2026-10-26 21:58-22:06 CST.
Commands ran in `superinfer-wt/LEAD3` with `PY=/home/ckl/projects/superinfer/.venv/bin/python`, `PYTHONPATH=.`,
`SUPERINFER_RUN_GPU=0`, `CUDA_HOME=~/.cache/superinfer/cuda-12.8` and `$CUDA_HOME/lib64` on `LD_LIBRARY_PATH`.

| gate | number | threshold | pass | commit | measured (CST) |
|---|---|---|---|---|---|
| G1 coverage | `901` ops, `901` wired, `unwired={}`, `plan_gaps={}`, `refused` = the Engram refusal | every plan op mapped or named | PASS | 6ce49cf | 21:59 |
| G2 launch path | `0` | `git grep -c NotImplementedError 6ce49cf -- superinfer/mpk/builders/bind.py` = 0 | PASS | 6ce49cf | 21:57 |
| G3 wall | `0` files outside `adapters/mirage/` | `git grep -l mirage 6ce49cf -- 'superinfer/**/*.py'` minus the adapter dir is empty | PASS | 6ce49cf | 21:57 |
| G4 two real adapters | tracked-python `fake` `0`; portable `126 passed, 339 deselected` in 127.21 s; full `308 passed, 77 skipped` in 353.59 s | fake 0 and portable green | PASS | 6ce49cf | 22:00-22:06 |
| G5 build env | exit `1`, 4 REFUSED (CUDA 13.4 `dim3`, gcc 16 `target_compile_features`, no python 3.12 at /workspace/v312, no `libz3.so`) | refuses on the measured mismatch | PASS | 6ce49cf | 21:59 |
| G6 CPU path | two prompts over HTTP on the CPU adapter: 32 ids each, distinct (`[2319, 13571, ...]` vs `[32073, 22920, ...]`), blackbox `14 passed, 0 failed`, `run.jsonl` 2927 records / 488 KB, `run-v41-mpk.sh --dry-run` exit `0` | one HTTP request returns prompt-dependent ids and writes a run log | PASS | 6ce49cf | 21:58-22:00 |
| G7 device smoke | plan half green (`test_tma_native_plan.py` inside the 308); device half unchanged: 8 tokens at 4 layers, 427.57 tok/s warm, and the 2048 + 256 fixture peaks 133.9 GB against the 119.85 GB budget | tokens return and the peak stays inside 0.85 x 141 GB | PLAN PASS, DEVICE BLOCKED: needs card | 6ce49cf | 22:06 |
| G8 measured run | four metrics, per-kernel table and 32-token diff still need 8 cards; weights fit 82.10 of 111.62 GiB per rank with Engram resident | four metrics + per-kernel table + 32-token diff on 8 cards | BLOCKED: needs a card | 6ce49cf | 22:06 |

## The single blocker

A card. G7 and G8 are the only red gates, and both are red for the missing H200, not for the code: the plan half of
G7 is green at `0` unaligned output bases, and the CPU path serves two distinct prompts. The one number that would
still fail on a rented card is the smoke's own peak: 133.9 GB at 2048 + 256 against a 119.85 GB budget, so the card
would buy an OOM, not a measurement, until the peak comes down.

Engram stays a code gap, not a card gap: 29.5 GiB of headroom per rank with both tables resident.

## Notes that change a decision

- `lead3` fast-forwarded `b85d2f4` to `6ce49cf` this cycle: 36 commits, 0 behind. It carries `3e0279b` (main into lead3
  with the audited runtime and bench fixes), `7da1c99` (one runtime Python for the node bootstrap) and cx-1's
  fresh-clone proof. The three conflicting files were resolved on the `bind_runtime` ruling, not by taking one side.
- `main` moved at 21:19 outside the merge window (`1fdc5a4` and three merge commits beneath it). Recorded as a
  violation. `refactor-5 5564e5d`, `refactor-6 7db1f56`, `refactor-7 b055683` sit on top and wait for 05:00.
- G4 needs `LD_LIBRARY_PATH` for `libcudart.so.12`; without it the native emitter test fails on import, which is not a
  code verdict. The native core was rebuilt this cycle (28 s) before the suite ran.
- Workers: cx-1, cx-2, cx-3 and the audit worker were all idle for 15 to 140 minutes at 22:00. Four tasks issued:
  cx-1 the one-card peak account, cx-2 the refactor-5/6/7 stack, cx-3 the Engram pieces the CPU adapter can host, and
  the audit worker items 5-7 of its review.
