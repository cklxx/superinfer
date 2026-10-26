# STATUS — MPK V4.1 gates

Measured on `lead3` at `73d2272` (the `fix/tma-align` merge, 8 commits), 2026-10-26 20:50-20:57 CST.
Commands ran in `superinfer-wt/LEAD3` with `CUDA_HOME=~/.cache/superinfer/cuda-12.8` and `$CUDA_HOME/lib64` on `LD_LIBRARY_PATH`:
the native emitter links `libcudart.so.12`, and this box ships CUDA 13.4.

| gate | number | threshold | pass | commit | measured (CST) |
|---|---|---|---|---|---|
| G1 coverage | `901` ops, `901` wired, `unwired={}`, `plan_gaps={}`, `refused` = the Engram refusal | every plan op mapped or named | PASS | 73d2272 | 20:53 |
| G2 launch path | `0` | `grep -c NotImplementedError superinfer/mpk/builders/bind.py` = 0 | PASS | 73d2272 | 20:50 |
| G3 wall | `0` hits outside `adapters/mirage/` | hits only under `adapters/mirage/` | PASS | 73d2272 | 20:50 |
| G4 two real adapters | tracked-python `fake` `0`; portable `119 passed, 295 deselected` in 85.24 s; full `257 passed, 77 skipped` in 281.01 s | fake 0 and portable green | PASS | 73d2272 | 20:51 |
| G5 build env | exit `1`, 4 REFUSED (CUDA 13.4 `dim3`, gcc 16 `target_compile_features`, no python 3.12 at /workspace/v312, no `libz3.so`) | refuses on the measured mismatch | PASS | 73d2272 | 20:49 |
| G6 CPU path | `tests/mpk/test_serve_path.py` `2 passed` in 4.99 s; `smoke-w4a8.sh --dry-run` exit `0`, ttft 485.267 ms, itl p50 29.31 / p95 32.723 ms, ids `[1491, 2516, 4737, 8004, 24938, 19968, 31464, 23220]`, deterministic | one HTTP request returns prompt-dependent ids and writes a run log | PASS | 73d2272 | 20:56 |
| G7 device smoke | plan half green: `tests/mpk/test_tma_native_plan.py` `4 passed`, `0` unaligned output bases of `4977` on the H200 fixture and `0` of `67289` on the full plan, task 155 output keeps the allocation base (offset `0`, was `272`). Device half unchanged: 8 tokens over HTTP at 4 layers, 427.57 tok/s warm; the 2048 + 256 fixture OOM`d at launch 6 (128 to 133.9 GB) | tokens return and the peak stays inside 0.85 x 141 GB | PLAN PASS, DEVICE BLOCKED: needs card | 73d2272 | 20:52 |
| G8 measured run | `weights.FusedLoader` holds one buffer per plan weight; the probe projects 63.04 GB against a 66 GB target; four metrics, per-kernel table and 32-token diff still need the 8 cards | four metrics + per-kernel table + 32-token diff on 8 cards | BLOCKED: needs a card | 73d2272 | 20:57 |

## Notes that change a decision

- The task-155 fix is patch `0007-linear-swapab-allocation-base.patch` plus `tma.cuh` and `linear_swapAB_hopper.cuh`; the cython extension must be rebuilt or the fault survives. A stale `_native/core` measured `offset 272` instead of `0` at 20:44; `build-mirage-native.sh` took 76 s and the 4 tests then passed.
- G4 needs `LD_LIBRARY_PATH`: the native emitter links `libcudart.so.12`, so `test_tma_native_plan.py` fails at import without it. Failing is wrong here: a missing shared library is not a code verdict.
- `main` moved outside the merge window: full merges at 19:52 (`32ca0ec`, `d9e1a16`, `c5271df`) and a direct commit at 20:18 (`ffb0643`). Recorded as a violation. Those three carry the fix for the two red tests main had at `da724a2`: `test_single_card.py` and `test_bench_w4a8.py`.
- `lead3` does not contain `main`: three conflicting files, and the ruling is to declare the capability and bind through `bind_runtime`, not to take either side wholesale (`docs/reports/audit-main-2026-10-26.md`). That merge is the lead's open item.
- Engram stays a code gap, not a card gap: 29.5 GiB of headroom per rank with both tables resident.
