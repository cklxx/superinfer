# STATUS — MPK V4.1 gates

Measured on `lead3-main2` at `ab5d2ea`, 2026-10-27 07:16-07:22 CST. Worktree `/data/tmp/wt-merge3`.
Environment: `PYTHONPATH=. SUPERINFER_RUN_GPU=0 CUDA_VISIBLE_DEVICES=`, `CUDA_HOME=~/.cache/superinfer/cuda-12.8`, `LD_LIBRARY_PATH=$CUDA_HOME/lib64`, `.venv` link to the main checkout.

| gate | number | threshold | pass | commit | measured (CST) |
|---|---|---|---|---|---|
| G1 coverage | `901` ops, `901` wired, `unwired={}`, `plan_gaps={}`, `refused` = the Engram refusal | every plan op mapped or named | PASS | ab5d2ea | 07:18 |
| G2 launch path | `0` | `grep -c NotImplementedError superinfer/mpk/builders/bind.py` = 0 | PASS | ab5d2ea | 07:16 |
| G3 wall | `0` hits outside `adapters/mirage/` | hits only under `adapters/mirage/` | PASS | ab5d2ea | 07:16 |
| G4 two real adapters | tracked-python `fake` `0`; portable `150 passed, 435 deselected, 0 failed` in 96.72 s | fake 0, editable install gone, portable green | PASS | ab5d2ea | 07:19 |
| G5 build env | exit `1`, 4 REFUSED (CUDA 13.4 `dim3`, gcc 16 `target_compile_features`, no python 3.12, no `libz3.so`) | refuses on the measured mismatch | PASS | ab5d2ea | 07:21 |
| G6 CPU path | `tests/mpk/test_serve_path.py` `2 passed` in 4.91 s | one HTTP request returns prompt-dependent ids | PASS | ab5d2ea | 07:21 |
| G7 device smoke | plan half `4 passed` in 4.87 s on a fresh `scripts/build-mirage-native.sh` build; device half unchanged: 8 tokens at 4 layers, 427.57 tok/s warm | tokens return and the peak stays inside 0.85 x 141 GB | PLAN PASS at ab5d2ea, DEVICE BLOCKED: needs card | ab5d2ea | 07:20 |
| G8 measured run | dry-run `BENCH-eight-W4A8: PASS dry-run planning only`, exit `0`: `984` ops on each of 8 ranks, `46408` packed tensors, max rank `36.32 GiB` against budget `0.85 x 111.62 GiB`, `81` collectives per token = `2.809 ms` at alpha `34.68 us`; the four metrics, the per-kernel table and the 32-token diff still need the eight cards | four metrics + per-kernel table + 32-token diff on 8 cards | DRY-RUN PASS at ab5d2ea, DEVICE BLOCKED: needs a card | ab5d2ea | 07:29 |

## Notes that change a decision

- `scripts/build-mirage-native.sh` is green again (`ab5d2ea`). Two defects, both fixed by moving the packed-codegen check after the four `install_file` calls and running it with `$PY`: it read `$ROOT` and `$Z3LIB`, which the script never defines under `set -u`, and it ran in the build-only venv, which has no torch. Now: `CUDA_HOME=~/.cache/superinfer/cuda-12.8 bash scripts/build-mirage-native.sh` exits `0`, installs `libabstract_subexpr.so` (3 124 592 B), `libformal_verifier.so` (3 394 024 B), `libcudart.so.12` (728 800 B), `core.cpython-312-x86_64-linux-gnu.so` (10 774 840 B, CUDA 12.8) and prints the honest line `native codegen emitted v41_linear_packed_hopper_impl v41_moe_packed_hopper_impl (meta tensors, target_cc=90)`.
- G7 plan half needs those artefacts; that is why it skipped on `1787dce` and passes on `ab5d2ea`. The skip reason in `tests/mpk/test_tma_native_plan.py` reads `needs a device`, which is wrong for this case: the solver is a build artefact, not a card. Now that the build is green the skip is unreachable, so it stays.
- G4's raw command `grep -rni fake superinfer/ --include=*.py | wc -l` reads `225` after a build, all of it cutlass's own vendored tests under the gitignored `runtime/deps/cutlass/test/python`. Count tracked files: `git ls-files superinfer | grep '\.py$' | xargs grep -li fake | wc -l` = `0`.
- Portable went `150 passed, 1 skipped, 431 deselected` → `150 passed, 435 deselected`: the four `test_tma_native_plan.py` tests no longer skip, and no test was weakened.
- G8's deviceless half is now measured: `scripts/bench-eight-w4a8.sh --dry-run` exits `0` and names every unmeasured item (`HBM`, `fabric`, `mpirun`, device timing, determinism). The plan side is clean: no unmapped op, `984` ops per rank, `36.32 GiB` on the largest rank, `2.809 ms` of collective per token.
- No branch holds an unreviewed commit: every remote branch is `0` ahead of `lead3-main2`.
- ckl box (`RTX 4070 Ti SUPER` 16 GB, gcc 16.2.1, CUDA 13.4): unsupported environment, so its result is an environment verdict, not a code verdict. G5's four REFUSED lines are that verdict, measured here.
- Deviceless gates left: G7 device half and G8 need one SM90 card; nothing else is blocked.
