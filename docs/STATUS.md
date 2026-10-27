# STATUS — MPK V4.1 gates

Measured 2026-10-27 08:20-08:30 CST on `lead3-ready16` = `140f5db` (main `4f6ecce` merged into `lead3-main2`),
which is the candidate a rented node should run. Worktree `/data/tmp/wt-ready16`, `.venv` linked to the main checkout,
`PYTHONPATH=. SUPERINFER_RUN_GPU=0 CUDA_VISIBLE_DEVICES=`.

| gate | number | threshold | pass | commit | measured (CST) |
|---|---|---|---|---|---|
| G1 coverage | `901` ops, `901` wired, `unwired={}`, `plan_gaps={}`, one named Engram refusal | every plan op mapped or named | PASS | 4f6ecce | 08:22 |
| G2 launch path | `0` | `grep -c NotImplementedError superinfer/mpk/builders/bind.py` = 0 | PASS | 4f6ecce | 08:19 |
| G3 wall | `0` hits outside `adapters/mirage/` | hits only under `adapters/mirage/` | PASS | 4f6ecce | 08:19 |
| G4 two real adapters | `fake` `0`; portable `150 passed, 1 skipped, 431 deselected` in 99.45 s | fake 0, portable green | PASS | 4f6ecce | 08:26 |
| G5 build env | exit `1`, 4 REFUSED (CUDA 13.4 `dim3`, gcc 16 `target_compile_features`, no python 3.12 at /workspace/v312, no `libz3.so`) | refuses on the measured mismatch | PASS | 140f5db | 08:21 |
| G6 CPU path | `tests/mpk/test_serve_path.py` `2 passed` in 5.04 s | one HTTP request returns prompt-dependent ids | PASS | 4f6ecce | 08:22 |
| G7 device smoke | plan half `4 passed` in 4.87 s after `scripts/build-mirage-native.sh` exit `0`; device half needs the card | tokens return, peak inside 0.85 x 141 GB | PLAN PASS at 140f5db, DEVICE BLOCKED: needs card | 140f5db | 08:20 |
| G8 measured run | dry-run exit `0`: 81 collectives x 34.68 us = `2.809 ms/token`, shard `64.78 GB`/rank; four metrics UNMEASURED | four metrics + per-kernel table + 32-token diff on 8 cards | BLOCKED: needs a card | 140f5db | 08:21 |

## Notes that change a decision

- `140f5db` is the first commit where the native core builds on top of main: `build-mirage-native.sh` exit `0`,
  installs `libabstract_subexpr.so` (3,124,592 B), `libformal_verifier.so`, `libcudart.so.12`, the 2229-header deps and
  `core.cpython-312-x86_64-linux-gnu.so` (10,774,840 B, CUDA 12.8). The G7 plan half is `4 passed` there.
- `main` alone is still red on that build: it carries the broken script from `2d744a2`. The fix is `ab5d2ea`, which sits on
  the lead3 line and must enter `main` inside the merge window.
- `main` moved outside the merge window: `6bde629` 07:34, `19da66f` 07:38, `4f6ecce` 07:39, all from the `codex-eight`
  worker. Recorded as a violation, fourth of the day. Their content is good: the recipe is measured on a real 8xH200 and
  the shard reader is now bounded, so the checkpoint is read by range instead of copied twice.
- The card is now a money block, not a scheduling one: `vastai show user` reports credit `0.00` and `show instances` is
  empty. The first eight-card attempt cost `$128` at `$48.95/h` for 9,410 s and died on a bug in the shard reader, so
  G7 device and G8 stay unmeasured until the balance is topped up.
- ckl box (RTX 4070 Ti SUPER 16 GB, gcc 16.2.1, CUDA 13.4) stays an environment verdict, not a code verdict: G5 refuses it.
