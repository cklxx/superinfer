# STATUS — MPK V4.1 gates

Measured on `lead3` at `393ce50` (Task 10: `--mpk-ranks N` is the (N,N,N) TP/EP cut), 2026-10-26 13:30-13:50 CST.
Every number came from the command in the threshold column, run in the `superinfer-wt/LEAD3` checkout.

| gate | number | threshold | pass | commit | measured (CST) |
|---|---|---|---|---|---|
| G1 coverage | full plan `901` ops, `resolve` `901` steps, gaps `0`, unmodeled 4 keys (`hc_mult`, `engram_layer_ids`, `candidate_topk_blocks`, `quantization_config`); synthetic-4 `98`/`98`, gaps `0` | every plan op mapped or named | PASS | 393ce50 | 13:38 |
| G2 launch path | `0` | `grep -c NotImplementedError superinfer/mpk/builders/bind.py` = 0 | PASS | 393ce50 | 13:29 |
| G3 wall | `0` hits outside `adapters/mirage/` | hits only under `adapters/mirage/` | PASS | 393ce50 | 13:29 |
| G4 two real adapters | `fake 0`; portable `82 passed, 245 deselected` in 51.77 s; full `231 passed, 96 skipped, 0 failed` in 139.28 s | fake count 0 and portable green | PASS | 393ce50 | 13:33 |
| G5 build env | exit `1`, 4 REFUSED (CUDA 13.4 `dim3`, gcc 16 `target_compile_features`, no python 3.12 at /workspace/v312, no `libz3.so`) | refuses on the measured mismatch | PASS | 393ce50 | 13:44 |
| G6 CPU path | `tests/mpk/test_serve_path.py` `2 passed` in 5.03 s | one HTTP request returns real prompt-dependent ids and writes a run log | PASS | 393ce50 | 13:41 |
| G7 device smoke | pre-rental half: `scripts/smoke-w4a8.sh --dry-run` `DRY-RUN PASS` exit `0`; fixture 18697 tensors 57.70 GiB; DRY map `0` unmapped ops, `9283` packed tensors, refusal none, 57.56 GiB of 0.85 x H200; `196` ops resolve, unwired kinds none; CPU protocol ttft 495.231 ms, itl p50 30.762 / p95 33.922 ms, ids `[1491, 2516, 4737, 8004, 24938, 19968, 31464, 23220]`, deterministic | tokens return and `metrics()["runtime"] == "mirage"` | PRE-RENTAL PASS: the money path is wired end to end; the device half needs a card | 393ce50 | 13:45 |
| G8 measured run | `scripts/run-v41-mpk.sh --dry-run` exit `0`, `VERDICT: pending device`, comparison written for 3 rows | four metrics + per-kernel table + 32-token diff on 8 cards | BLOCKED: needs device | 393ce50 | 13:46 |

## Notes that change a decision

- Portable coverage is `82 passed` at `393ce50`, up from `62` at main `5bff0b0`: Task 10's TP/EP rank tests plus w4a8's decode-faithful fixture landed.
- `lead3` is 1 commit ahead of `main` (`bd2e506`). The merge window has closed; `393ce50` merges at 05:00 tomorrow. `origin/lead3` and `amd/lead3` both carry `393ce50`.
- The device half of G7 cannot silently pass on the CPU: `single_card.judge` returns `runtime <x>, expected <y>` when the report's runtime differs from the requested one, and a `mirage` run also demands `peak_hbm_bytes`. So a missing native core fails by name, not with a green CPU report.
- The one rental-time dependency to check first: the CPU dry run prints `DRY register: skipped ... ModuleNotFoundError: No module named 'z3'`. On the H200 image `node-preflight.sh` must finish `z3-solver` before the smoke, else the plugin registration step is skipped and G7 refuses.
- `ckl` (RTX 4070, CUDA 13.4 / gcc 16) gives an environment verdict only: G5 refuses there with exit `1`. It cannot produce a code verdict.
- Spend unchanged at $3.48; 0 GPU-minutes this cycle (`lab/runs/ledger.jsonl` records the dry run).
