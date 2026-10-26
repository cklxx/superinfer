# STATUS — MPK V4.1 gates

Measured on `lead3` at `ef75283`, 2026-10-26 18:12-18:35 CST, in the `superinfer-wt/LEAD3` checkout.
Every number below came from the command in the threshold column.

| gate | number | threshold | pass | commit | measured (CST) |
|---|---|---|---|---|---|
| G1 coverage | release plan `901` ops, `901` wired, `plan_gaps` `{}`, `unmodeled` `hc_mult, engram_layer_ids, quantization_config, candidate_topk_blocks`, `require_engram_support` refuses | every plan op mapped or named | PASS | ef75283 | 18:26 |
| G2 launch path | `0` | `grep -c NotImplementedError superinfer/mpk/builders/bind.py` = 0 | PASS | ef75283 | 18:13 |
| G3 wall | `0` hits outside `adapters/mirage/` | hits only under `adapters/mirage/` | PASS | ef75283 | 18:13 |
| G4 two real adapters | tracked `fake` `0` (225 hits are all in gitignored `adapters/mirage/runtime/deps/cutlass/`); portable `104 passed, 274 deselected` in 84.23 s | fake count 0 and portable green | PASS | ef75283 | 18:22 |
| G5 build env | exit `1`, 4 REFUSED (CUDA 13.4 `dim3`, gcc 16 `target_compile_features`, no python 3.12 at /workspace/v312, no `libz3.so`) | refuses on the measured mismatch | PASS | ef75283 | 18:22 |
| G6 CPU path | `tests/mpk/test_serve_path.py` `2 passed` in 5.65 s; `scripts/smoke-w4a8.sh --dry-run` ends `SMOKE-W4A8: REFUSED Engram: layer 1 lookups not measured`, exit `0`, REPORT ids `[1491, 2516, 4737, 8004, 24938, 19968, 31464, 23220]`, itl p50 `34.475` ms, `29.02` tok/s; `test_smoke_script.py` + `test_bench_layouts.py` `22 passed` in 86.66 s | one HTTP request returns prompt-dependent ids and writes a run log | PASS | ef75283 | 18:20 |
| G7 device smoke | pre-rental recipe: `--dry-run` exits `0` with a full REPORT then the REFUSED line, not `FAIL`. Device half still unmeasured on this box | tokens return and the peak stays inside 0.85 x 141 GB | BLOCKED: needs device | ef75283 | 18:20 |
| G8 measured run | the (8,8,8) cut fails at bind on Engram, so the cut cannot be loaded on 8 cards: layers 1 and 14 carry lookups the wiring does not implement | four metrics + per-kernel table + 32-token diff on 8 cards | BLOCKED: needs device, and Engram wiring | ef75283 | 18:31 |

## The one blocker that is not a card

- `wire.require_engram_support` refuses every plan whose `unmodeled` carries `engram_layer_ids`, and the release has
  Engram on text-stack layers 1 and 14. Memory is not the reason: tables are `(384006168 + 384016682) x 256 x 2 B`
  = `366.22` GiB, `45.78` GiB per rank over 8, beside `36.32` GiB of (8,8,8) weights that is `82.10` of `111.62` GiB,
  `29.52` GiB of headroom per rank.
- Three pieces are missing (`superinfer/mpk/builders/deepseek_v4_1.py:328`): the host n-gram hash, the sharded row
  gather, and the `engram_gate` glue kind. On 8 cards a fourth: `engram_nvshmem_get`. Two workers took the first three
  on `cx-engram2` (CPU adapter, real torch maths) and the run-recipe refusal on `cx-runpreflight`.

## Notes that change a decision

- A refusal that leaves the run unmeasured is now its own verdict: `dry_run`/`dry_run_cut` return
  `(report, break, refusal)`, and `scripts/smoke-w4a8.sh` and `scripts/bench-w4a8.sh` exit `0` on `REFUSED` and `1` on
  `FAIL`. A card stops at the same guard, so this renames the verdict, it does not remove the gap.
- `docs/GOAL-mpk-v41.md` T7 now carries the Engram memory arithmetic and the sentence that Engram is a code gap, not a
  card gap.
- `main` was merged three times at 15:11:58, 8 h 42 min after the 06:30 close of the merge window. No merge into `main`
  since; `lead3` is 5 commits ahead of `main` and pushed to `origin` and `amd`.
- Open review debt: `cx-ranks` `4c61137` (speculative metrics on the single-card report, `19 passed, 1 deselected`),
  `cx-w4a8-bench` `1798426` and `2e7ca23` (two-layout bench, `28 passed`), `cx-engram` `e8837a8` (ownership audit, docs
  only, 4620 lines behind `lead3` — cherry-pick the doc, do not merge the branch).
- `ckl` (RTX 4070 Ti SUPER, CUDA 13.4 / gcc 16) stays an environment verdict only: G5 refuses there with exit `1`.
