# STATUS — MPK V4.1 gates

Measured on `lead3` at `a901b8d` (main merged twice: 08:48 rope/config, 08:52 tma-align), 2026-10-26 08:55 CST.
Every number came from the command in the threshold column, run in this worktree.

| gate | number | threshold | pass | commit | measured (CST) |
|---|---|---|---|---|---|
| G1 coverage | ops 901, resolved 901, `plan_gaps 0`, `UNWIRED_GLUE {}` | every plan op mapped or named, full plan resolves | PASS | a901b8d | 08:53 |
| G2 launch path | `0` | `grep -c NotImplementedError superinfer/mpk/builders/bind.py` = 0 | PASS | a901b8d | 08:54 |
| G3 wall | `0` outside `adapters/mirage/`, `87` inside | hits only under `adapters/mirage/` | PASS | a901b8d | 08:54 |
| G4 two real adapters | `fake 0`; portable `58 passed, 166 deselected` in 41.9 s | fake count 0 and `pytest -q -m portable` green | PASS | a901b8d | 08:53 |
| G5 build env | exit 1, 4 REFUSED lines (CUDA 13.4 `dim3`, gcc 16 `target_compile_features`, no py3.12, no `libz3.so`) | refuses on the measured mismatch | PASS | a901b8d | 08:54 |
| G6 CPU path | `tests/mpk/test_serve_path.py` 2 passed | one HTTP request returns real prompt-dependent ids and writes a run log | PASS | a901b8d | 08:55 |
| G7 device smoke | 8 tokens, `backend: V41Backend`, `/v1/completions` 200 | tokens return on a rented H200 | PASS on the synthetic bf16 fixture (docs/reports/h200-first-tokens.md); still open for the real W4A8 weights | f468f3a | 01:05 |
| G8 measured run | 128-token warm decode: 1529/2009/2372 tok/s, ITL p50 0.63/0.47/0.40 ms | four metrics + per-kernel table + 32-token diff on 8 cards | OPEN: needs the W4A8 weights and a card | f468f3a | 01:05 |

## Notes that change a decision

- The TMA fault has a fix and it is merged: `_linear_tasks` now requires every task's column slice to be a multiple of 8 bf16 columns, so no swapAB task hands TMA a 2-byte-stepped base. Measured on the fixture widths: 32 -> 4x8, 128 -> 16x8, 384 -> 48x8, 1792 -> 56x32, 32768 -> 128x256.
- The merge was not mechanical and the difference is a bug avoided: main's branch alone refused every width that needs more than 63 tasks (it raised `WiringError` for `q_b_proj`'s 32768), because its new loop stopped at 63 tasks and its `/256` fallback came after the raise. lead3's `/256` fallback is kept, so 32768 stays 128 tasks of 256 columns.
- lead3 contains main, so there is one forward path. `fix/tma-align` is merged; the duplicate `tma-align` branch in the GLUE6 worktree is stopped and being reduced to a review of the merged fix.
- G1 has no code work left: `UNWIRED_GLUE` is empty and all 901 ops resolve. The `engram_layer_ids`, `candidate_topk_blocks` and `hc_mult` decisions that kept it at 901 ops carry a measured reason each.
- main took `fix/tma-align` at 08:50, outside the 05:00-06:30 merge window. It is green (`36 passed`, G1 901/901), so it stays; the window rule is what stops the next out-of-window commit.
- Spend: $3.48 across three H200 rentals (row 1a, `docs/cost-ledger.md`). The next device step is the 1xH200 smoke of this fix, about $0.50 for ten minutes, and it is not rented without the owner.

## 2026-10-26 — the single-card smoke is done, the W4A8 path is the next gate

- **Measured on one rented H200**: the V4.1 plan registers (`sm_cnt: 132`), the megakernel compiles and
  launches, `/v1/completions` returns 8 tokens (`backend: V41Backend`). Warm decode on the 4-layer
  fixture: 1529 / 2009 / 2372 tok/s, ITL p50 0.63 / 0.47 / 0.40 ms. The fixture is bf16 and random, so
  these numbers prove the path, not the model (docs/reports/h200-first-tokens.md).
- **Three real defects found and fixed on the way**: the plan declared RoPE `cos`/`sin` tables that
  nothing built (`4e41b80`); the narrow linear tiles handed TMA a 2-byte-aligned base (`5faa8fa`); the
  MoE grids split on the wrong axes, so experts were recomputed or skipped (`821baae`).
- **The real checkpoint cannot load yet**: it is MXFP8 (dense) + MXFP4 (experts) with E8M0 scales, and
  every owned SM90 task is bf16-only (docs/checkpoint-v41.md:90-96). `docs/checklist-w4a8-mpk.md` turns
  that into gates G0–G7: measure the storage map from shard headers, one conversion script, the plan's
  dtype policy, a decode-faithful fixture (40 layers, real shapes, one token per step), SM90 tasks that
  take W4A8, rehearsed pre-flight scripts, a fixed single-card protocol, and only then multi-card.
- **Branch hygiene**: main, `lead3` (the integration line) and `w4a8` (the checklist) are the only
  branches; 3 worktrees, 2 live leads, no rented instance, $5.76 spent today.
