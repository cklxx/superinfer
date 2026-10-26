# STATUS — MPK V4.1 gates

Measured on `lead3` at `e96c28b` (main merged in at 08:48), 2026-10-26 08:50 CST.
Every number came from the command in the threshold column, run in this worktree.

| gate | number | threshold | pass | commit | measured (CST) |
|---|---|---|---|---|---|
| G1 coverage | ops 901, resolved 901, `plan_gaps 0`, `UNWIRED_GLUE {}` | every plan op mapped or named, full plan resolves | PASS | e96c28b | 08:48 |
| G2 launch path | `0` | `grep -c NotImplementedError superinfer/mpk/builders/bind.py` = 0 | PASS | e96c28b | 08:48 |
| G3 wall | `0` outside `adapters/mirage/`, `85` inside | hits only under `adapters/mirage/` | PASS | e96c28b | 08:48 |
| G4 two real adapters | `fake 0`; portable `58 passed, 161 deselected` in 59.7 s | fake count 0 and `pytest -q -m portable` green | PASS | e96c28b | 08:49 |
| G5 build env | exit 1, 4 REFUSED lines (CUDA 13.4 `dim3`, gcc 16 `target_compile_features`, no py3.12, no `libz3.so`) | refuses on the measured mismatch | PASS | e96c28b | 08:50 |
| G6 CPU path | `tests/mpk/test_serve_path.py` 2 passed; `lab/runs/mpk-20261025T231532Z-776daba/run.jsonl` 2895 lines | one HTTP request returns real prompt-dependent ids and writes a run log | PASS | e96c28b | 08:50 |
| G7 device smoke | not measured | tokens return and `metrics()["runtime"] == "mirage"` | BLOCKED: needs device | e96c28b | 08:50 |
| G8 measured run | not measured | four metrics + per-kernel table + 32-token diff on 8 cards | BLOCKED: needs device | e96c28b | 08:50 |

## Notes that change a decision

- lead3 now contains main. The divergence was one 7-commit line on main (rope tables, native build, H200 report, bind shard refusal); the merge kept lead3's per-layer CPU RoPE (`layer_inv_freq`, YaRN on compressed layers) and took main's `COMPUTED_WEIGHTS` cos/sin tables plus `ParameterMap.config`. Portable went 36 -> 58 passed, so both rulers survive.
- The one device blocker is now the TMA-alignment fault, not a missing kernel: `fix/tma-align` (built on main) has three commits, `185c705` tiles narrow linears into 16-byte column slices, `d4a2463` tests every TMA operand, `1129b96` refuses a misaligned tiling at SM90 registration. Untested on SM90; it needs one H200 smoke.
- G1 no longer has code work: the last three rounds kept the plan at 901 ops by naming `engram_layer_ids`, `candidate_topk_blocks` and `hc_mult` in `UNWIRED_GLUE` with a measured reason each, and `UNWIRED_GLUE` is now empty because every one of the 901 ops resolves.
- Two workers started at 08:47 on CPU-only work that shortens the next rental: `wcheck` (every weight a wired task reads must have a producer; the run died at `swa_kv_store#5 weight cos was not loaded`) and `preflight` (`scripts/preflight-graph.py`, the four tile rules the headers impose, so the next fault is found without paying for it).
- Spend so far: $3.48 across three H200 rentals (row 1a of `docs/cost-ledger.md`); the third rental's ~100 minutes and its $2.04 do not agree, recorded as measured.
