# STATUS — MPK V4.1 gates

Measured on `lead3` at `a4426ca`, 2026-10-26 03:20 CST (2026-10-25 19:20 UTC).
Every number below was produced by the command in the threshold column on this box.

| gate | number | threshold | pass | commit | measured (CST) |
|---|---|---|---|---|---|
| G1 coverage | `wired 841/841`, `unwired {}`, plan_gaps `attend_split 40, index_logits 38` | every plan op mapped or named in `wire.UNWIRED_GLUE` | PASS | a4426ca | 03:20 |
| G2 launch path | `0` | `grep -c NotImplementedError superinfer/mpk/builders/bind.py` = 0 | PASS | a4426ca | 03:20 |
| G3 wall | `0` hits outside adapters, `84` inside | hits only under `adapters/mirage/` | PASS | a4426ca | 03:20 |
| G4 two real adapters | `fake 0`, portable `36 passed, 110 deselected` | fake count 0 and `pytest -q -m portable` green | PASS | a4426ca | 03:20 |
| G5 build env | `exit 1`, reason `CUDA 13.x dim3 redefined` + `gcc 16.2.1 target_compile_features` | refuses on CUDA 13.x and gcc 16 with the measured reason | PASS | a4426ca | 03:20 |
| G6 CPU path | 200 on 2 prompts, ids `[6307,120,28541,...]` vs `[11284,13187,30505,...]`, rerun identical; `run.jsonl` 2893 lines, `runtime: cpu` | one HTTP request returns real prompt-dependent ids and writes `lab/runs/*/run.jsonl` | PASS | a4426ca | 03:20 |
| G7 device smoke | not measured | tokens return and `metrics()["runtime"] == "mirage"` | BLOCKED: needs device | a4426ca | 03:20 |
| G8 measured run | not measured | four metrics + per-kernel table + 32-token diff on 8 cards | BLOCKED: needs device | a4426ca | 03:20 |

## Notes that change a decision

- G1 is 841/841 mapped, but 78 ops have a plan gap: no plan op writes the KV cache or the indexer inputs. `resolve` therefore refuses the full plan at `attend_split#5`. The synthetic 4-layer smoke avoids it; the 8-card run does not.
- ckl (RTX 4070) is an environment verdict, not a code verdict: CUDA 13.4 and gcc 16.2.1 are the two mismatches G5 refuses by name.
- G7 and G8 need a card. Nothing else on this box can move them.
