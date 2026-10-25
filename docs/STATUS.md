# STATUS — MPK V4.1 gates

Measured on `lead3` at `f8d0827`, 2026-10-26 04:25 CST (2026-10-25 20:25 UTC).
`f8d0827` is `a4426ca` plus one docs commit, so the code numbers below are the same tree.
Every number was produced by the command in the threshold column on the desktop box.

| gate | number | threshold | pass | commit | measured (CST) |
|---|---|---|---|---|---|
| G1 coverage | `ops 841`, `wired 841`, `unwired {}`, `plan_gaps {attend_split 40, index_logits 38}` — 763/841 gap-free | every plan op mapped or named in `wire.UNWIRED_GLUE` | PASS | f8d0827 | 04:25 |
| G2 launch path | `0` | `grep -c NotImplementedError superinfer/mpk/builders/bind.py` = 0 | PASS | f8d0827 | 04:25 |
| G3 wall | `0` outside `adapters/mirage/`, `84` inside | hits only under `adapters/mirage/` | PASS | f8d0827 | 04:25 |
| G4 two real adapters | `fake 0`, portable `36 passed, 110 deselected` in 17.6 s | fake count 0 and `pytest -q -m portable` green | PASS | f8d0827 | 04:25 |
| G5 build env | `exit 1`, 2 REFUSED lines: CUDA 13.4 `dim3` redefined; gcc 16.2.1 `target_compile_features` | refuses on CUDA 13.x and gcc 16 with the measured reason | PASS | f8d0827 | 04:25 |
| G6 CPU path | HTTP 200 twice; ids `[6307,120,28541,23673,7144,20489]` (3 tokens in) vs `[21907,11341,11101,8619,5717,14052]` (4 tokens in); `--dry-run` exit 0; `run.jsonl` 2893 lines, `runtime: cpu` | one HTTP request returns real prompt-dependent ids and writes `lab/runs/*/run.jsonl` | PASS | f8d0827 | 04:25 |
| G7 device smoke | not measured | tokens return and `metrics()["runtime"] == "mirage"` | BLOCKED: needs device | f8d0827 | 04:25 |
| G8 measured run | not measured | four metrics + per-kernel table + 32-token diff on 8 cards | BLOCKED: needs device | f8d0827 | 04:25 |

## Notes that change a decision

- G1 is 841/841 mapped, but 78 ops still have no producer: 40 `attend_split` (no plan op writes or compresses the KV cache, no top-k + window gather) and 38 `index_logits` (no index q/k projection, no head weights, no k_scale). `resolve` refuses the full plan at `attend_split#5`. The 4-layer `--tiny` smoke is dense so it avoids this; the 8-card run does not.
- That gap is the only code work left before `T6`. cc-GLUE6 started branch `glue6-kv` from `f8d0827` at 04:24 CST to give those 78 ops real producers. Nothing else in G1-G8 is actionable without a card.
- ckl (RTX 4070) stays an environment verdict: CUDA 13.4 and gcc 16.2.1 are exactly the two mismatches G5 refuses by name.
- 1×H200 smoke is GO at this commit. 8×H200 is NO-GO until G1 has no plan gaps.
