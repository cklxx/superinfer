# STATUS — MPK V4.1 gates

Measured on `lead3` = `main` = `da75d15`, 2026-10-26 05:15 CST (2026-10-25 21:15 UTC).
`main` was merged from `lead3` inside the 05:00-06:30 window and pushed to `origin` and `amd`.

| gate | number | threshold | pass | commit | measured (CST) |
|---|---|---|---|---|---|
| G1 coverage | `ops 901`, `wired 805`, `plan_gaps {}`, unwired `{swa_kv_store 40, kv_gather 40, index_q_prep 8, kv_compress 4, index_k_store 4}` = 96 named in `wire.UNWIRED_GLUE` | every plan op mapped or named in `wire.UNWIRED_GLUE` | PASS | da75d15 | 05:04 |
| G2 launch path | `0` | `grep -c NotImplementedError superinfer/mpk/builders/bind.py` = 0 | PASS | da75d15 | 05:04 |
| G3 wall | `0` outside `adapters/mirage/` | hits only under `adapters/mirage/` | PASS | da75d15 | 05:04 |
| G4 two real adapters | `fake 0`, portable `36 passed, 112 deselected`; full suite `101 passed, 47 skipped` | fake count 0 and `pytest -q -m portable` green | PASS | da75d15 | 05:04 |
| G5 build env | `exit 1`, 2 REFUSED lines: CUDA 13.4 `dim3`; gcc 16.2.1 `target_compile_features` | refuses on CUDA 13.x and gcc 16 with the measured reason | PASS | da75d15 | 05:04 |
| G6 CPU path | HTTP 200 twice, ids `[20708,10967,19732,27906,27983,8865]` for ids {7,8,9} vs `[21907,18849,30330,26531,9007,32183]` for {7,8,9,10}; `--dry-run` exit 0; `run.jsonl` 2895 lines, `runtime: cpu` | one HTTP request returns real prompt-dependent ids and writes `lab/runs/*/run.jsonl` | PASS | da75d15 | 05:04 |
| G7 device smoke | not measured | tokens return and `metrics()["runtime"] == "mirage"` | BLOCKED: needs device | da75d15 | 05:04 |
| G8 measured run | not measured | four metrics + per-kernel table + 32-token diff on 8 cards | BLOCKED: needs device | da75d15 | 05:04 |

## Notes that change a decision

- The plan gap is closed: `plan_gaps {}` at 901 ops. The refusal moved from "no producer" to "no registration function" at `swa_kv_store#5`, so the remaining 8xH200 blocker is 96 kernel-less front-end ops, not the builder.
- cc-GLUE6 is on branch `glue6-fe` from `da75d15` writing those five SM90 kernels: `kv_gather` and `swa_kv_store` first (80 of the 96).
- G5 still refuses this box by name: CUDA 13.4 and gcc 16.2.1. ckl (RTX 4070) is the same environment verdict, not a code verdict.
- 1×H200 smoke is GO at this commit: `bash scripts/run-v41-mpk.sh --smoke`, pass = `SMOKE runtime mirage` + `SMOKE PASS` + `SMOKE launches 2`.
