# Cost ledger — V4.1 on MPK (GOAL T11)

One row per run that costs GPU time. No run without a row. A row is written before the run, with its cap, and filled
in after it with what the run bought and what it ruled out. The machine-written twin is `lab/runs/ledger.jsonl`
(`scripts/run-v41-mpk.sh`, GOAL T12). Where the two disagree, this file is corrected from that one.

GPU-min is cards × wall minutes from node start to node release, including setup and idle time, not only kernel time.

| # | Date (UTC) | Run | Node | Cap (GPU-min) | Spent (GPU-min) | Bought | Ruled out | Verdict |
|---|---|---|---|---:|---:|---|---|---|
| 0 | 2026-10-25/26 | all CPU work: rehearsals, dry runs, test suites | none, no GPU | 0 | 0 | 85 passed / 0 failed / 21 skipped on lead3 `f740ee3`; the native core builds against CUDA 12.8; the smoke kernel compiles offline for sm_90a (23 s); fake path `HTTP 200` with 8 ids; blackbox 14 passed / 0 failed | — | — |
| 1 | not run | T6 smoke: S0.0 + A + B of `docs/boot-execution.md` | 1×H200 | 25 (20 setup + 5 smoke) | — | — | — | pending |
| 1a | 2026-10-25/26 | not from this sheet: rentals by `huapo` (vast.ai, 1×H200, $3.4967/h), reported in main `docs/reports/h200-run-2026-10-26.md` and `docs/archive/brief-rope-tables.md`; not lead-verified, no `lab/runs/ledger.jsonl` row | 1×H200 | none set | ≈ 59 by the billed dollars ($0.54 + $0.90 + ~$2.04 = $3.48; the report says ~100 min for the third, which its $2.04 does not support) | native core built on the node; the plan registers (`sm_cnt: 132`); the megakernel compiles and launches; task graph `Total tasks: 3193, Total events: 213` | first fault: `task_type=155` (`TASK_LINEAR_SWAPAB_HOPPER`, `runtime_header.h:119`) handed TMA a 2-byte-stepped base, `Error in tile TMA descriptor creation`; earlier: `swa_kv_store#5 weight cos was not loaded` | FAIL at TMA descriptor, before any token |
| 1b | 2026-10-26 | not from this sheet: a further `huapo` rental, main `docs/reports/h200-first-tokens.md` (`f468f3a`); main's code (RoPE tables + tma-align), not lead3; no cost stated, no `ledger.jsonl` row | 1×H200 | none set | not stated | first tokens from the Mirage persistent kernel: 8 tokens cold in 30.58 s (compile + launch), HTTP 200 twice through the server, warm 128-token decode 1529-2372 tok/s, itl p50 0.40-0.63 ms, on a 4-layer 2048-hidden 64-expert random fixture | numerics: every id is 0 (the synthetic writer leaves embed/head as zero holes, `docs/checkpoint-v41.md`), so no token was compared with the CPU adapter or deepinfer; RoPE tables were main's single-base ones | PASS for G7's "tokens return, runtime mirage"; numerics unverified |
| 2 | not run | T7 full run: C + D | 8×H200 | 192 by caps, plus the download (68 at 1 GB/s, 340 at 200 MB/s) | — | — | — | not approved: blockers (lead3 b992791) 96 front-end ops without SM90 kernels (`adapters/mirage/wire.py` `UNWIRED_GLUE`), `weights.py:283`, `launch.py:161`, `adapters/mirage/bind.py:47`, `deepseek_v4_1.py:262-280` |

Stop rules (GOAL T12) that end spending: the smoke fails twice for the same reason; the full run fails before
`/health`; two optimisation iterations both regress.
