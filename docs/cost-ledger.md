# Cost ledger — V4.1 on MPK (GOAL T11)

One row per run that costs GPU time. No run without a row. A row is written before the run, with its cap, and filled
in after it with what the run bought and what it ruled out. The machine-written twin is `lab/runs/ledger.jsonl`
(`scripts/run-v41-mpk.sh`, GOAL T12). Where the two disagree, this file is corrected from that one.

GPU-min is cards × wall minutes from node start to node release, including setup and idle time, not only kernel time.

| # | Date (UTC) | Run | Node | Cap (GPU-min) | Spent (GPU-min) | Bought | Ruled out | Verdict |
|---|---|---|---|---:|---:|---|---|---|
| 0 | 2026-10-25/26 | all CPU work: rehearsals, dry runs, test suites | none, no GPU | 0 | 0 | 85 passed / 0 failed / 21 skipped on lead3 `f740ee3`; the native core builds against CUDA 12.8; the smoke kernel compiles offline for sm_90a (23 s); fake path `HTTP 200` with 8 ids; blackbox 14 passed / 0 failed | — | — |
| 1 | not run | T6 smoke: S0.0 + A + B of `docs/boot-execution.md` | 1×H200 | 25 (20 setup + 5 smoke) | — | — | — | pending |
| 2 | not run | T7 full run: C + D | 8×H200 | 192 by caps, plus the download (68 at 1 GB/s, 340 at 200 MB/s) | — | — | — | not approved: blockers (lead3 b992791) 96 front-end ops without SM90 kernels (`adapters/mirage/wire.py` `UNWIRED_GLUE`), `weights.py:283`, `launch.py:161`, `adapters/mirage/bind.py:47`, `deepseek_v4_1.py:262-280` |

Stop rules (GOAL T12) that end spending: the smoke fails twice for the same reason; the full run fails before
`/health`; two optimisation iterations both regress.
