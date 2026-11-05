# B base on 4xH200 SXM: runs 48–52 (2026-11-04)

Main is vllm#64893 (B) plus our ported paths (#76, 2fd35d312). The question for these runs: does B, and B plus our five decode levers ("stack"), clear 600 tok/s per user at batch 1?

Gate: agentx-harness 1.0.12, c1, 900 s, cc-traces weka 23f152f6, synthetic sampler at AL 3.51, p50 of per-request `output_token_throughput_per_user`. It is the same gate as run 43. **Speed only**: the synthetic sampler can't judge accuracy.

## Results

| Run | Node | Arm | p50 tok/s | avg | chunk gap p50 | AL | n | Label |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 43 | Vast 4xH200 SXM | B PR head 382b4f475 | 598.8 | | 5.80 ms | 3.51 | | MEASURED (#75) |
| 51 | runcrate Jnb 4xH200 SXM | main 2fd35d312 | 595.8 | 568.1 | 5.877 ms | 3.510 | 133 | MEASURED |
| 52 | runcrate Jnb 4xH200 SXM | main 2fd35d312 | 623.1 | 588.2 | 5.672 ms | 3.510 | 135 | MEASURED |
| 52 | same node | stack (five levers =1) | **625.0** | 607.2 | 5.578 ms | 3.511 | 112 | MEASURED |

Run 52 paired, stack vs main, matching profiling requests in start order (112 pairs):

| Metric | Result |
| --- | --- |
| p50 | 625.95 → 625.01 (−0.15%) |
| mean | −0.49% |
| per-request ratio median | 1.0042; the stack is faster on 66/112 |
| chunk gap, per-request median ratio | 0.9907, flat across ISL bins (<32K to ≥160K) |
| TTFT | +63 ms median per request, slower on 94/113 |

The +60 ms TTFT and −0.9% decode cancel at p50. Main's 595.8 → 623.1 between runs 51 and 52 is a node difference, not code: same tree, same gate.

Reproduce from the files: `python data/b-base-run52/results.py`.

## Runs and cost

| Run | Node | Cost (est.) | Outcome |
| --- | --- | --- | --- |
| ncu1, ncu1-v4 | runcrate 1xH200 NVL | ~$5 | isolated ncu: IdxSelect2 rowl 266→51 µs at 136K (locked clocks; overstates in-graph) |
| 48 | runcrate 8xH200 NVL | ~$6 | released at arrival: NVL has no NVLink multicast, B can't run |
| 49 | runcrate Jackson 4xH200 | ~$21 | released: `cuMulticastAddDevice` fails on GPU 1 |
| 50 | runcrate Jnb 4xH200 SXM | ~$37 | no tok/s: pack preflight failed (missing ray/msgpack; top-k order assumed) |
| 51 | runcrate Jnb 4xH200 SXM | ~$46 | main 595.8 after the back_half C++20 fix; stack refused by a false liveness check |
| 52 | runcrate Jnb 4xH200 SXM | ~$56 | main 623.1, stack 625.0, paired ~0 |

## Findings

- **back_half JIT** (fixed in #77): `-std=c++17` against torch 2.14's ATen, which needs C++20, so main never started on H200 until run 51.
- **False NOT LIVE** (fixed in pack L9): vLLM retitles its processes with setproctitle, which overwrites the block `/proc/PID/environ` reads. Lever variables then looked missing from outside the process, but the process kept them. `SPT_NOENV=1` keeps the view truthful.
- **Cold disk**: run 52's node read cold shards at ~60 s each, and main hit the pack's 2400 s startup cap. A parallel page-cache pre-read (12 readers) cut the stack's load to ~4 min. It is in pack L9+.
- **rowl's kernel gain doesn't reach the step**: the decode gain is flat in ISL, while rowl's isolated gain grows with length. The isolated ncu ran at locked 1.33–1.63 GHz with cold caches.
- **Open**: which lever (or the tree itself) costs the +60 ms TTFT. Run 54 (pack L10 `ttft` arm) serves main, the tree with every lever at 0, the stack, and the stack minus each lever, on 20 fixed requests.

## Data

| Path | What |
| --- | --- |
| `data/b-base-run51/` | pack L6 lane A: msyn gate/live/env, aiperf records; ssyn NOT LIVE (`not-live.txt`) |
| `data/b-base-run52/gemm/` | pack L8 phase: msyn startup cap, ssyn NOT LIVE (`seen unset:4`) |
| `data/b-base-run52/gemm2m/` | the hand-run msyn and ssyn behind the table: `env-full.sh`, `cmd.txt`, `rank_env.txt`, `serve.log.gz`, `x1/profile_export.jsonl.gz`, Prometheus before/after |
| `data/b-base-run52/{batch,manual,warm}.log` | node timeline, hand runs, page-cache pre-read |

Run pulls: run 51 sha `605d8a6f`, run 52 sha `c7754f23`. Full pulls stay in `/data/tmp/run51/pull`, `/data/tmp/run52/pull`.
