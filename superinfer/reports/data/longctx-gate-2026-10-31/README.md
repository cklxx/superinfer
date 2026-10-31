# Long-context retrieval gate, run 21 (4xH200, 2026-10-31)

MEASURED on H200. `Q1_TASK=longctx Q1_SPEC=1 bash superinfer/bench/q1_gsm8k.sh OUT ON_ENV OFF_ENV`:
288 key-value items at 32K / 128K / 256K tokens, greedy, DSpark on, one request
at a time, off_a / on / off_b, then `q1_gsm8k.py gate`.

| Dir | On arm | Gate script | off_a | on | off_b | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| `indexer/` | `SUPERINFER_ATTN_INDEXER=1` (#478) | pack 2136601c9: this commit except the top-k marker was still named `coop_log` | 1.000 | 1.000 | 1.000 | Q1-GATE PASS |
| `decode_topk/` | `SUPERINFER_CANDIDATE_DECODE_TOPK=1` (#499) | pack e58c462f3: byte-identical to this commit | 1.000 | 1.000 | 0.9965 | Q1-GATE PASS |

- Both: off-vs-off floor 0 / 1, the 5% drop mutant rejected (`MUTANT drop15 FAIL_EXPECTED`),
  the flag's serve.log marker present only on `on`.
- The task saturates near 1.000: a flipped answer shows, a degradation that keeps answers
  right does not.
- The same gate, run on #499's previous `cooperative_topk` head, crashed the server with an
  illegal memory access on a 128K verify step (#499 `run21/coop_ima.txt`).
