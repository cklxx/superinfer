# Run log schema

Writer and reader: `superinfer/logs/run_log.py` (`RunLog`, `read_run`). Consumer: `lab/compare.py --rows
deepinfer,mpk[,ref]`. Producer on the node: `scripts/run-v41-mpk.sh`.

## Layout

One directory per run: `lab/runs/<engine>-<stamp>/`, `<stamp>` = UTC `YYYYMMDDTHHMMSSmmmZ` at writer creation
(a clash gets a `.2`, `.3`, ... suffix). Inside it, `events-0000.jsonl`, `events-0001.jsonl`, ...: a file
rotates when it passes `max_bytes` (default 64 MiB). Read the files in name order. One JSON object per line.

## Records

Every record has the three common fields plus the fields of its event. Both the writer and the reader refuse a
record with a field missing, an unknown field or no timestamp.

| Field | Type | Meaning |
|---|---|---|
| `event` | `run` \| `step` \| `kernel` \| `summary` | which of the four records below |
| `ts` | string | UTC ISO 8601 with microseconds, the moment the record was written |
| `seq` | int | 0, 1, 2, ... in write order across all files of the run |

| Event | Fields | Units, notes |
|---|---|---|
| `run` | `model`, `commit`, `engine`, `load`, `device`, `start_time` | exactly one per run, first. `model`: checkpoint revision or path. `commit`: superinfer git sha. `engine`: `deepinfer`, `mpk`, or the reference's name. `load`: the lab load object (`lab/run.py` `_load`): sweep, request, repetitions, warmups, seeds. `device`: the lab backend's device facts, `null` if unknown. `start_time`: UTC ISO 8601 |
| `step` | `request_id`, `step_index`, `token_id`, `latency_us`, `hbm_bytes` | one per generated token. `step_index` from 0. `latency_us`: µs since the previous token (since the request for index 0). `hbm_bytes`: device memory in use after the step |
| `kernel` | `role`, `kernel`, `launches`, `total_us` | one per kernel per run. `role`: the kernel-matrix role (`attention`, `moe`, ...). `total_us`: summed device time |
| `summary` | `ttft_ms`, `itl_p50_ms`, `itl_p95_ms`, `tokens_per_s`, `peak_hbm_bytes` | the five numbers. If there is more than one, the last counts. TTFT is the median over requests, ITL the medians of per-request p50/p95, `tokens_per_s` the median decode throughput, `peak_hbm_bytes` the max |

## Missing measurements

A value that was not measured is `null`. It is never zero and never an estimate. Readers print `null` as
`pending device`. A run that was only prepared, with no device (`scripts/run-v41-mpk.sh --dry-run`), has a `run`
record and an all-`null` `summary`.

## Sources today

`python -m superinfer.logs.run_log from-lab <lab run dir>` converts a `lab/run.py` serve run. The summary comes
from its rule evaluations. The steps carry `detail.output_ids` with request ids `m<measurement index>`, so the
same load pairs requests across engines. `latency_us` and `hbm_bytes` stay `null` because the lab records only
per-request aggregates. No `kernel` records are written: nothing on the serve path reports per-kernel launches
yet. An engine-side profiler would call `RunLog.kernel` directly.
