# LOG — structured request logging

Implemented worker-brief items 1–5 on branch `log`. `docs/todo.md` has no T-LOG
IDs. CPU/offline validation and live loopback HTTP calls use StubEngine; these
results do not establish native GPU timing or working distributed KV transfer.

## Records and configuration

`superinfer/observability/__init__.py` uses Python logging and JSON, with no new
dependency. The executable defaults to INFO text (`key=value`) on stderr;
`--log-format json` emits JSON lines. `--log-level` controls the serving logger
and Uvicorn. Uvicorn retains its separate access/startup logging format.
Embedded apps do not install a sink on import; tests capture structured records.
Failed/unknown request outcomes use ERROR; ordinary lifecycle records use INFO.
Metadata is emitted without redaction. Request records omit request/completion
text, raw bodies, and exception messages. Failed health details use ERROR so
native failure details cannot expose an exception's text at INFO.

Each generation HTTP request emits `accepted` and exactly one `terminal` perf
record. RouterEngine and DeepInferEngine each emit one `stage` summary per
request, including partial counters on failure or iterator close. No per-token
logger/formatter/sink calls were added: stream observers only update counters
and capture first-token/terminal timestamps. Native and text counters observe
engine deltas before stop filtering and rendering; native API usage retains its
existing post-filter behavior. The text observer preserves `stop_string` and
native error reasons before conversion into OpenAI finish reasons.

Health records carry a separate object, emitted at startup/shutdown, on observed
status changes (one-second polling), and every 30 seconds. Worker records are
limited to the existing initialization-ready and exception boundaries, outside
the scheduler/device loop; their identity includes DP rank. Worker exit and
worker failure retain distinct error codes through the frontend queues.

Correlation reuses `EngineRequest.request_id` and the existing `X-Request-Id`
header already forwarded by InstanceClient; no new header or wire field.
Context-local HTTP observations keep concurrent requests separate. Instance
identity contains hostname, PID, a process-start UUID, engine object identity,
and observer rank (`frontend`, or a worker DP rank).

## Implemented field table

All rows below are present on terminal/stage records unless explicitly scoped
to instance events. Unknown/not-reached values are JSON null, not inferred zero.

| Field | Type | Implemented source / meaning |
| --- | --- | --- |
| `time` | RFC3339 UTC string | Event emission time; durations use perf_counter. |
| `event` | string | accepted, terminal, stage, health, worker_ready, worker_failed. |
| `request_id` | string / null | Existing request identity; null for instance/worker events. |
| `instance_id` | string | Host/process/restart/engine/rank identity. |
| `engine` | string | EngineInfo.engine (worker configuration for worker events). |
| `role` | string | EngineInfo.role. |
| `model_id` | string | EngineInfo.model_id. |
| `room` | uint63 / null | Existing EngineRequest.disagg.room. |
| `queue_ms` | float / null | Null: frozen serving/IPC seam has no request-associated scheduler wait measurement. |
| `prefill_ms` | float / null | Null: aggregate native statistics do not provide a request-associated prompt phase. |
| `handoff_ms` | float / null | Known 0 for unified instances; null for router/PD without measured transfer telemetry. |
| `decode_ms` | float / null | Observer first nonempty engine delta to terminal/failure/close; not GPU compute time. |
| `ttft_ms` | float / null | HTTP acceptance (stage observer entry for stage records) to first nonempty engine delta. |
| `total_ms` | float | HTTP acceptance/stage entry to observed terminal/failure/close. |
| `prompt_tokens` | int / null | First delta, with input length fallback if no prompt count arrives; null before preparation. |
| `completion_tokens` | int | Observed engine token IDs before server stop filtering/rendering, including speculative bundles. |
| `cached_tokens` | int / null | First delta persisted through terminal; null before the first delta. |
| `batch_size_max` | positive int / null | Null: scheduled request membership/batch maxima are not exported. |
| `finish_reason` | string / null | Native/server terminal reason, including stop_string; absent on failures without a terminal delta. |
| `error_code` | string / null | abort, client_abort, invalid_request_error, not_implemented_error, unavailable_error, engine_error, transport_error, timeout, backend_http_error, worker_error, worker_exit, incomplete_stream, or a native error finish reason. |
| `fate` | string | completed, rejected, aborted, failed, unknown; router abort/disconnect cleanup is unconfirmed and uses unknown. |
| `health` | object, health events only | status, detail, num_running, num_waiting, kv_blocks_used, kv_blocks_total. |
| `dp_rank` | int, worker events only | Existing worker rank. |

The timing fields are not asserted to sum to total_ms. Queue/prefill/batch
fields deliberately remain null rather than mislabel submission delay, TTFT,
returned delta count, or aggregate statistics as scheduler telemetry.

## Live evidence

Launched two real processes with `.venv/bin/python -m superinfer.server`:
the instance used `--host 127.0.0.1 --port 58647 --log-format json --log-level info`;
the router used port 33955, the same logging options, and
`--engine router --unified-backends http://127.0.0.1:58647`.

POST `/generate`, header `X-Request-Id: LOG-live-json`, body
`{"input_ids":[7,8],"sampling":{"max_new_tokens":4}}`, returned HTTP 200 and
output IDs `[7,8,7,8]`. One captured JSON line:

```json
{"time":"2026-10-24T10:15:59.311653Z","event":"terminal","request_id":"LOG-live-json","instance_id":"cachyos-x8664:2304958:d5b2ffee5e8d4e71828b55bf9a0ac14d:engine-7f5a3dbbb5f0:frontend","engine":"stub","role":"unified","model_id":"stub","room":null,"queue_ms":null,"prefill_ms":null,"handoff_ms":0.0,"decode_ms":0.17032300820574164,"ttft_ms":1.3240179978311062,"total_ms":1.4943410060368478,"prompt_tokens":2,"completion_tokens":4,"cached_tokens":0,"batch_size_max":null,"finish_reason":"length","error_code":null,"fate":"completed"}
```

For `{"input_ids":[7,8],"sampling":{"max_new_tokens":50},"stream":true}`,
both live responses carried exactly 50 engine tokens:

| Serving path | Request-scoped records across processes | Breakdown |
| --- | ---: | --- |
| Direct instance, LOG-live-50 | 2 | accepted + terminal |
| Router → instance, LOG-router-50 | 5 | two accepted + two terminal + one router stage |

Counts exclude independent instance health events and Uvicorn access logs.
The tests compare one-token and 50-token router streams: both emit five records.
Both processes were stopped after capture.

## Tests and acceptance

Before: 565 collected server tests. Added: 25 observability cases. After: 590
collected, 587 passed and 3 existing GPU cases skipped. Coverage includes all
three generation routes in JSON/SSE mode, bounded stream records, concurrent
router-hop correlation, an actual abort endpoint call, ASGI client disconnect,
early/late engine errors, worker failure versus process exit, pre-filter token
counts, preserved stop-string reasons, rejected requests, and CLI format/level.

Exact acceptance command, exit **0**:

```sh
scripts/gate.sh && .venv/bin/pytest -q tests/server/observability
```

The final run exported `PYTHON=$PWD/.venv/bin/python` so the gate used this
worktree's Python 3.12 environment instead of the inherited PYTHON setting.

Output tail / gate line:

```text
imported 41 modules
8 routes
587 passed, 3 skipped, 1 warning in 22.92s
25 passed, 1 warning in 0.97s
```

The warning is Starlette's existing deprecated AnyIO BlockingPortal alias.
The gate printed no perf records. No GPU, dependency changes, or deepinfer/
edits. Requirements were installed into the local Python 3.12 venv from the
existing offline package cache.

## Changed files

Line counts are additions/deletions against the starting commit (new files are
entire additions):

| File | + / - |
| --- | ---: |
| superinfer/observability/__init__.py | 229 / 0 |
| superinfer/server/app.py | 97 / 16 |
| superinfer/server/args.py | 1 / 0 |
| superinfer/server/__main__.py | 10 / 1 |
| superinfer/router/engine.py | 2 / 0 |
| superinfer/engine/deepinfer_adapter.py | 20 / 8 |
| tests/server/observability/test_logging.py | 273 / 0 |
| tests/server/observability/test_config.py | 55 / 0 |
| docs/CHANGE-REQUESTS.md | 7 / 0 |
| docs/reports/group-LOG.md | 168 / 0 |

## Change requests, waiting on, defects

LOG-CR1 requests a future ServerArgs.log_format field for embedded launchers
(A/C/D). The frozen dataclass remains unchanged: the executable reads the
CLI-only option from argparse separately. No frozen signature, dataclass,
enum, HTTP schema, route, or IPC message changed.

Waiting on: no owner decision blocks this logging delivery. Native per-request
queue/prefill/batch telemetry, nonzero prefix reuse (C-1 / D-CR1), and real
handoff measurement (C-2) remain unavailable as described by the audit.
D-3, D-6, D-12, D-15 and D-16 are deferred H200 decisions; none blocked LOG.

No new skeleton defect was uncovered. The pre-filter count test preserves the
audit's known native usage discrepancy (API returns two retained tokens, log
counts all three observed tokens). During implementation, tests caught loss of
the server's stop_string finish reason after OpenAI mapping; the observer now
captures it before that conversion.
