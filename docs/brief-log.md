# Worker brief — LOG: structured request logging

Repo `~/projects/superinfer`, branch `log`, cut from `main`. Read `docs/brief-common.md` for rules.

## Why

`grep -rn logging superinfer/` returns 0. The owner's question was 「log 是否够用」 and the answer was no:
a failed request today leaves nothing to debug. `docs/reviews/pd-logging.md` carries the audit; its
Part 2 is your specification.

## Your job

1. Add one logging module under `superinfer/observability/` that emits structured records (JSON
   lines, one perf record per request, `key=value` never `%s` string building in the hot path).
   Fields come from `docs/reviews/pd-logging.md` §2 table: request id, stage timings (queue, prefill,
   decode), prompt and output token counts, KV/prefix reuse, batch size, finish reason or error code,
   and the engine instance.
2. Emit at the seam, not in the hot path: request admission and completion in
   `superinfer/server/app.py`, one stage record per request in the router or adapter, and a
   worker-side record only where a timing boundary already exists. Never log per token.
3. Turn on a request-scoped correlation id that survives `InstanceClient` hops, so a router log line
   and the instance's line share one id. Prefer an existing field over a new header.
4. Config: `--log-level`, `--log-format json|text`, default text at INFO for a human terminal and
   JSON when `--log-format json`. Redact nothing at INFO, and never log prompt or completion text at
   INFO.
5. Tests in `tests/server/observability/`: one test that asserts the JSON schema of a completed
   request, one that asserts no per-token logging (count records for a 50-token stream), one that
   asserts the correlation id crosses a router hop, one that asserts an aborted request logs a
   terminal record with its error code.

## Hard constraints

- Do not change a frozen seam signature. Extra fields on an existing dataclass need
  `docs/CHANGE-REQUESTS.md`; prefer reading what exists.
- No new dependency. Python `logging` + `json`.
- `scripts/gate.sh` must stay green and must not print perf records (tests capture logs).

## Acceptance

```sh
scripts/gate.sh && .venv/bin/pytest -q tests/server/observability
```

## Report

`docs/reports/group-LOG.md`: the field table you implemented, one real JSON line from a live
`/generate` call, records emitted for a 50-token stream (must be a small constant), and the gate line.
