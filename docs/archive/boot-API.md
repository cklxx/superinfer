# Boot report — BOOT-API: the served contract equals docs/openapi.yaml

Branch `boot-api`, base `ac05d76`. The two defects from V1 ("Why not higher") are fixed. The served
`/openapi.json` now has the same operations, status codes, media types and referenced schemas
as `docs/openapi.yaml`. Live bodies from all 8 routes validate against the YAML component schemas.
All of this is CPU and stub-engine only. Nothing was run on an H200.

## 1. Changes (`git diff --stat ac05d76`)

```
 docs/api.md                              |  14 ++-
 docs/openapi.yaml                        |  16 ++-
 scripts/blackbox.py                      | 191 ++++++++++++++++++++++++++++
 scripts/validate_openapi.py              | 137 ++++++++++++++++++++
 superinfer/server/app.py                 |  70 ++++++++---
 superinfer/server/protocol.py            |   2 +
 tests/server/http/test_openapi_served.py | 206 +++++++++++++++++++++++++++++++
 7 files changed, 616 insertions(+), 20 deletions(-)
```

- `superinfer/server/protocol.py`: `ServerInfo` adds two required fields, `disagg: bool` and `disagg_reason: str`.
- `superinfer/server/app.py`:
  - `/server_info` now builds and returns the `ServerInfo` model. The dict splice is gone, and the
    reason strings are unchanged.
  - The three generating routes now declare `response_model=<JSON model>`, plus
    `responses=_generation_responses(<chunk model>)`. That adds a `text/event-stream` 200 entry and
    400/500/501/503 entries with `ErrorResponse`.
  - Abort declares 404 and 501. Flush declares 501 and 503.
  - A small `_openapi(app)` override (`app.openapi = ...`) removes FastAPI's generated `422` from
    every operation, along with the then-unused `HTTPValidationError`/`ValidationError` schemas. Every
    handler maps validation failures to 400. The override also registers the SSE chunk schemas
    (`ChatCompletionChunk`, `GenerateChunk`, `CompletionResponse`), which only the
    `text/event-stream` entries reference. FastAPI has no per-route switch for the automatic 422, so
    this override is the smallest correct mechanism.
  - The handlers still return `JSONResponse`/`StreamingResponse` directly, so the new
    `response_model` does not change runtime behaviour.
- `docs/openapi.yaml`:
  - `ServerInfo` declares `disagg` (boolean) and `disagg_reason` (string), both required and both
    `x-superinfer-ext`.
  - **YAML changed to match running code:** the three generating routes now document `500`
    (new `components/responses/ServerError`). The code returns 500 `server_error` when the engine
    fails before the response starts (`app.py` `owned_stream` and the `RuntimeError` handler). This
    is already covered by the existing `test_native_engine_failure_before_headers_is_500_and_closes`.
    The YAML previously left this status out.
  - The description now names the new test.
- `docs/api.md`:
  - The `/server_info` paragraph now calls `disagg`/`disagg_reason` required typed extension
    fields, no longer "JSON extension keys pending a seam".
  - §4 has a new status-code paragraph covering §4–§6: 200 JSON or SSE, 400 (never 422), 500, 501, 503.
- `superinfer/router/client.py`: unchanged. It reads only the fields it needs and ignores the two new ones.
  `tests/server/router/*` and `tests/server/disagg/test_failures.py` (which checks `disagg_reason`) still pass.
- New `scripts/blackbox.py` and `scripts/validate_openapi.py` (interface as frozen by the lead; see §3).

## 2. New tests (`tests/server/http/test_openapi_served.py`, 41 nodes)

```
test_served_operations_equal_yaml
test_served_status_codes_equal_yaml[<method>-<path>]              x8
test_served_media_types_and_schemas_equal_yaml[<method>-<path>]   x8
test_generating_200_has_json_schema_and_sse[<path>]               x3
test_live_json_bodies_validate_against_yaml[...]                  x12  (all 8 routes; 200, 400 x3, 404)
test_live_sse_chunks_validate_against_yaml[...]                   x4   (chat x2, completions, generate)
test_server_info_declares_disagg
test_unavailable_bodies_validate_against_yaml                     (503 health/generate/flush)
test_engine_failure_body_validates_against_yaml                   (500)
test_live_abort_body_validates_against_yaml                       (200 abort of a live request + abort-terminated SSE)
test_contract_scripts_exit_zero[validate_openapi.py]
test_contract_scripts_exit_zero[blackbox.py]
```

Every node id is prefixed with `tests/server/http/test_openapi_served.py::`. The live checks
validate with `jsonschema.Draft202012Validator` against `#/components/schemas/<name>`, resolving
inside the YAML document. Because the schemas set `additionalProperties:false`, this also checks
that no undeclared field is sent.

**Run against the old code.** I put back `HEAD` (`ac05d76`) versions of `app.py`, `protocol.py` and
`openapi.yaml` temporarily (copy and restore, without `git stash`) and ran the new file:
`17 failed, 25 passed`. Failure lines:

- `test_served_status_codes_equal_yaml[post-/v1/chat/completions|/v1/completions|/generate]`:
  `AssertionError: assert {'200', '422'} == {'200', '400', '501', '503'}`
- `test_served_status_codes_equal_yaml[post-/requests/{request_id}/abort]`:
  `AssertionError: assert {'200', '404', '422'} == {'200', '404', '501'}`
- `test_served_status_codes_equal_yaml[post-/cache/flush]`: `AssertionError: assert {'200'} == {'200', '501', '503'}`
- `test_served_media_types_and_schemas_equal_yaml[post-*]` (5): `assert {'200': {'app...dationError'}} == {'200': {'app...rorResponse'}}`
- `test_generating_200_has_json_schema_and_sse[*]` (3): `assert ({})` (empty served 200 schema)
- `test_live_json_bodies_validate_against_yaml[GET-/server_info-None-200]` and
  `test_server_info_declares_disagg`:
  `jsonschema.exceptions.ValidationError: Additional properties are not allowed ('disagg', 'disagg_reason' were unexpected)`
- `test_engine_failure_body_validates_against_yaml`: `KeyError: '500'` (the old YAML did not document 500)
- `test_contract_scripts_exit_zero[blackbox.py]`:
  `FAIL GET /server_info json: AssertionError: ServerInfo at /: Additional properties are not allowed ('disagg', 'disagg_reason' were unexpected)`, `blackbox: 13 passed, 1 failed`

With only `app.py`/`protocol.py` reverted and the new YAML kept, 14 tests fail: the status-code,
media-type and SSE nodes listed above, plus the existing
`tests/server/test_contract.py::test_schema_fields_match_models[ServerInfo-ServerInfo]`.

Some new tests also **pass on the old code** and are kept as guards:
- `test_served_operations_equal_yaml`: the brief asked for it, and the route set was already equal.
- The live-body nodes for routes whose bodies were already correct.
- `test_unavailable_bodies_validate_against_yaml` and `test_live_abort_body_validates_against_yaml`.
- `test_contract_scripts_exit_zero[validate_openapi.py]`: the YAML was already structurally valid.

I also fed `validate_openapi.check()` a mutated spec (`openapi: 2.0`, a bad type, a dangling `$ref`,
a content entry with no schema, an operation with no responses). It reported each one.

## 3. Acceptance commands (real output)

```
$ PYTHON=/home/ckl/projects/superinfer/.venv/bin/python bash scripts/gate.sh     # exit 0
...
8 routes
== pytest
...
767 passed, 72 skipped, 1 warning in 26.71s

$ /home/ckl/projects/superinfer/.venv/bin/python scripts/blackbox.py             # exit 0, ~0.7 s wall
PASS GET /health ready
PASS GET /server_info json
PASS GET /v1/models json
PASS POST /v1/chat/completions json
PASS POST /v1/chat/completions sse
PASS POST /v1/completions json
PASS POST /v1/completions sse
PASS POST /generate json
PASS POST /generate sse
PASS POST /v1/chat/completions 400 unknown field
PASS POST /generate 400 malformed json
PASS POST /requests/{request_id}/abort 404 unknown id
PASS POST /requests/{request_id}/abort 200 live request
PASS POST /cache/flush 200 idle
blackbox: 14 passed, 0 failed

$ /home/ckl/projects/superinfer/.venv/bin/python scripts/validate_openapi.py     # exit 0
openapi: OK (8 paths, 32 schemas)
```

How `blackbox.py` runs:
- It starts `python -m superinfer.server --engine stub --host 127.0.0.1 --port <free> --max-model-len 1000000`
  with cwd and `PYTHONPATH` set to the repo root.
- It waits up to 15 s for `/health`, then uses `httpx` with `trust_env=False`.
- The live-abort check reads the first SSE chunk of a 500k-token `/generate`. It then checks
  `/cache/flush` is 503 while busy, aborts (200 `AbortResponse`), and requires the stream to end with
  `finish_reason: abort` followed by `[DONE]`.
- Every response must carry `X-Request-Id`.
- The server is terminated in `finally` (killed after 5 s). Its log is printed only on failure.

## 4. Not done / notes

- **Not done:** `docs/openapi.yaml` `components/responses/NotImplemented` still says "Route skeleton
  not filled yet ... (round 1 only)". The 501 path is still reachable (any engine
  `NotImplementedError` maps to it), so I kept the status. Rewording the description was outside
  this brief's defects.
- **Shared-stash incident:** All worktrees share one `refs/stash`. At 02:10:55 my `git stash push`
  for the old-code run crossed with BOOT-ENG's, and each of us popped the other's.
  - My worktree received BOOT-ENG's `deepinfer/` edits. I removed them from my worktree; none were
    committed here.
  - I restored my `app.py`/`protocol.py` from my stash commit `e556de4`.
  - Both stash commits are pinned against gc as `refs/rescue/boot-eng-stash` (`ffa75bc`, BOOT-ENG's
    `deepinfer/` work) and `refs/rescue/boot-api-stash` (`e556de4`, mine).
  - BOOT-ENG can recover with `git stash apply ffa75bc`. Its worktree may currently hold my
    `app.py`/`protocol.py` changes, which it should discard; they are committed here.
  - I did not touch the BOOT-ENG worktree. After the incident, the old-code runs used file
    copy and restore, not `git stash`.
