# Worker brief — BOOT-API: the served contract equals docs/openapi.yaml

Branch `boot-api`, cut from `main` at `b194c8c`. Read `docs/boot/common.md` first, then
`docs/verify/V1.md` sections "Public API check", "Verdict" and "Why not higher" (S1, H1–H17), then
`docs/openapi.yaml`, `superinfer/server/app.py`, `superinfer/server/protocol.py`,
`tests/server/test_contract.py`, `superinfer/router/client.py` (it parses `/server_info`).

## Defects to fix (V1, reproduced)

1. `/server_info` (`app.py` ~line 495) returns `disagg` and `disagg_reason`, which `docs/openapi.yaml`
   `ServerInfo` (`additionalProperties:false`) and `protocol.py` `ServerInfo` do not declare.
   Fix: declare both, as required fields, in the pydantic model and the YAML. Build the response
   through the model (no dict splicing). Keep the reason strings. Router parsing keeps working.
2. `/v1/chat/completions`, `/v1/completions`, `/generate` use `response_model=None` with no
   `responses=`, so the served `/openapi.json` advertises an empty 200 schema, no SSE, and a 422 that the
   handler never returns (it returns 400). Fix in `app.py`: declare for each route the JSON 200 schema
   (the existing response model), the `text/event-stream` 200 alternative, and 400/501/503 with
   `ErrorResponse`, exactly as `docs/openapi.yaml` already documents them. Remove the generated 422
   from every route whose handler maps validation to 400 (FastAPI: override `app.openapi` or set the
   route's `responses`; choose the smallest correct mechanism). Where YAML and served differ for a
   reason other than these, make the YAML match the running code and say so in the report.

## Tests to add (they must fail on the old code)

`tests/server/http/test_openapi_served.py`:
- every path+method in `docs/openapi.yaml` is in the served `/openapi.json`, and vice versa for the 8 routes;
- for every route, the served status-code set equals the YAML status-code set;
- every generating route's served 200 has a non-empty JSON schema and a `text/event-stream` entry;
- live responses from all 8 routes (stub engine, TestClient), including SSE chunks and a 400 and a
  404, validate against the YAML component schemas with `jsonschema` (resolve `$ref` into
  `components/schemas`). With `additionalProperties:false` this is the "no undeclared field" check.

## Two scripts that `scripts/boot-check.sh` will call (interface frozen by the lead)

- `scripts/blackbox.py`: start `python -m superinfer.server --engine stub` on a free port in a
  subprocess, wait for `/health`, call all 8 routes over real HTTP (httpx, `trust_env=False`):
  JSON and SSE for the three generating routes, abort of an unknown id (404) and of a live request,
  cache flush. Validate every body against the YAML schemas. Print one line per check
  (`PASS <route> <case>` / `FAIL <route> <case>: <why>`), then `blackbox: <n> passed, <m> failed`.
  Exit 0 only if m == 0. Always kill the server. Runtime under 30 s.
- `scripts/validate_openapi.py`: structural validation of `docs/openapi.yaml` without new deps:
  `openapi` is 3.x; every `$ref` resolves; every schema passes
  `jsonschema.Draft202012Validator.check_schema` (after inlining refs); every operation has
  `responses`; every `requestBody`/response content has a schema. Print `openapi: OK (<n> paths,
  <m> schemas)` or the failures; exit 0 only on OK.

Add a pytest that runs both scripts as subprocesses and asserts exit 0.

## Owned paths

`superinfer/server/app.py`, `superinfer/server/protocol.py`, `superinfer/router/client.py` (only if
needed for the new fields), `docs/openapi.yaml`, `docs/api.md` (only the `/server_info` and
generation-route sections), `tests/server/http/`, `tests/server/test_contract.py`,
`tests/server/test_info_routes.py`, `scripts/blackbox.py`, `scripts/validate_openapi.py`.

## Acceptance

`PYTHON=$PYTHON scripts/gate.sh` green; `$PYTHON scripts/blackbox.py` exit 0;
`$PYTHON scripts/validate_openapi.py` exit 0. Report: `docs/reports/boot-API.md`.
