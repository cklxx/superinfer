# Integration gate repair

The merged tree at `f4a7eb9` (B/A/D/F merged) reproduced **26 failed,
354 passed**. The repair is `b52fb72`. No production Python, frozen signature,
struct field, enum variant, route, or seam changed. Test count remains 380.

## Failure inventory and fixes

| Cause | Original failures | Change |
|---|---:|---|
| Missing text dependencies: `test_chat_deepseek.py` (12) and `test_chat_glm_kimi.py` (8) | 20 | Declare and install B's reference tokenizer packages. |
| Same missing dependency in manager parser integration: `test_chat_parsers_keep_control_tokens_and_are_request_local` (three families), `test_chat_non_thinking_kimi_without_tools_unwraps_response` (one) | 4 | Same dependency repair; these tests were not edited. |
| `test_completion_mapping_and_stub_usage`: disaggregation on a unified stub | 1 | Construct the stub with `EngineRole.PREFILL`, preserving disaggregation mapping and usage assertions. |
| `test_openai_manager_dependency[/v1/chat/completions]`: stale 200/501 allowance | 1 | Require the documented 400 for the oversized rendered prompt; also require a real 200 completion response in its sibling parameter case. |
| Total | 26 | All pass. |

The missing-Transformers cause affects **24**, not only the 20 named in the brief:
all 24 tracebacks raised `ModuleNotFoundError: No module named 'transformers'`.
Installing dependencies before editing either test left only the disaggregation
test failing in the text suite: `1 failed, 93 passed, 1 warning in 7.06s`.
Thus the original 20 tokenizer failures and four additional manager failures
passed from dependency installation alone. After the role correction, the text
suite returned `94 passed, 1 warning in 6.29s` (exit 0).

### Exact dependency provenance

Read `/home/ckl/projects/superinfer-wt/B/requirements-server.txt` and
`git show 46bf405:requirements-server.txt`: both omit Transformers entirely.
The exact pin is recorded in B's committed report,
`git show 46bf405:docs/reports/group-B.md`, lines 57–60, and in the fixture
provenance committed at `735d44a` (`tests/server/text/fixtures/provenance.json`).
Reading B's installed distribution metadata independently confirmed all five pins:

```text
transformers==4.57.6
tokenizers==0.22.2
jinja2==3.1.6
tiktoken==0.14.0
blobfile==3.3.0
```

Added these to `requirements-server.txt`: Transformers/tokenizers load the HF
fixtures, Jinja renders GLM's template, and Kimi's tokenizer uses tiktoken and
its blobfile reader. No fixture regeneration is needed, so the regeneration-only
`deepseek-recipe` package is not required.

This integration worktree initially had no `.venv`. A first gate attempt using
its system-Python fallback stopped at missing `httpx` during imports. Created
the required local Python **3.12.13** environment with
`uv venv --python 3.12 .venv`, installed the original requirements to reproduce
the 26 failures, then installed the updated file with
`uv pip install --python .venv/bin/python -r requirements-server.txt`.
No other worktree or environment was modified.

## Every edited test and its contract justification

1. `tests/server/text/test_tokenizer_manager.py::test_completion_mapping_and_stub_usage`:
   `docs/internal-api.md:101` (§2 item 6) says, “`generate` with
   `request.disagg` set is only valid on PREFILL and DECODE roles. Other roles
   raise `ValueError`.” The unified stub's rejection was correct. Use a PREFILL
   stub; retain the room, sampling, emitted text, logprob and usage checks.
2. `tests/server/test_skeleton_routes.py::test_openai_manager_responses`
   (renamed from `test_openai_manager_dependency`), chat parameter:
   `docs/internal-api.md:99` (§2 item 5) requires the tokenizer manager to
   reject prompts at the context limit up front with 400;
   `docs/internal-api.md:279` repeats the preparation contract.
   `docs/api.md:58` specifies `invalid_request_error` for long prompts, and
   `docs/openapi.yaml:77` declares the route's 400 response.
   The default thinking prompt for “hi” is **172 byte tokens** against the
   fixture's **64-token** limit. The handler and manager are correct; only the
   stale test changed. It now requires 400, the error type and context-limit
   diagnostic. `docs/api.md:60` describes 501 as round-1 skeleton behavior only.
3. The same renamed test, completion parameter (previously passing):
   `docs/openapi.yaml:90` declares 200;
   `docs/openapi.yaml:513` fixes `object` to `text_completion`;
   `docs/openapi.yaml:535` requires usage on non-streaming responses.
   `docs/api.md:169` and `docs/openapi.yaml:496` set the default budget to
   **16**, while `docs/internal-api.md:113` describes stub prompt replay.
   Assert the served model, `length`, two prompt tokens and 16 completion
   tokens, replacing the obsolete allowance for a 501.

No rejected-field tests were weakened. An initial new completion assertion
incorrectly expected the remaining context (62); checking the documented
16-token default corrected that assertion before the repeated acceptance runs.

## Acceptance evidence

Baseline `scripts/gate.sh`: exit **1**, imports 33 modules, lists eight routes,
then:

```text
26 failed, 354 passed, 1 warning in 9.81s
```

Ran the exact acceptance pair three times consecutively:

```sh
scripts/gate.sh && .venv/bin/python -m pytest -q tests/server
```

| Run | Gate output tail | Standalone pytest output tail | Pair exit |
|---|---|---|---:|
| 1 | `380 passed, 1 warning in 15.52s` | `380 passed, 1 warning in 15.38s` | 0 |
| 2 | `380 passed, 1 warning in 15.34s` | `380 passed, 1 warning in 15.37s` | 0 |
| 3 | `380 passed, 1 warning in 15.50s` | `380 passed, 1 warning in 15.42s` | 0 |

Each gate imported **33 modules** and listed the same **eight routes**.
After: **380 passed**, zero failures across all six full-suite invocations.
The one warning is Starlette's deprecated AnyIO `BlockingPortal` alias.
No ordering failure appeared in these repeated runs.

## Black-box check: actual process and HTTP output

After all three acceptance pairs, started the CLI with `--engine stub --port 0`
and discovered the assigned port from Uvicorn's startup log. Requests used real
curl connections. All returned 200; the SSE sequence was `[65], [66], [65]`,
with terminal `length`, usage 2/3/0, then `[DONE]`. The check exited **0**.
The owned server process was terminated and reaped after capture.

```text
$ .venv/bin/python -m superinfer.server --engine stub --port 0
INFO:     Started server process [2039592]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:40463 (Press CTRL+C to quit)

$ curl --fail-with-body -sS -i -N --max-time 10 -H 'X-Request-Id: integration-health' http://127.0.0.1:40463/health
HTTP/1.1 200 OK
date: Sat, 24 Oct 2026 07:36:22 GMT
server: uvicorn
content-length: 30
content-type: application/json
x-request-id: integration-health

{"status":"ready","detail":""}

$ curl --fail-with-body -sS -i -N --max-time 10 -H 'X-Request-Id: integration-models' http://127.0.0.1:40463/v1/models
HTTP/1.1 200 OK
date: Sat, 24 Oct 2026 07:36:22 GMT
server: uvicorn
content-length: 123
content-type: application/json
x-request-id: integration-models

{"object":"list","data":[{"id":"stub","object":"model","created":1792827382,"owned_by":"superinfer","max_model_len":4096}]}

$ curl --fail-with-body -sS -i -N --max-time 10 -H 'X-Request-Id: integration-stream' -H 'Content-Type: application/json' -d '{"input_ids":[65,66],"sampling":{"max_new_tokens":3},"stream":true}' http://127.0.0.1:40463/generate
HTTP/1.1 200 OK
date: Sat, 24 Oct 2026 07:36:22 GMT
server: uvicorn
cache-control: no-cache
content-type: text/event-stream; charset=utf-8
x-request-id: integration-stream
Transfer-Encoding: chunked

data: {"request_id":"integration-stream","token_ids":[65],"logprobs":null,"top_logprobs":null,"finish_reason":null,"usage":null}

data: {"request_id":"integration-stream","token_ids":[66],"logprobs":null,"top_logprobs":null,"finish_reason":null,"usage":null}

data: {"request_id":"integration-stream","token_ids":[65],"logprobs":null,"top_logprobs":null,"finish_reason":"length","usage":{"prompt_tokens":2,"completion_tokens":3,"cached_tokens":0}}

data: [DONE]
```

## Files changed relative to the merged baseline

| File | Added lines | Removed lines |
|---|---:|---:|
| `requirements-server.txt` | 7 | 0 |
| `tests/server/test_skeleton_routes.py` | 16 | 7 |
| `tests/server/text/test_tokenizer_manager.py` | 2 | 2 |
| `docs/reports/integration.md` (new) | 182 | 0 |

No tests added or removed: 380 collected before and after; two test functions
edited (three parameter cases). All changes stay in the integration worktree.

## Change requests and waiting on

No new change request is needed. Existing D-CR1 and F-CR1 remain untouched;
this repair changes no seam. No integration work is blocked on D-3, D-6, D-12,
D-15 or D-16; those remain deferred to the H200 round by the common brief.
CPU-only acceptance makes no claim about real-model or GPU execution.
