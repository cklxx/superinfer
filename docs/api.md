# superinfer HTTP API

The machine-readable contract is `docs/openapi.yaml`. This page explains it. `tests/server/test_contract.py`
fails if the server's route table or request/response models drift from the YAML.

## Route table (8)

| # | Method | Path | Family | Why it exists |
|---|---|---|---|---|
| 1 | GET | `/health` | info | Readiness for load balancers and the router: 200 iff the engine is `ready`, else 503. |
| 2 | GET | `/server_info` | info | Static facts (model, family, role, parallel layout, KV block size, KV transfer endpoint) plus a load snapshot. The router balances on it; a PD prefill instance advertises its `kv_transfer_endpoint` here. |
| 3 | GET | `/v1/models` | OpenAI | SDK model discovery. |
| 4 | POST | `/v1/chat/completions` | OpenAI | Chat for all three families: reasoning, tools, images, structured output. |
| 5 | POST | `/v1/completions` | OpenAI | Raw-prompt completion (text or token ids), for evals and base-model use. |
| 6 | POST | `/generate` | native | Token-in/token-out. What the router sends to backends, and the RL/eval surface. Exposes everything DeepInfer can do with no text layer. |
| 7 | POST | `/requests/{request_id}/abort` | command | The one command on the *request* entity. |
| 8 | POST | `/cache/flush` | command | The one command on the *prefix cache* entity. |

Why this is the minimum:

- **Every family is covered.** The OpenAI subset (3–5) serves end users. The native route (6) serves
  the router and token-level clients. Commands (7, 8) and info (1–3) are what operations need.
- **Streaming is not a route.** Each generation route takes `stream: true` and answers with SSE.
- **PD is not a route.** It is a request field (`disaggregation`) on the generation routes, set
  only by the router. Prefill and decode instances serve the same eight routes. See §6.
- **No aliases.** SGLang's `/get_server_info`, `/get_model_info`, `/health_generate` and
  `/abort_request` all collapse into routes 1, 2 and 7.
- **No deprecated OpenAI fields.** Chat takes `max_completion_tokens`, not `max_tokens`. There
  are no `functions` / `function_call` (use `tools` / `tool_choice`) and no `user`.

## Conventions

- **Content type.** JSON in, JSON out. Streams are `text/event-stream`: each event is
  `data: <one JSON object>\n\n`, and the last event is `data: [DONE]\n\n`.
- **Request id.** Send `X-Request-Id` to choose it; otherwise the server generates a 32-hex-char
  uuid. It is echoed on every response, and on generation routes it is also:
  - the OpenAI `id`,
  - the native `request_id`,
  - the abort key.

  An id that collides with a running request is a 400.
- **Strict bodies.** Unknown fields are 400 `invalid_request_error`. A misspelled or unsupported
  parameter never silently changes behavior.
- **Model name.** `model` must equal the id from `/v1/models`, or the request is a 400. One
  instance serves one model.
- **Auth.** None in round 1 (decision D-7 in `docs/round1-report.md`).

### Errors

All errors use the OpenAI error shape:

```json
{"error": {"message": "messages: List should have at least 1 item after validation", "type": "invalid_request_error", "code": null}}
```

| HTTP | `type` | When |
|---|---|---|
| 400 | `invalid_request_error` | Validation failure, unsupported parameter, prompt longer than `max_model_len`, wrong `model`, images sent to a text-only family, duplicate request id. |
| 404 | `not_found_error` | Abort of an unknown or finished request id. |
| 501 | `not_implemented_error` | Round-1 skeleton only. `code` names the group that owns the body, e.g. `"group A"`. |
| 503 | `unavailable_error` | Engine not ready or draining; `/cache/flush` while requests run. |
| 500 | `server_error` | Engine failure. |

Once a stream has started, errors cannot change the HTTP status. The stream ends with
`finish_reason: "error"` (OpenAI routes) or the precise native reason, followed by `[DONE]`.

### Finish reasons

The engine reports one of nine engine-neutral reasons. `/generate` returns them verbatim; the
OpenAI routes collapse them:

| Engine / native `finish_reason` | DeepInfer string (adapter maps) | OpenAI `finish_reason` |
|---|---|---|
| `stop` | `stop` | `stop`, or `tool_calls` if the tool parser emitted a call |
| `stop_string` (server-side stop string) | — | `stop` |
| `length` | `length` | `length` |
| `prompt_too_long` | `prompt_length_exceeded` | `length` (usually prevented by a 400 up front) |
| `abort` | `abort` | `abort` |
| `client_abort` (client disconnected) | — | `abort` |
| `out_of_resources` | `insufficient_system_resource` | `abort` |
| `grammar_error` | `xgrammar runtime errors or timeout` | `error` |
| `vision_error` | `ve_error` | `error` |

`abort` and `error` are superinfer extensions to OpenAI's `finish_reason` set. An OpenAI SDK
accepts them as strings.

## 1. `GET /health`

```
$ curl -s -i localhost:30000/health
HTTP/1.1 200 OK
x-request-id: 5f0c...
{"status":"ready","detail":""}
```

`status` ∈ `starting | ready | draining | failed`. Only `ready` returns 200.

## 2. `GET /server_info`

```json
{"version":"0.1.0","engine":"deepinfer","role":"unified","model_id":"DeepSeek-V4.1-Flash","model_family":"deepseek_v4_1",
 "max_model_len":131072,"block_size":128,
 "parallel":{"data_parallel_size":8,"expert_parallel_size":8,"context_parallel_size":1,"num_nodes":1},
 "kv_transfer_endpoint":null,"disagg":false,
 "disagg_reason":"DeepInfer PD requires the native KV layout and first-token metadata bridge (C-2)",
 "load":{"num_running":12,"num_waiting":3,"kv_blocks_used":40211,"kv_blocks_total":98304,"per_dp_rank_running":[2,1,2,1,2,1,2,1]}}
```

`disagg` (boolean) and `disagg_reason` (string) are required extension fields of `ServerInfo`
(`x-superinfer-ext`). `disagg` is false on every instance today: only same-process host loopback
exists, and DeepInfer refuses non-unified startup. A deployment planner must inspect this capability
before planning PD. The frozen `InstanceClient.server_info()` conversion does not retain them.

## 3. `GET /v1/models`

```json
{"object":"list","data":[{"id":"DeepSeek-V4.1-Flash","object":"model","created":1792828800,"owned_by":"superinfer","max_model_len":131072}]}
```

`max_model_len` is an extension.

## 4. `POST /v1/chat/completions`

Status codes, identical for §4–§6 and in the served `/openapi.json`: 200 is JSON (the response
model) or, when `stream` is true, `text/event-stream` of chunk events; 400 `invalid_request_error`
for every validation failure (never 422); 500 `server_error` when the engine fails before the
response starts (once SSE headers are sent, a failure ends the stream instead); 501 `not_implemented_error`; 503 `unavailable_error` when
the engine is not ready. All error bodies are `ErrorResponse`.

### Supported fields

| Field | Notes |
|---|---|
| `model`, `messages` | Roles `system`, `user`, `assistant`, `tool`. User content may mix `text` and `image_url` parts; image URLs are `https://` or `data:` URIs, and images are only accepted for families with `supports_images`. |
| `stream`, `stream_options.include_usage` | With `include_usage`, the last chunk before `[DONE]` has empty `choices` and carries `usage`. |
| `max_completion_tokens` | Omitted means up to `max_model_len − prompt`. |
| `temperature` [0,2], `top_p` (0,1], `top_k` (ext, −1 = off), `seed` | Map 1:1 to DeepInfer `SamplingParams.temperature/top_p/top_k/seq_seed`. |
| `stop` | Up to 16 strings, matched server-side on the detokenized text. The matched text is not returned. |
| `logprobs`, `top_logprobs` ≤ 20 | `top_logprobs` → `SamplingParams.top_logprobs`. |
| `tools`, `tool_choice`, `parallel_tool_calls` | Rendered by the family's `ChatEncoder`; parsed back by its `ToolCallParser`. |
| `response_format` | `text`, `json_object`, `json_schema`, plus the extensions `regex` and `ebnf` → `SamplingParams.so_args`. |
| `reasoning_effort` | `none` disables thinking. `low | medium | high` map to the family's thinking budget (decision D-9). Omitted means the family default. |
| `assistant.reasoning_content` (ext) | Prior-turn thinking, so the encoder can re-render or drop it per the family's template. |
| `disaggregation` (ext) | Router-only (§6). |
| `speculation` (ext) | `{"draft_tokens": 0..16}`, the draft-and-verify policy for this request; see "Speculation" in §6. Also accepted by `/v1/completions`. |

### Rejected fields

Sending any of these is a 400: `n`, `logit_bias`, `frequency_penalty`, `presence_penalty`, `user`,
`functions`, `function_call`, `max_tokens`, `service_tier`, `store`, `metadata`,
`modalities`, `audio`, `prediction`. DeepInfer cannot honor them, or they are deprecated.

### Response

```json
{"id":"9b1d...","object":"chat.completion","created":1792828800,"model":"GLM-5.3-Flash",
 "choices":[{"index":0,"finish_reason":"tool_calls",
   "message":{"role":"assistant","content":null,"reasoning_content":"The user wants the weather...",
              "tool_calls":[{"id":"call_0","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]}}],
 "usage":{"prompt_tokens":182,"completion_tokens":61,"total_tokens":243,"prompt_tokens_details":{"cached_tokens":128}}}
```

`reasoning_content` is an extension. It is the text the family's `ReasoningParser` split off.
`cached_tokens` counts prompt tokens served from the prefix cache.

### Stream

```
data: {"id":"9b1d...","object":"chat.completion.chunk","created":...,"model":"...","choices":[{"index":0,"delta":{"role":"assistant"}}]}
data: {...,"choices":[{"index":0,"delta":{"reasoning_content":"The user"}}]}
data: {...,"choices":[{"index":0,"delta":{"content":"Paris is"}}]}
data: {...,"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_0","type":"function","function":{"name":"get_weather"}}]}}]}
data: {...,"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"city\":"}}]}}]}
data: {...,"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}
data: {...,"choices":[],"usage":{...}}          (only with stream_options.include_usage)
data: [DONE]
```

## 5. `POST /v1/completions`

`prompt` is one string or one list of token ids. Batched prompts are rejected (`n`/batch
unsupported, decision D-5). `max_tokens` defaults to 16, as in OpenAI. `logprobs` ≤ 5 returns
the legacy `{tokens, token_logprobs, top_logprobs, text_offset}` object. The prompt is not
chat-templated.

## 6. `POST /generate` (native)

```json
{"input_ids":[0,1234,5678],
 "images":["iVBORw0KGgo..."],
 "sampling":{"max_new_tokens":256,"temperature":0.6,"top_p":0.95,"top_k":-1,"ignore_eos":false,"seed":7,
             "stop_token_ids":[1],"return_logprobs":true,"top_logprobs":5,
             "structured_output":{"kind":"json","schema":"{\"type\":\"object\"}"}},
 "stream":true}
```

- `sampling` maps field for field onto the engine's `SamplingSpec`. For DeepInfer that is
  `SamplingParams`; `max_new_tokens` becomes `max_tokens` and `structured_output` becomes
  `so_args`. `top_logprobs` may go up to 1000 here, for RL and evals.
- `stop_token_ids` is enforced server-side, because DeepInfer only knows `eos_id` (decision D-8).
  Detecting a stop id costs the decode step producing that token. Native output and usage include
  that token; later tokens in the same speculative delta are discarded. `ignore_eos` does not
  disable explicitly requested stop ids.
- `images` are base64 image files, consumed in order by the image placeholder tokens already in
  `input_ids`.

Non-stream response:

```json
{"request_id":"r-42","output_ids":[11,12,13],"logprobs":[-0.1,-0.4,-0.02],"top_logprobs":[[{"token_id":11,"logprob":-0.1},...],...],
 "finish_reason":"length","usage":{"prompt_tokens":3,"completion_tokens":3,"cached_tokens":0}}
```

Stream: one `GenerateChunk` per engine step that produced tokens. The chunk carrying
`finish_reason` also carries `usage` and `speculation`. The stream ends with `[DONE]`.

### Speculation: the `speculation` field

Request (all three generating routes; ext on the OpenAI ones): `"speculation": {"draft_tokens": k}`,
`0 <= k <= 16`, `0` disabling it. Omitted means the engine's policy. Draft-and-verify is lossless,
so the knob changes latency, never tokens. An engine that cannot honour `k` answers 400 before the
stream starts; it never ignores it:

| Engine | Honours |
|---|---|
| `stub` | any `k` (simulated: drafts `min(k, remaining - 1)`, misses every 4th position) |
| `deepinfer` | only `k == DEEPINFER_USE_NEXTN_DECODE` of the running server (default 5). The draft length is process-wide (`deepinfer/environ.py:129`); restart to change it. With `DEEPINFER_ENABLE_MTP_VARLEN=1` the value is a cap and the scheduler picks per-step lengths. |
| `mpk` | only `k == 0` (no draft model) |

Response: one object, only on the chunk (or JSON response) that carries `finish_reason`, so
non-terminal chunks keep their shape:

```json
"speculation":{"accepted_tokens":5,"drafted_tokens":6,"acceptance_rate":0.8333}
```

`drafted_tokens` counts draft positions the target model verified, `accepted_tokens` how many it
accepted (verifier counts: accepted drafts cut by a stop or the budget still count),
`acceptance_rate` their ratio or `null` when nothing was drafted. On the OpenAI routes it is a
top-level field of the response and of the finish chunk.

A bundle never takes a request past its budget: if an engine emits more tokens than
`max_new_tokens` (`max_tokens`, `max_completion_tokens`) leaves, the server cuts the bundle and
finishes the request `length`.

### PD: the `disaggregation` field

```
client → router  POST /v1/chat/completions  (no disaggregation field)
router → P       POST /generate {..., "disaggregation":{"room":8812734,"prefill_endpoint":"<P.kv_transfer_endpoint>"}, "stream":true}
router → D       POST /generate {same body}                                    ← proxied back to the client
```

- `room` is a random 63-bit id minted by the router. It pairs exactly one P with one D.
- `prefill_endpoint` is read from P's `/server_info`.
- **On P** (`role: prefill`): the instance runs prefill and publishes the KV blocks, state and
  first token under `room`. Its stream ends after one chunk, and the router discards it.
- **On D** (`role: decode`): the instance pulls the KV by `room`, emits the first token, and
  decodes.
- **Validation:**
  - A unified instance rejects `disaggregation` with 400.
  - A prefill or decode instance rejects requests *without* it with 400.
  - End users never set it.

## 7. `POST /requests/{request_id}/abort`

```json
{"request_id":"r-42","aborted":true}
```

Returns 404 if the id is unknown or already finished. The aborted request's stream ends with
`finish_reason: "abort"`. On a router, the abort fans out to every backend holding the request
(both P and D).

## 8. `POST /cache/flush`

```json
{"freed_blocks":40211}
```

Drops every prefix-cache entry on every DP rank. Returns 503 while requests are running. On a
router, it fans out and returns the sum.

## Mapping to DeepInfer

| API field | `SamplingSpec` | DeepInfer `SamplingParams` |
|---|---|---|
| `max_completion_tokens` / `max_tokens` / `max_new_tokens` | `max_new_tokens` | `max_tokens` |
| `temperature`, `top_p`, `top_k` | same | same |
| `seed` | `seed` | `seq_seed` |
| `logprobs` / `return_logprobs` | `return_logprobs` | — (token_logprobs always computed) |
| `top_logprobs` | `top_logprobs` | `top_logprobs` |
| `response_format` / `structured_output` | `structured_output{kind, schema}` | `so_args{schema_type, schema}` |
| `ignore_eos` (native only) | `ignore_eos` | `ignore_eos` |
| `stop_token_ids` + family EOS + encoder stop ids | `stop_token_ids` | — (server-side; `eos_id` only) |
| `stop` strings | — (TokenizerManager) | — |
| `images` / `image_url` parts | `EngineRequest.images` | `multi_modal_data` |
