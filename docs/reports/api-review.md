# API review: the eight routes

Scope: the eight routes in `docs/openapi.yaml`, checked against `docs/api.md` (HTTP contract) and
`docs/internal-api.md` (the `Engine` seam and below). This is advice only. No route, schema or
source file changed in this round.

Route table as served today (`scripts/gate.sh`, section "route table"):

```
GET   /health
GET   /server_info
GET   /v1/models
POST  /v1/chat/completions
POST  /v1/completions
POST  /generate
POST  /requests/{request_id}/abort
POST  /cache/flush
8 routes
```

## Verdicts

| # | Route | Necessary? | Duplicated? | Crosses a boundary? | Verdict |
|---|---|---|---|---|---|
| 1 | `GET /health` | yes | no | yes, `detail` can carry a worker traceback | **keep** |
| 2 | `GET /server_info` | yes, for the router | partly, with `/v1/models` | yes, load, endpoint, decision ids | **move** |
| 3 | `GET /v1/models` | yes, for SDKs | partly, with `/server_info` | no | **keep** |
| 4 | `POST /v1/chat/completions` | yes | no | yes, via the `disaggregation` field | **keep** |
| 5 | `POST /v1/completions` | yes | overlaps `/generate` on token-id prompts | yes, via the `disaggregation` field | **keep** |
| 6 | `POST /generate` | yes, it is the router's wire | overlaps `/v1/completions` | `disaggregation` is router-only by design | **keep** |
| 7 | `POST /requests/{request_id}/abort` | yes | no (the same `Engine.abort` that a disconnect calls) | weak: anyone who knows an id can abort it | **keep** |
| 8 | `POST /cache/flush` | operator-only | no | yes, a client affects every tenant | **move** |

Counts: **keep 6, merge 0, remove 0, move 2.**

There are also two field-level findings. Neither changes a route:

- `disaggregation` is accepted on the two OpenAI bodies (`server/protocol.py:218`, `:292`).
  Proposed fix: API-CR3.
- `/health` `detail` and `/server_info` `disagg_reason` leak engine internals. Proposed fix: API-CR1
  and API-CR4.

---

## 1. `GET /health`

- **Necessary.** `RouterEngine._refresh` (`router/engine.py:77`) calls `InstanceClient.healthy()`
  before it reads `/server_info`. If the route is deleted, the router cannot skip a backend that is
  still starting or has failed. Load balancers lose their check.
- **Duplicated.** No. `/server_info` has no status field.
- **Boundary.** The status is fine. The `detail` text is not. When a worker dies,
  `DeepInferEngine._read_events` raises `ServingError("worker_error", event.traceback)`
  (`engine/deepinfer_adapter.py:376`). `_fail` stores that text in `EngineHealth.detail`, and
  `/health` returns it to any caller (`server/app.py:460`). So an anonymous client can read a full
  Python traceback with file paths.
- **Liveness vs readiness.** It is **readiness only**: 200 iff `READY`, 503 for `starting`,
  `draining` and `failed` (`server/app.py:457-461`). Using it as a Kubernetes `httpGet` liveness
  probe would restart a pod that is still loading weights. A liveness probe only needs "the process
  answers". `tcpSocket` gives that with no new route.

**Verdict: keep.** One line: it is the router's and the load balancer's only readiness signal.
Do not add a liveness route now. Use a TCP liveness probe.

- Contract change needed for the `detail` leak: **API-CR1** (below).
- If a deployment later insists on HTTP liveness, that is a 9th route and needs its own entry.
  It is not proposed here.

## 2. `GET /server_info`

- **Necessary.** Yes, but only for the router. `InstanceClient.server_info()`
  (`router/client.py:42`) is the only reader in the repo. The router uses it for discovery,
  compatibility (`_compatible`, `router/engine.py:68`: role, model id, family, block size) and
  balancing (`EngineLoad`). PD reads `kv_transfer_endpoint` from it. If it is deleted, the router
  cannot discover, check or balance backends.
- **Duplicated.** `model_id` and `max_model_len` are also in `/v1/models`. That overlap is small
  and harmless.
- **Boundary.** This is the route that leaks the most to an anonymous client:
  - `load.kv_blocks_used`, `load.kv_blocks_total`, `load.per_dp_rank_running`: live scheduler and
    KV-pool state, per DP rank.
  - `parallel` (DP/EP/CP/nodes) and `block_size`: the deployment layout.
  - `kv_transfer_endpoint`: the network address of the KV transport. A client that knows it can
    reach the transfer backend directly.
  - `disagg_reason`: free text with internal decision ids (`"... bridge (C-2)"`). It is chosen by
    `if info.engine == "deepinfer"` inside the HTTP layer (`server/app.py:490-494`). So the HTTP
    layer names one engine, which is the one place in `server/` that does.
- **Should it be two routes?** The split is *static vs live*, and both halves are operator data.
  Two public routes would still leak. The fix is **where** it is served, not how many routes there are.

**Verdict: move.** One line: it is router/operator data, so serve it only on an operator
listener. Keep the path and the shape, so `InstanceClient` does not change.

- Contract change: **API-CR2** (operator listener) and **API-CR4** (move `disagg_reason` behind the
  engine seam).

## 3. `GET /v1/models`

- **Necessary.** Yes. OpenAI SDKs call `models.list()` for discovery, and `model` on every
  generation route is checked against this id (`validate_generation`, `server/app.py:322`).
- **Duplicated.** Overlaps `/server_info` on `model_id`. The OpenAI shape is what SDKs need, so
  it cannot merge into `/server_info`.
- **Boundary.** No. One id, `created`, `owned_by`, `max_model_len` (an extension).
- **Does the shape survive a router in front?** Yes, today. `RouterEngine._compatible` rejects any
  backend whose `(model_id, model_family, block_size)` differs from the first one
  (`router/engine.py:72-75`). The router also takes the **minimum** `max_model_len` over its backends
  (`router/engine.py:99`). So a router serves exactly one model, which is what the route says.
  `data` is already a list. A multi-model router would add entries without breaking the shape.
  The part that would change is `RouterEngine`'s single `info`, not this route.

**Verdict: keep.** One line: the SDK needs it, and the router already enforces one model per pool.

## 4. `POST /v1/chat/completions`

- **Necessary.** Yes. This is the end-user surface for all three families: reasoning, tools,
  images and structured output.
- **Duplicated.** No other route renders chat templates or parses tools/reasoning.
- **Boundary.** One field. `ChatCompletionRequest.disaggregation` (`server/protocol.py:218`)
  lets a client hitting a PD instance directly choose `room` and `prefill_endpoint`. `docs/api.md`
  §6 says "End users never set it". The router never sends it here either: it tokenizes once and
  sends `/generate` (`docs/internal-api.md` §5, "Backends behind a router only see `/generate`").
  So the field has no legitimate sender on this route.

**Verdict: keep.** One line: it is the product, so take out the one router-only field.

- Contract change: **API-CR3**.

## 5. `POST /v1/completions`

- **Necessary.** Yes. Raw-prompt completion for evals and base models, with no chat template.
  OpenAI-SDK eval harnesses call this route, not `/generate`.
- **Duplicated.** It overlaps `/generate` when `prompt` is a list of token ids. The output
  contract is different, though: text, server-side stop strings, legacy logprobs, and OpenAI finish
  reasons collapsed from the nine engine reasons. See the next section for why they do not merge.
- **Boundary.** Same `disaggregation` field as route 4 (`server/protocol.py:292`).

**Verdict: keep.** One line: it is the OpenAI eval surface, so remove `disaggregation` from it.

- Contract change: **API-CR3**.

## 6. `POST /generate` (native)

- **Necessary.** Yes. It is the wire between a router and its backends:
  `InstanceClient.generate` posts here (`router/client.py:53`), and so does `run_pd` for both P
  and D (`disagg/orchestrate.py:39`). It is also the RL/eval surface: token ids in and out,
  `top_logprobs` up to 1000, all nine finish reasons verbatim. If it is deleted, the router and PD
  stop working.
- **`/generate` vs `/v1/completions`: merge?** No. A merge needs one of two things, and both are worse:
  - The router's wire goes through the text pipeline. Then the backend detokenizes and parses
    again, while the router already ran it once.
  - Or `/v1/completions` grows native-only fields: `input_ids`, `images`, raw finish reasons,
    `disaggregation`. Then it stops being OpenAI-shaped.

  The overlap is only "token ids in". The two output contracts differ.
- **Boundary.** `disaggregation` belongs here, but only a router should send it. Today the only
  guard is the role check: a unified instance rejects the field, and a PD instance requires it
  (`server/app.py:323-325`). There is no check on *who* sends it. That gap is the operator-listener
  question again (API-CR2).

**Verdict: keep.** One line: it is the router's wire and the token-level surface. Folding it into
`/v1/completions` would break one of the two.

## 7. `POST /requests/{request_id}/abort`

- **Necessary.** Yes. `InstanceClient.abort` (`router/client.py:116`) is how a router cancels on
  each backend. On PD it fans out to both P and D (`router/engine.py:212-217`). For a client that
  cannot simply drop its connection (for example a batch job), it is the only way to cancel. If it
  is deleted, the router cannot cancel a backend request.
- **Duplicated.** Only in effect: a client disconnect reaches the same `Engine.abort` through
  `owned_stream`'s `finally` (`server/app.py:356`). That path cannot replace the route for the
  router fan-out.
- **Is it already a sub-resource?** Yes. The path is `/requests/{id}/abort`: a command under the
  request entity, not a top-level `/abort` with an id in the body. The other REST shape,
  `DELETE /requests/{id}`, implies a resource you could also `GET`, and there is no
  `GET /requests/{id}`. `DELETE` would also suggest that a second call succeeds, while today a
  second call returns 404. The current shape is the honest one.
- **Boundary.** No engine internals cross. But there is no auth (decision D-7), and
  `X-Request-Id` is client-chosen. So anyone who knows or guesses another client's id can abort
  that request. That is an auth gap, not a route-shape gap.

**Verdict: keep.** One line: it is already scoped to the request, and the router needs it to cancel.
The real risk is cross-client abort, and it closes when D-7 brings auth. No CR entry in this round.

## 8. `POST /cache/flush`

- **Necessary.** Not for clients. Who calls it in the repo: `RouterEngine.flush_cache` fans it out
  to backends (`router/engine.py:220`), and tests call it. Its real job is operator and benchmark
  hygiene (a cold cache before a measurement). Today it frees nothing on any real engine:
  - DeepInfer prefix reuse is refused (`DeepInferEngineConfig(prefix_cache=True)` → `RuntimeError`, C-1,
    `engine/deepinfer_adapter.py:598-602`).
  - `MPKEngine.flush_cache` returns 0 (`engine/mpk.py:240`).
- **Duplicated.** No.
- **Boundary.** Yes, this one clearly crosses. The prefix cache is shared by every tenant. One
  client flushing it raises TTFT for everyone. On a router it fans out to every backend. The 503
  guard while requests run (`server/app.py:556-561`) protects correctness, not ownership. This is
  the operator's call.

**Verdict: move.** One line: global cache state belongs to the operator, so serve the route on the
operator listener with the same path and shape.

- Contract change: **API-CR2**.

---

## Proposed `docs/CHANGE-REQUESTS.md` entries

These are drafts for the lead's sign-off. They are **not** filed in `docs/CHANGE-REQUESTS.md`
in this round, because the round changes no contract.

- **API-CR1 — `/health` detail is an operator string (A/C).** `EngineHealth.detail` stays as is
  inside the seam. On the public `/health`, `detail` becomes a stable code (`worker_error`,
  `worker_exit`, `startup_failed`), and the traceback goes only to the log (`emit`). No route,
  status-code or field-name change.
- **API-CR2 — operator listener (A/D).** `ServerArgs` gains a defaulted
  `operator_host`/`operator_port` (default: same listener as today, so nothing changes until it is set).
  When set, `GET /server_info`, `POST /cache/flush`, and `POST /generate` requests that carry
  `disaggregation` are served only there. `InstanceClient` gets the operator URL, and the router
  is configured with backend operator URLs. The route table stays at 8 rows, and paths and shapes
  do not change.
- **API-CR3 — `disaggregation` only on `/generate` (A).** Remove the `disaggregation` field from
  `ChatCompletionRequest` and `CompletionRequest` (`server/protocol.py:218`, `:292`) and from
  `docs/openapi.yaml`. Unknown fields are already a 400, so a client sending it gets a clear error.
  `GenerateRequest.disaggregation` stays.
- **API-CR4 — PD capability crosses the seam typed (A/C/F).** This is the same need as PD-CR2. A typed
  `EngineInfo` capability (for example `disagg: bool`, `disagg_reason: str`) is filled by each engine,
  and `server/app.py` stops testing `info.engine == "deepinfer"`. It needs a seam change in
  `engine/types.py`, so it is cross-group.
