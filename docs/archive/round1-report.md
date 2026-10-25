# Round 1 report

Round 1 was design only. No worker group was implemented. Every stub body is
`raise NotImplementedError("group X")`, and the only working paths are the stub engine,
`GET /health`, `GET /server_info` and `GET /v1/models`.

There was no GPU. The machine is an RTX 4070 Ti SUPER (SM89), so nothing here ran on H200, and
`.venv` has no torch.

Base commit: upstream `9bd9cf2` ("Bump DeepEP to f6aa38fe …").

## Files created

All files are new relative to `9bd9cf2`. No existing file was modified.

| Area | Files |
|---|---|
| Brief and deps | `docs-brief-round1.md`, `requirements-server.txt` |
| Design docs | `docs/server-architecture.md`, `docs/openapi.yaml`, `docs/api.md`, `docs/internal-api.md`, `docs/parallel-plan.md`, `docs/todo.md`, `docs/kernels.md`, `docs/round1-report.md` |
| Research inputs | `docs/facts-h200.md`, `docs/facts-models-h200.md`, `docs/research/research-glm53.md`, `docs/research/research-kimi-k3.md` |
| Skeleton (A) | `superinfer/__init__.py`, `superinfer/server/{__init__,__main__,app,args,launch,protocol}.py`, `superinfer/engine/{__init__,base,types,stub}.py` |
| Skeleton (B) | `superinfer/managers/{__init__,tokenizer_manager,detokenizer}.py`, `superinfer/models/{__init__,tokenizer,chat,parsers}.py` |
| Skeleton (C) | `superinfer/engine/{deepinfer_adapter,ipc}.py` |
| Skeleton (D) | `superinfer/balance/{__init__,policy}.py`, `superinfer/cache/{__init__,prefix_index}.py`, `superinfer/router/{__init__,client,engine}.py` |
| Skeleton (E) | `superinfer/models/registry.py` |
| Skeleton (F) | `superinfer/disagg/{__init__,transfer,orchestrate}.py` |
| Skeleton (G) | `superinfer/kernels/{__init__,probe}.py`, `superinfer/engine/mpk.py` |
| Tests and gate | `scripts/gate.sh`, `tests/server/{__init__,conftest,test_cli,test_contract,test_engine_seam,test_group_tags,test_info_routes,test_skeleton_routes,test_stub_engine}.py` |

**Notes:**
- The four research inputs were already in the working tree when the round started. They were
  committed unchanged as inputs (`55206a1`).
- `scripts/launch-group.sh` belongs to the owner. It is left untracked on purpose.
- `deepinfer/`, `examples/`, `csrc/`, `vendor/`, `setup.py`, `pyproject.toml` and
  `requirements.txt` are untouched (proof below).

## Routes: 8

| Method | Path | Round-1 behaviour |
|---|---|---|
| GET | `/health` | 200 `{"status":"ready"}` (503 when the engine is not ready) |
| GET | `/server_info` | 200: args + `EngineInfo` |
| GET | `/v1/models` | 200: one model |
| POST | `/v1/chat/completions` | 501 `code: "group A"` |
| POST | `/v1/completions` | 501 `code: "group A"` |
| POST | `/generate` | 501 `code: "group A"` |
| POST | `/requests/{request_id}/abort` | 501 `code: "group A"` |
| POST | `/cache/flush` | 501 `code: "group A"` |

The full contract is in `docs/openapi.yaml`, with prose in `docs/api.md`.

## Groups: 7

| Group | Scope | Stubs |
|---|---|---|
| A | HTTP, protocol, args, engine types, stub engine | 9 |
| B | text pipeline (tokenizer, chat templates, reasoning/tool parsers, detokenizer) | 35 |
| C | DeepInfer adapter, IPC, PD hooks | 16 |
| D | load balance, prefix index, router engine | 36 |
| E | model registry + GLM-5.3 / Kimi-K3 ports | 1 |
| F | PD KV transfer and orchestration | 10 |
| G | kernel probe + MPK engine | 12 |
| | **total** | **119** |

The owned paths and acceptance commands are in `docs/parallel-plan.md`. The ordered tasks are in
`docs/todo.md`.

## Decisions I could not make

Each of these needs the owner, or facts that round 1 could not obtain (no H200, no network access
to a private checkpoint, or a rule I am not allowed to change).

| ID | Decision | Why I could not make it |
|---|---|---|
| D-1 | KV transfer backend: Mooncake vs. NIXL | The choice depends on the H200 cluster's RDMA fabric and which library it already runs. Both are behind `KVTransfer`. Round 1 ships only `loopback`. |
| D-2 | May group E add new model files under `deepinfer/model_executor/models/`? | The brief says "do not edit `deepinfer/`". New files there are arguably not edits, but that is the owner's call. If the answer is no, the ports go in `superinfer/models/ports/`, and the seam allowlist in `tests/server/test_engine_seam.py` changes (a seam change, per parallel-plan). |
| D-3 | Recurrent-state (KDA) snapshot cadence for prefix reuse on GLM-5.3 and Kimi-K3 | It is a memory-vs-hit-rate trade-off that needs measurement on H200 with real traffic. |
| D-4 | The exact Kimi-K3 `config.json` `architectures` string | The research report cites vLLM's model class but not a checkpoint `config.json` I could read. Registry detection needs the literal string. |
| D-5 | Support `n > 1` and batched prompts? | DeepInfer has no parallel-sampling fork. Emulating it with N independent requests changes prefix-cache and billing semantics. Rejected (400) for now. |
| D-6 | Multi-node request intake: node 0 forwards, or each node registers separately with the router | Depends on how DeepInfer's multi-node launch is run in production. It changes the router's backend list. |
| D-7 | Auth (API keys, per-key limits) | It is a product decision and the brief does not require it. None in round 1. |
| D-8 | `stop_token_ids` enforced server-side | DeepInfer only knows `eos_id`, so the server must stop on other ids. That means up to one extra decoded token per request. Accepting that cost is the owner's call; the docs assume yes. |
| D-9 | `reasoning_effort` → per-family thinking budget mapping | No family publishes a budget table. Picking numbers is a product decision. |
| D-10 | `extra="forbid"` on request bodies | Strict bodies catch typos, but some OpenAI clients send fields we do not list, and those requests would get 400. Kept strict; the rejected fields are pinned in tests so loosening is a one-line change. |
| D-11 | Prefix-cache block retention | The DeepInfer release has no KV cache system that pins blocks across requests. Group D's prefix index needs `fork_seq`/`pin_blocks` semantics. Whether C may wrap the existing block manager API, or this waits for upstream, is open. |
| D-12 | Kimi-K3 on 16 × H200 across 2 nodes | The ~1.68 TB checkpoint does not fit on 8 × H200 (8 × 141 GB). Two-node EP is required. That needs D-6 and a second node budget. |
| D-13 | MPK target model and its SM90 coverage | I could not confirm which architectures Mirage MPK supports on SM90 (`TODO(research)` in kernels.md). None of the three target models is known to be supported. |
| D-14 | FlashMLA pin: `ba89a34` (has the Hopper sparse paths) vs. DeepInfer's `2e5429f` (no Hopper, new KV format) | Moving the submodule pin is a `vendor/` change, which is outside my scope. Both pins break something: the old one has the wrong KV format for current DeepInfer, and the new one has no SM90. |
| D-15 | BF16 vs. FP8 KV cache on Hopper | The sources contradict each other for GLM-5.3 (research-glm53 §3.3). DeepSeek-V4.1 defaults to FP4 KV, which SM90 cannot read. This needs an H200 accuracy and memory test. |
| D-16 | DeepSeek chat encoding: depend on `deepseek-recipe` or port it into `superinfer/models/chat.py` | It is a dependency-policy choice. A port drifts from upstream; a dependency pins an external repo. |
| D-17 | `use_fused_norm_rope_attn_rope_cast` is selected at `deepinfer/model_executor/models/v4_modules/attn.py:87` with no arch check | On SM90 it would choose a kernel that only exists on SM100. Forcing the unfused path needs either a `deepinfer/` edit (forbidden) or an adapter-side override. The owner must say which. |
| D-18 | DeepSeek-V4.1-Flash on H200 is not "native" | The routed experts are MXFP4 (`hugging_face/config.py:264`), the main KV is FP4 by default (`config.py:303`) and the indexer QK is FP4 (`deepseek.py:460`). DeepGEMM has no SM90 FP4 kernels. The options (dequant to FP8 at load, Marlin W4A16, or an FP8 checkpoint) differ in accuracy and memory and need H200 measurement. |

## Commands and their real output

Everything below was captured on 2026-10-24 from this checkout. Tracebacks and warnings are
left in.

### Gate

```console
$ scripts/gate.sh
== import check
imported 33 modules
== route table
GET   /health
GET   /server_info
GET   /v1/models
POST  /v1/chat/completions
POST  /v1/completions
POST  /generate
POST  /requests/{request_id}/abort
POST  /cache/flush
8 routes
== pytest
........................................................................ [ 96%]
...                                                                      [100%]
=============================== warnings summary ===============================
.venv/lib/python3.12/site-packages/starlette/testclient.py:45
  /home/ckl/projects/superinfer/.venv/lib/python3.12/site-packages/starlette/testclient.py:45: DeprecationWarning: The anyio.abc.BlockingPortal alias is deprecated, use anyio.from_thread.BlockingPortal instead.
    _PortalFactoryType = Callable[[], AbstractContextManager[anyio.abc.BlockingPortal]]

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
75 passed, 1 warning in 0.85s
[exit 0]
```

### CLI help

```console
$ .venv/bin/python -m superinfer.server --help
usage: python -m superinfer.server [-h] [--host HOST] [--port PORT]
                                   [--engine {stub,deepinfer,mpk,router}]
                                   [--role {unified,prefill,decode}]
                                   [--model MODEL]
                                   [--served-model-name SERVED_MODEL_NAME]
                                   [--model-family MODEL_FAMILY] [--dp DP]
                                   [--ep EP] [--cp CP] [--nnodes NNODES]
                                   [--node-rank NODE_RANK]
                                   [--max-model-len MAX_MODEL_LEN]
                                   [--max-num-seqs MAX_NUM_SEQS]
                                   [--max-num-batched-tokens MAX_NUM_BATCHED_TOKENS]
                                   [--gpu-memory-utilization GPU_MEMORY_UTILIZATION]
                                   [--kv-transfer {loopback,mooncake,nixl}]
                                   [--unified-backends URL[,URL...]]
                                   [--prefill-backends URL[,URL...]]
                                   [--decode-backends URL[,URL...]]
                                   [--log-level {debug,info,warning,error}]

SuperInfer HTTP server: OpenAI-compatible and native routes over a swappable
engine.

options:
  -h, --help            show this help message and exit
  --log-level {debug,info,warning,error}

network:
  --host HOST
  --port PORT

engine:
  --engine {stub,deepinfer,mpk,router}
                        engine implementation (stub needs no GPU)
  --role {unified,prefill,decode}
                        instance role; prefill/decode need --kv-transfer
                        (ignored by --engine router)
  --model MODEL         HF model id or local checkpoint directory (required
                        except for stub/router)
  --served-model-name SERVED_MODEL_NAME
                        model id exposed by /v1/models (default: --model)
  --model-family MODEL_FAMILY
                        override family detection from config.json
                        architectures

parallelism (DeepInfer: attention DP + MoE EP, optional CP; no TP):
  --dp DP               data-parallel ranks (default: ep // cp)
  --ep EP               expert-parallel size
  --cp CP               context-parallel size
  --nnodes NNODES
  --node-rank NODE_RANK

scheduling and memory:
  --max-model-len MAX_MODEL_LEN
  --max-num-seqs MAX_NUM_SEQS
  --max-num-batched-tokens MAX_NUM_BATCHED_TOKENS
  --gpu-memory-utilization GPU_MEMORY_UTILIZATION

disaggregation:
  --kv-transfer {loopback,mooncake,nixl}
                        KV transfer backend for prefill/decode roles

router (--engine router):
  --unified-backends URL[,URL...]
  --prefill-backends URL[,URL...]
  --decode-backends URL[,URL...]
[exit 0]
```

### Live stub server: /health, /v1/models, a 501 route

```console
$ .venv/bin/python -m superinfer.server --engine stub --port 30000 &
$ curl -i http://127.0.0.1:30000/health
HTTP/1.1 200 OK
date: Sat, 24 Oct 2026 07:05:54 GMT
server: uvicorn
content-length: 30
content-type: application/json
x-request-id: e23ef4c7c1d74be2898b9b595210ef4c

{"status":"ready","detail":""}
$ curl -s http://127.0.0.1:30000/v1/models
{"object":"list","data":[{"id":"stub","object":"model","created":1792825551,"owned_by":"superinfer","max_model_len":4096}]}
$ curl -i -X POST http://127.0.0.1:30000/v1/chat/completions -H 'content-type: application/json' -d '{"model":"stub","messages":[{"role":"user","content":"hi"}]}'
HTTP/1.1 501 Not Implemented
date: Sat, 24 Oct 2026 07:05:54 GMT
server: uvicorn
content-length: 115
content-type: application/json
x-request-id: aaaf584195af441a95a172de6ce20b30

{"error":{"message":"/v1/chat/completions is not implemented yet","type":"not_implemented_error","code":"group A"}}
$ kill %1   # server log follows
[server exit 143]
INFO:     Started server process [1982646]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:30000 (Press CTRL+C to quit)
INFO:     127.0.0.1:35784 - "GET /health HTTP/1.1" 200 OK
INFO:     127.0.0.1:35796 - "GET /v1/models HTTP/1.1" 200 OK
INFO:     127.0.0.1:35812 - "POST /v1/chat/completions HTTP/1.1" 501 Not Implemented
INFO:     Shutting down
INFO:     Waiting for application shutdown.
INFO:     Application shutdown complete.
INFO:     Finished server process [1982646]
```

### Offline entrypoint is untouched and still parses

A real offline run (`python examples/offline_inference.py` with a model) needs torch and an SM100
GPU, so it was not run. The proof here is narrower: the files are byte-identical to the base
commit, they compile, and the entrypoint still builds its CLI.

#### deepinfer/ and friends unchanged since the base commit (empty diff)

```console
$ git diff --stat 9bd9cf2 HEAD -- deepinfer examples csrc vendor setup.py pyproject.toml requirements.txt; git status --porcelain -- deepinfer examples csrc vendor setup.py pyproject.toml requirements.txt
[exit 0]
```

#### deepinfer and examples byte-compile

```console
$ .venv/bin/python -m compileall -q deepinfer examples
[exit 0]
```

#### Offline entrypoint --help

```console
$ .venv/bin/python examples/offline_inference.py --help
usage: offline_inference.py [-h] [--model_name MODEL_NAME] [--ep EP] [--dp DP]
                            [--cp CP] [--disable_eplb]
                            [--sampler_force_topk SAMPLER_FORCE_TOPK]
                            [--long_context] [--check_structured_output]

V4 offline inference

options:
  -h, --help            show this help message and exit
  --model_name MODEL_NAME
                        HF model id or local HF checkpoint directory
  --ep EP
  --dp DP
  --cp CP
  --disable_eplb
  --sampler_force_topk SAMPLER_FORCE_TOPK
  --long_context        Use 16389 input tokens and 4096 output tokens per
                        sample
  --check_structured_output
                        Validate structured output using the same LLM after
                        PPL generation
[exit 0]
```

### Every NotImplementedError in superinfer/ (119 group stubs + the app's 501 handler)

```console
$ grep -rn "NotImplementedError" superinfer/
superinfer/engine/deepinfer_adapter.py:77:        raise NotImplementedError("group C")
superinfer/engine/deepinfer_adapter.py:81:        raise NotImplementedError("group C")
superinfer/engine/deepinfer_adapter.py:85:        raise NotImplementedError("group C")
superinfer/engine/deepinfer_adapter.py:88:        raise NotImplementedError("group C")
superinfer/engine/deepinfer_adapter.py:92:        raise NotImplementedError("group C")
superinfer/engine/deepinfer_adapter.py:95:        raise NotImplementedError("group C")
superinfer/engine/deepinfer_adapter.py:98:        raise NotImplementedError("group C")
superinfer/engine/deepinfer_adapter.py:101:        raise NotImplementedError("group C")
superinfer/engine/deepinfer_adapter.py:104:        raise NotImplementedError("group C")
superinfer/engine/deepinfer_adapter.py:112:    raise NotImplementedError("group C")
superinfer/engine/deepinfer_adapter.py:119:    raise NotImplementedError("group C")
superinfer/engine/deepinfer_adapter.py:127:    raise NotImplementedError("group C")
superinfer/engine/deepinfer_adapter.py:136:    raise NotImplementedError("group C")
superinfer/engine/deepinfer_adapter.py:142:    raise NotImplementedError("group C")
superinfer/engine/deepinfer_adapter.py:146:    raise NotImplementedError("group C")
superinfer/engine/mpk.py:34:        raise NotImplementedError("group G")
superinfer/engine/mpk.py:38:        raise NotImplementedError("group G")
superinfer/engine/mpk.py:42:        raise NotImplementedError("group G")
superinfer/engine/mpk.py:45:        raise NotImplementedError("group G")
superinfer/engine/mpk.py:48:        raise NotImplementedError("group G")
superinfer/engine/mpk.py:51:        raise NotImplementedError("group G")
superinfer/engine/mpk.py:55:        raise NotImplementedError("group G")
superinfer/engine/mpk.py:58:        raise NotImplementedError("group G")
superinfer/engine/mpk.py:61:        raise NotImplementedError("group G")
grep: superinfer/engine/__pycache__/deepinfer_adapter.cpython-312.pyc: 匹配到二进制文件
grep: superinfer/engine/__pycache__/mpk.cpython-312.pyc: 匹配到二进制文件
superinfer/server/protocol.py:453:    raise NotImplementedError("group A")
superinfer/server/protocol.py:457:    raise NotImplementedError("group A")
superinfer/server/protocol.py:463:    raise NotImplementedError("group A")
superinfer/server/protocol.py:467:    raise NotImplementedError("group A")
superinfer/server/launch.py:53:    raise NotImplementedError("group C")
superinfer/server/launch.py:57:    raise NotImplementedError("group G")
superinfer/server/launch.py:63:    raise NotImplementedError("group D")
superinfer/server/app.py:74:    @app.exception_handler(NotImplementedError)
superinfer/server/app.py:75:    async def on_not_implemented(request: Request, exc: NotImplementedError) -> JSONResponse:
superinfer/server/app.py:125:        raise NotImplementedError("group A")
superinfer/server/app.py:130:        raise NotImplementedError("group A")
superinfer/server/app.py:135:        raise NotImplementedError("group A")
superinfer/server/app.py:142:        raise NotImplementedError("group A")
superinfer/server/app.py:147:        raise NotImplementedError("group A")
grep: superinfer/server/__pycache__/app.cpython-312.pyc: 匹配到二进制文件
grep: superinfer/server/__pycache__/launch.cpython-312.pyc: 匹配到二进制文件
grep: superinfer/server/__pycache__/protocol.cpython-312.pyc: 匹配到二进制文件
superinfer/models/registry.py:113:    raise NotImplementedError("group E")
superinfer/models/tokenizer.py:56:    raise NotImplementedError("group B")
superinfer/models/chat.py:39:        raise NotImplementedError("group B")
superinfer/models/chat.py:48:        raise NotImplementedError("group B")
superinfer/models/chat.py:53:        raise NotImplementedError("group B")
superinfer/models/chat.py:62:        raise NotImplementedError("group B")
superinfer/models/chat.py:67:        raise NotImplementedError("group B")
superinfer/models/chat.py:76:        raise NotImplementedError("group B")
superinfer/models/parsers.py:49:        raise NotImplementedError("group B")
superinfer/models/parsers.py:52:        raise NotImplementedError("group B")
superinfer/models/parsers.py:55:        raise NotImplementedError("group B")
superinfer/models/parsers.py:60:        raise NotImplementedError("group B")
superinfer/models/parsers.py:63:        raise NotImplementedError("group B")
superinfer/models/parsers.py:66:        raise NotImplementedError("group B")
superinfer/models/parsers.py:71:        raise NotImplementedError("group B")
superinfer/models/parsers.py:74:        raise NotImplementedError("group B")
superinfer/models/parsers.py:77:        raise NotImplementedError("group B")
superinfer/models/parsers.py:82:        raise NotImplementedError("group B")
superinfer/models/parsers.py:85:        raise NotImplementedError("group B")
superinfer/models/parsers.py:88:        raise NotImplementedError("group B")
superinfer/models/parsers.py:93:        raise NotImplementedError("group B")
superinfer/models/parsers.py:96:        raise NotImplementedError("group B")
superinfer/models/parsers.py:99:        raise NotImplementedError("group B")
superinfer/models/parsers.py:104:        raise NotImplementedError("group B")
superinfer/models/parsers.py:107:        raise NotImplementedError("group B")
superinfer/models/parsers.py:110:        raise NotImplementedError("group B")
grep: superinfer/models/__pycache__/tokenizer.cpython-312.pyc: 匹配到二进制文件
grep: superinfer/models/__pycache__/parsers.cpython-312.pyc: 匹配到二进制文件
grep: superinfer/models/__pycache__/chat.cpython-312.pyc: 匹配到二进制文件
grep: superinfer/models/__pycache__/registry.cpython-312.pyc: 匹配到二进制文件
superinfer/managers/detokenizer.py:18:        raise NotImplementedError("group B")
superinfer/managers/detokenizer.py:22:        raise NotImplementedError("group B")
superinfer/managers/detokenizer.py:26:        raise NotImplementedError("group B")
superinfer/managers/detokenizer.py:34:        raise NotImplementedError("group B")
superinfer/managers/detokenizer.py:38:        raise NotImplementedError("group B")
superinfer/managers/detokenizer.py:42:        raise NotImplementedError("group B")
superinfer/managers/tokenizer_manager.py:64:        raise NotImplementedError("group B")
superinfer/managers/tokenizer_manager.py:69:        raise NotImplementedError("group B")
superinfer/managers/tokenizer_manager.py:72:        raise NotImplementedError("group B")
superinfer/managers/tokenizer_manager.py:76:        raise NotImplementedError("group B")
grep: superinfer/managers/__pycache__/detokenizer.cpython-312.pyc: 匹配到二进制文件
grep: superinfer/managers/__pycache__/tokenizer_manager.cpython-312.pyc: 匹配到二进制文件
superinfer/balance/policy.py:43:        raise NotImplementedError("group D")
superinfer/balance/policy.py:46:        raise NotImplementedError("group D")
superinfer/balance/policy.py:53:        raise NotImplementedError("group D")
superinfer/balance/policy.py:56:        raise NotImplementedError("group D")
superinfer/balance/policy.py:64:        raise NotImplementedError("group D")
superinfer/balance/policy.py:67:        raise NotImplementedError("group D")
superinfer/balance/policy.py:72:        raise NotImplementedError("group D")
superinfer/balance/policy.py:75:        raise NotImplementedError("group D")
grep: superinfer/balance/__pycache__/policy.cpython-312.pyc: 匹配到二进制文件
superinfer/cache/prefix_index.py:35:    raise NotImplementedError("group D")
superinfer/cache/prefix_index.py:40:        raise NotImplementedError("group D")
superinfer/cache/prefix_index.py:44:        raise NotImplementedError("group D")
superinfer/cache/prefix_index.py:47:        raise NotImplementedError("group D")
superinfer/cache/prefix_index.py:52:        raise NotImplementedError("group D")
superinfer/cache/prefix_index.py:56:        raise NotImplementedError("group D")
superinfer/cache/prefix_index.py:60:        raise NotImplementedError("group D")
superinfer/cache/prefix_index.py:64:        raise NotImplementedError("group D")
grep: superinfer/cache/__pycache__/prefix_index.cpython-312.pyc: 匹配到二进制文件
superinfer/disagg/transfer.py:82:        raise NotImplementedError("group F")
superinfer/disagg/transfer.py:86:        raise NotImplementedError("group F")
superinfer/disagg/transfer.py:89:        raise NotImplementedError("group F")
superinfer/disagg/transfer.py:92:        raise NotImplementedError("group F")
superinfer/disagg/transfer.py:95:        raise NotImplementedError("group F")
superinfer/disagg/transfer.py:98:        raise NotImplementedError("group F")
superinfer/disagg/transfer.py:101:        raise NotImplementedError("group F")
superinfer/disagg/transfer.py:105:    raise NotImplementedError("group F")
superinfer/disagg/orchestrate.py:21:    raise NotImplementedError("group F")
superinfer/disagg/orchestrate.py:26:    raise NotImplementedError("group F")
grep: superinfer/disagg/__pycache__/orchestrate.cpython-312.pyc: 匹配到二进制文件
grep: superinfer/disagg/__pycache__/transfer.cpython-312.pyc: 匹配到二进制文件
superinfer/router/client.py:12:        raise NotImplementedError("group D")
superinfer/router/client.py:16:        raise NotImplementedError("group D")
superinfer/router/client.py:20:        raise NotImplementedError("group D")
superinfer/router/client.py:24:        raise NotImplementedError("group D")
superinfer/router/client.py:28:        raise NotImplementedError("group D")
superinfer/router/client.py:32:        raise NotImplementedError("group D")
superinfer/router/client.py:35:        raise NotImplementedError("group D")
superinfer/router/client.py:38:        raise NotImplementedError("group D")
superinfer/router/engine.py:28:        raise NotImplementedError("group D")
superinfer/router/engine.py:39:        raise NotImplementedError("group D")
superinfer/router/engine.py:44:        raise NotImplementedError("group D")
superinfer/router/engine.py:47:        raise NotImplementedError("group D")
superinfer/router/engine.py:50:        raise NotImplementedError("group D")
superinfer/router/engine.py:53:        raise NotImplementedError("group D")
superinfer/router/engine.py:56:        raise NotImplementedError("group D")
superinfer/router/engine.py:60:        raise NotImplementedError("group D")
superinfer/router/engine.py:64:        raise NotImplementedError("group D")
superinfer/router/engine.py:67:        raise NotImplementedError("group D")
superinfer/router/engine.py:71:        raise NotImplementedError("group D")
grep: superinfer/router/__pycache__/client.cpython-312.pyc: 匹配到二进制文件
grep: superinfer/router/__pycache__/engine.cpython-312.pyc: 匹配到二进制文件
superinfer/kernels/probe.py:31:    raise NotImplementedError("group G")
superinfer/kernels/probe.py:35:    raise NotImplementedError("group G")
grep: superinfer/kernels/__pycache__/probe.cpython-312.pyc: 匹配到二进制文件
[exit 0]
```

### Stub count per group

```console
$ for g in A B C D E F G; do echo "$g $(grep -rn "NotImplementedError(\"group $g\")" superinfer/ | wc -l)"; done
A 9
B 35
C 16
D 36
E 1
F 10
G 12
[exit 0]
```

### Commit history for this round (captured just before committing this report)

```console
$ git log --oneline 9bd9cf2..HEAD
65f40e5 Add docs/kernels.md: H200 kernel matrix per model with SM90 status and fallback
47d9f2c Add docs/todo.md: ordered tasks with owner, acceptance command and done-definition
6cd1582 Add docs/parallel-plan.md: groups A-G with owned paths and acceptance commands
5ecde7e internal-api: state which engine contract items are tested today
8f9579f Add docs/internal-api.md: per-group seam signatures and contracts
b63bb15 Add docs/api.md and pin the rejected OpenAI fields in tests
e11004c Add docs/server-architecture.md and the engine-seam import test
55206a1 Add H200 kernel research inputs (facts and per-model inventories)
3affcd7 Add tests/server and scripts/gate.sh
caf3469 Add docs/openapi.yaml: eight-route external contract
2b258e5 Use engine-neutral finish reasons; fill GLM-5.3/Kimi-K3 registry facts from research
3d6f1c4 Add server skeleton (args, launch, app, entrypoint) and group stubs for balance, cache, disagg, router, kernels
2298a13 Add engine interface, stub engine, model registry and tokenizer-manager skeleton
346b1c4 Add round-1 design brief and server requirements
```

This report is committed on top of that history as one more commit, then pushed with `git push origin main`.
