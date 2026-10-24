# superinfer server architecture

superinfer adds an online serving layer to DeepInfer. It follows SGLang's API architecture: an HTTP
frontend, a tokenizer manager, an engine, and a router that does data-parallel and PD placement.
Each piece is fitted to how DeepInfer runs: lockstep attention-DP over MoE-EP, block KV plus
per-sequence state, no tensor parallelism and no online scheduler. The package is `superinfer/`,
beside `deepinfer/`. It does not modify DeepInfer's engine code.

References: SGLang at `~/projects/sglang-ref/python/sglang/srt/` (paths below are relative to that
directory), DeepInfer at this repo's `deepinfer/` and `csrc/`, deployment facts from
`doc/inference_deployment_qa.md`, and H200 facts from `docs/facts-h200.md` and `docs/facts-models-h200.md`.

## 1. One picture

```
          client (OpenAI SDK, curl, router)
                    │ HTTP: 8 routes (docs/openapi.yaml)
┌───────────────────▼──────────────────────────────────────────────────────┐
│ superinfer.server.app       FastAPI routes, SSE, errors, X-Request-Id    │  group A
│ superinfer.server.protocol  pydantic request/response models             │
├──────────────────────────────────────────────────────────────────────────┤
│ superinfer.managers.tokenizer_manager   text <-> tokens, per request     │  group B
│   models.chat (ChatEncoder)   managers.detokenizer   models.parsers      │
├──────────────────────────────────────────────────────────────────────────┤
│ superinfer.engine.base.Engine   (async Protocol: the only engine seam)   │
│   ├─ StubEngine          tests, no hardware                              │  done
│   ├─ DeepInferEngine     superinfer.engine.deepinfer_adapter ───────┐    │  group C
│   ├─ MPKEngine           superinfer.engine.mpk (mirage, branch mpk) │    │  group G
│   └─ RouterEngine        superinfer.router.engine → other instances │    │  group D (+F for PD)
└─────────────────────────────────────────────────────────────────────┼────┘
                                   ZMQ (superinfer.engine.ipc)        │
              ┌───────────────────────────────────────────────────────▼────┐
              │ worker process per local DP rank (spawned)                 │
              │   deepinfer.engine.llm_engine.LLMEngine.step() loop        │
              │   + PD hooks → superinfer.disagg.transfer (group F)        │
              │   kernels: FlashMLA, DeepGEMM, DeepEP, DeepSelect, TileLang│  group G
              └────────────────────────────────────────────────────────────┘
```

Every instance serves the same eight routes: a unified model server, a prefill server, a decode
server, and the router. The router is an `Engine` whose "device" is a set of other instances,
so it needs no separate HTTP surface.

## 2. Component map: SGLang → superinfer

| SGLang component (path) | What it does there | superinfer module | Fit / replacement |
|---|---|---|---|
| `entrypoints/http_server.py` | FastAPI app, ~60 routes, launches subprocesses | `superinfer/server/app.py` (`create_app`), `superinfer/server/__main__.py` | **Copied in shape, cut to 8 routes.** No process launching in the app: `server/launch.py` builds an `Engine`, and the engine owns its processes. |
| `server_args.py` + `arg_groups/` | ~600 flags | `superinfer/server/args.py` (`ServerArgs`, `parse_args`, `validate`) | **Replaced.** Only flags that map to a DeepInfer knob or a superinfer role. No `--tp`: DeepInfer has no TP (Q&A §parallel). Parallel flags are `--dp/--ep/--cp/--nnodes/--node-rank`. |
| `entrypoints/openai/protocol.py` | OpenAI pydantic models, permissive | `superinfer/server/protocol.py` | **Copied, made strict.** `extra="forbid"`; unsupported OpenAI fields (n, logit_bias, penalties, …) are rejected instead of being silently ignored. |
| `entrypoints/openai/serving_chat.py`, `serving_completions.py` | request → `GenerateReqInput` → stream → OpenAI shapes | route handlers in `server/app.py` + `TokenizerManager.prepare_chat/prepare_completion/stream` | **Copied, flattened.** SGLang splits this across serving classes and the tokenizer manager. Here the route only converts shapes; all text work is in `TokenizerManager`. |
| `entrypoints/openai/chat_encoding.py`, `encoding_dsv32.py`, `parser/glm53_chat_template.py` | per-model prompt rendering | `superinfer/models/chat.py` (`ChatEncoder`, `CHAT_ENCODERS`) | **Copied as a protocol.** One encoder per family, selected by `ModelSpec.chat_encoder`. Each encoder returns ids plus the image list in placeholder order. |
| `parser/reasoning_parser.py`, `function_call/deepseekv41_detector.py`, `glm47_moe_detector.py`, `kimik3_detector.py` | reasoning / tool-call extraction | `superinfer/models/parsers.py` (`ReasoningParser`, `ToolCallParser` + 6 classes) | **Copied as protocols.** Streaming `feed`/`finish` interface; SGLang detectors are the reference implementations for group B. |
| `managers/tokenizer_manager.py` | tokenize, send to scheduler over ZMQ, await detokenized output, abort, flush | `superinfer/managers/tokenizer_manager.py` (`TokenizerManager`) | **Kept, minus the IPC.** It calls the in-process `Engine` instead of a ZMQ socket. The process boundary sits below the `Engine`, so the stub and the router run without any IPC at all. |
| `managers/detokenizer_manager.py` (own process) | incremental detokenize, stop strings | `superinfer/managers/detokenizer.py` (`IncrementalDetokenizer`, `StopStringMatcher`), in-process | **Replaced: no detokenizer process.** In SGLang the scheduler process must not block on detokenizing. Here the engine workers are already separate processes, so the HTTP process has spare CPU, and one fewer hop means lower TTFT. |
| `managers/scheduler.py`, `schedule_policy.py`, `schedule_batch.py` | continuous batching, chunked prefill, radix matching, PD queues | **DeepInfer's own scheduler** (`csrc/engine/scheduler.hpp`, driven by `deepinfer/engine/llm_engine.py` `LLMEngine.step`) inside `superinfer/engine/deepinfer_adapter.py` `run_engine_worker` | **Not copied.** DeepInfer already batches and does chunked prefill in C++. The adapter only feeds it: drain `SubmitBatch`/`AbortBatch` → `add_request`/`abort_request` → `step()` → `DeltaBatch`. |
| `managers/tp_worker.py`, `model_executor/model_runner.py` | forward pass | `deepinfer/worker/{worker,model_runner}.py` | **Not copied.** Untouched DeepInfer. |
| `managers/data_parallel_controller.py` | one process per DP rank, round-robin / shortest-queue dispatch | `DeepInferEngine` (spawns one worker per local DP rank, as `examples/_launch.py` `run_dp` does) + `superinfer/balance/policy.py` `DPRankPolicy` | **Kept, made role-aware.** DeepInfer DP ranks step in lockstep: `has_unfinished_requests` all-reduces over the DP group and idle ranks run placeholder steps. So balancing must equalize *work per step*, not queue length. Prefill uses `PrefillQuotaRankPolicy` (token quota). Decode uses `DecodeBalanceRankPolicy` (request count and KV length), as Q&A §LB describes. |
| `mem_cache/radix_cache.py`, `pure_swa_radix_cache.py`, `mamba_checkpoint_pool.py`, `hybrid_cache/` | token-level radix tree over KV pages; SWA and mamba variants | `superinfer/cache/prefix_index.py` (`PrefixIndex`, `PrefixHit`, `chain_hashes`) | **Replaced: block hash chain, not a radix tree.** DeepInfer allocates fixed 128-token blocks and reuses them by `fork_seq`/`pin_blocks` (`csrc/engine/scheduler.hpp`, `block_manager.hpp`). Matching is per block, so a hash chain gives the same hits with a flat dict. That also matches the hash-chain matching the Q&A describes for production. The index also stores a **state checkpoint** per block boundary: the SWA window for V4.1, the KDA recurrent state for GLM-5.3 and Kimi-K3. It applies DeepInfer's hit rule (cap at L−134, back off one block when the state is missing). |
| `mem_cache/hicache_storage.py`, `storage/` (3FS, mooncake store) | L2/L3 KV offload | — | **Deferred.** Q&A names 3FS for production. Round 1 keeps KV on-GPU. `PrefixIndex.evict` is the only hook. |
| `disaggregation/prefill.py`, `decode.py`, `base/`, `mooncake/`, `nixl/` | PD: bootstrap room, KV sender/receiver, per-backend transfer | `superinfer/disagg/transfer.py` (`KVTransferBackend`, `LoopbackTransfer`, `make_kv_transfer`), `superinfer/disagg/orchestrate.py` (`mint_room`, `run_pd`); engine side: the PD hooks of `LLMEngine` (`init_pd_split`, `do_save_kvcache`, `pe_*`, `send_processed_prompts`), selected by `EngineType.PROMPT/COMPLETION` | **Kept as concepts, fitted to DeepInfer's hooks.** SGLang's room/bootstrap model carries over: the router mints `room` and sends the same request to P and D with `disaggregation={room, prefill_endpoint}`. Unlike SGLang there is **no PD-specific route and no bootstrap server**: P publishes `KVExport` on its `kv_transfer_endpoint` (advertised in `/server_info`) and D pulls it. The transport is a protocol. `loopback` (same host, tests) is specified; Mooncake and NIXL are `TODO(research)`. |
| `sgl-router/` (Rust), `sgl-model-gateway/` | cache-aware LB across instances, PD routing | `superinfer/router/engine.py` (`RouterEngine`, `BackendPools`), `superinfer/router/client.py` (`InstanceClient`), `superinfer/balance/policy.py` `InstancePolicy` | **Replaced by a Python `Engine`.** The router serves the same 8 routes, tokenizes once, and forwards token-level `/generate`. That gives one API, one test suite and one set of parsers. A Rust gateway is a later optimization that would sit behind the same contract. |
| `entrypoints/engine.py` (offline `Engine`) | in-process offline API | `deepinfer/entrypoints/llm.py` `LLM`, `examples/offline_inference.py` | **Untouched.** DeepInfer's offline entry point keeps working. superinfer never imports it. |
| `layers/`, `models/`, kernel packages | model code + kernels | `deepinfer/model_executor/models/*` + vendored kernels; new families in the same tree (group E); H200 matrix in `docs/kernels.md` (group G) | **Not copied.** Model code stays in DeepInfer's model executor, the only place that can drive its kernels. |
| `megakernels/` | SGLang's megakernel experiments | `superinfer/engine/mpk.py` (`MPKEngine`) | **Different engine, same seam.** MPK compiles the decode step into one persistent kernel. It is an `Engine` implementation, not a DeepInfer backend. |

## 3. Process model

```
HTTP process (uvicorn, one asyncio loop)
  FastAPI app ── TokenizerManager ── DeepInferEngine
                                        │  ZMQ PUSH  ipc://<ipc_dir>/cmd-<rank>   SubmitBatch | AbortBatch | FlushCache | Shutdown
                                        │  ZMQ PULL  ipc://<ipc_dir>/events      WorkerReady | DeltaBatch | CacheFlushed | WorkerFailed
          ┌─────────────────────────────┼──────────────────────────┐
     worker dp_rank=0             worker dp_rank=1   ...      worker dp_rank=N-1     (spawn context)
     CUDA_VISIBLE_DEVICES set before `import deepinfer` (same rule as examples/_config.py create_llm)
     loop: drain commands → add_request/abort_request → step() → clone RequestOutput → DeltaBatch
```

- **Why workers are processes.** DeepInfer's distributed init, CUDA context and the
  `CUDA_VISIBLE_DEVICES`-before-import rule all assume one process per DP rank (`examples/_launch.py`).
  The HTTP process imports no torch at all, so `--help` and `/health` need no GPU.
- **Lockstep.** All local ranks must call `step()` at the same cadence. `has_unfinished_requests`
  all-reduces over DP, so a rank with nothing to do still steps (placeholder batch). The worker
  loop therefore never blocks waiting for commands while any rank in the group has work. The
  adapter's `DPRankPolicy` decides where new requests go so that per-step work stays even.
- **Multi-node.** Each node runs one HTTP process (`--node-rank`) over its local ranks. Only
  node 0's instance is registered with the router. Exactly how non-zero nodes receive requests
  (forwarded by node 0 vs. registered separately) is decision D-6 in `docs/round1-report.md`.
- **`RequestOutput` must be copied before the next `step()`.** Its arrays alias engine buffers.
  `to_token_delta` copies into a `TokenDelta`, which is all that crosses the IPC boundary.

## 4. Request lifecycle

Chat request on a unified instance:

1. `POST /v1/chat/completions`. pydantic validates; unknown fields → 400. `X-Request-Id` or a fresh
   uuid becomes the request id.
2. `TokenizerManager.prepare_chat` → `ChatEncoder.encode` (family-specific template, thinking
   on/off from `reasoning_effort`, tools) → `EngineRequest` (ids, `SamplingSpec`, images, stop
   token ids = tokenizer EOS + encoder stop ids).
3. `TokenizerManager.stream` → `engine.generate(request)` → async iterator of `TokenDelta`.
4. Per delta: `IncrementalDetokenizer.feed` → `StopStringMatcher.feed` (a match aborts the engine
   request, finish `stop_string`) → `ReasoningParser.feed` → `ToolCallParser.feed` →
   `GenerationEvent`.
5. The route renders events as `ChatCompletionChunk` SSE, or accumulates one `ChatCompletionResponse`.
   A client disconnect closes the iterator, which aborts the engine request (`client_abort`).

On the router, steps 1–2 run at the router. The `Engine` there is a `RouterEngine`, which sends
the `EngineRequest` as `POST /generate` to a backend via `InstanceClient`.

### PD (router with prefill and decode pools)

```
router: room = mint_room(); P = pick(prefill pool), D = pick(decode pool)
   ├─ POST P/generate {input_ids, sampling, disaggregation:{room, prefill_endpoint:P.kv_transfer_endpoint}}
   │      P (EngineRole.PREFILL): prefill → first token → KVTransferBackend.publish(KVExport{room, blocks, state, first_token})
   │      P's stream yields one TokenDelta with finish=None and is dropped by the router
   └─ POST D/generate {same body}   ← streamed back to the client
          D (EngineRole.DECODE): KVTransferBackend.pull(prefill_endpoint, room) → import blocks/state
          → emits the first token (from KVExport) → decodes
```

- **The decode side owns the client stream**, including the first token, so there is exactly one
  stream to proxy and one place for finish/usage.
- **Abort** goes to both P and D.
- **Failure on P** fails D's pull with `TransferState.FAILED`. D finishes with `abort` and the
  router returns an `error` finish.
- The same `run_pd` runs whether the backends are on one host (loopback) or across nodes
  (Mooncake/NIXL).

## 5. KV cache and prefix reuse

DeepInfer's open-source release has **no KV cache system** across requests: blocks are freed when
a sequence finishes. superinfer adds the policy layer; the mechanism already exists in DeepInfer
(`fork_seq` and `pin_blocks`). In the worker process:

- **On finish** (`finalize_seq` hook), the adapter `pin_blocks` the full blocks and
  `PrefixIndex.insert(token_ids, block_ids, checkpoints)` records each block-boundary
  chain hash → block id, plus the state checkpoint where one exists.
- **On a new request**, `PrefixIndex.lookup(ids)` walks the chain. The hit length is capped at
  `len − spec.prefix_tail_margin` (134 for V4.1: a 128-token SWA replay window plus 6 for the
  speculative backtrack). If the state checkpoint at the hit boundary is missing, the hit backs
  off one block. A hit becomes `fork_seq(seq, blocks)`.
- **Recurrent families** (GLM-5.3, Kimi-K3: `StateKind.RECURRENT`) need a KDA state snapshot at
  the exact hit boundary, so the hit rule is "longest boundary with a snapshot". The snapshot
  cadence is decision D-3.
- **Eviction** is LRU by block. Before handing blocks back to the engine allocator, it calls
  `PrefixIndex.evict` → `unpin`.
- **`POST /cache/flush`** clears the index and unpins everything. It answers 503 while requests
  run, because pinned blocks may be shared by running sequences.

The index lives **inside each DP rank's worker**, because block ids are rank-local. Cache-aware
routing *across* ranks or instances can reuse the same `chain_hashes` function without seeing
block ids.

## 6. Parallelism

| Axis | DeepInfer | superinfer |
|---|---|---|
| TP | none: "no TP" (Q&A) | no flag |
| Attention DP | one process per rank, lockstep | `--dp`, `DeepInferEngine` spawns ranks, `DPRankPolicy` places requests |
| MoE EP | DeepEP, EP = DP×CP inside an instance; prefill EP2–8, decode EP64–128 in production (Q&A) | `--ep` passed through to DeepInfer config |
| CP | optional, DeepEP `BucketBuffer` | `--cp` passed through |
| Instances | — | router pools: `--unified-backends`, or `--prefill-backends` + `--decode-backends` |

On H200, Kimi-K3 cannot fit one 8×H200 node (MXFP4 ≈1.68 TB vs 1128 GB HBM; `docs/facts-models-h200.md`).
It needs `--nnodes 2` at minimum.

## 7. Engine interface (summary)

`superinfer/engine/base.py`; full signatures are in `docs/internal-api.md`.

```python
class Engine(Protocol):
    @property
    def info(self) -> EngineInfo: ...
    async def start(self) -> None: ...
    async def shutdown(self) -> None: ...
    def generate(self, request: EngineRequest) -> AsyncIterator[TokenDelta]: ...
    async def abort(self, request_id: str) -> bool: ...
    async def flush_cache(self) -> int: ...
    def health(self) -> EngineHealth: ...
    def load(self) -> EngineLoad: ...
```

- **Token-level.** No strings cross this seam.
- **Engine-neutral.** No DeepInfer type crosses it either; `FinishReason` values are normalized,
  and the DeepInfer strings are mapped in the adapter.
- **The only DeepInfer import site** is `superinfer/engine/deepinfer_adapter.py`, enforced by
  `tests/server` (see `docs/todo.md` T-A4).

## 8. What SGLang has that superinfer deliberately leaves out

| Left out | Why |
|---|---|
| `/v1/responses`, embeddings, rerank, score, classify, transcription, Anthropic/Ollama shims | Not needed for the three families' chat/completion serving. Each would be one more route. |
| `n > 1`, batched prompts, `logit_bias`, frequency/presence/repetition penalties, `min_p` | DeepInfer `SamplingParams` has no such fields (temperature, top_p, top_k, ignore_eos, max_tokens, top_logprobs, so_args, seq_seed only). The API rejects them rather than pretending. |
| `/update_weights_*`, LoRA, sessions, `/start_profile` | Not needed in round 1. Weight sync for RL is a later native route. |
| Health-generate (`/health_generate`), `/get_load`, `/get_server_info` aliases | Covered by `/health` (readiness) and `/server_info` (facts and load). No aliases. |
| Tokenize/detokenize routes | `/generate` is token-level; clients that need ids use the HF tokenizer. |
| Separate detokenizer process | See §2. |
