# superinfer internal API

These are the signatures each worker group codes against. The source of truth is the code under
`superinfer/`. This file is the reading guide: it lists what each seam promises, who fills it, and
who consumes it. If a signature here and one in the code disagree, the code wins and this file is
the bug. Changing a signature listed here is a cross-group change (see `docs/parallel-plan.md`,
"Changing a seam").

Notation: `-> X  [group]` names the group that fills the body. Today every listed body is
`raise NotImplementedError("group X")`, except items marked **implemented**.

## 0. Dependency direction

```
server.app ──> managers.tokenizer_manager ──> engine.base.Engine  <── engine.stub          (implemented)
    │                 │                              ^              <── engine.deepinfer_adapter ──> deepinfer (worker process only)
    │                 ├─> models.chat / parsers      │              <── engine.mpk ──> mirage (inside start())
    │                 └─> managers.detokenizer       │              <── router.engine ──> router.client ──HTTP──> other instances
    └─> server.protocol ──> engine.types             └── balance.policy, cache.prefix_index, disagg.*
```

Rules, enforced by `tests/server/test_engine_seam.py`:

- Only `superinfer/engine/deepinfer_adapter.py` may import `deepinfer`, and only inside functions
  that run in the worker process (plus `load_tokenizer`, which imports transformers only).
- No module imports `deepinfer`, `torch` or `mirage` at module level. `import superinfer.<anything>`
  works on a machine with no GPU and no CUDA.
- `engine.types` imports nothing from superinfer. Everything below the HTTP layer speaks only
  `engine.types`; pydantic models stay in `server.protocol`.

## 1. Engine-neutral types: `superinfer/engine/types.py` (implemented, owner A)

These are frozen dataclasses (slots) and `StrEnum`s. Everything that crosses a process or HTTP
boundary below the API layer is one of these.

```python
class EngineRole(StrEnum): UNIFIED, PREFILL, DECODE, ROUTER
class FinishReason(StrEnum):
    STOP, LENGTH, ABORT, PROMPT_TOO_LONG, OUT_OF_RESOURCES, GRAMMAR_ERROR, VISION_ERROR,
    STOP_STRING, CLIENT_ABORT
class StructuredOutputKind(StrEnum): JSON_SCHEMA="json", REGEX="regex", EBNF="ebnf"
class HealthStatus(StrEnum): STARTING, READY, DRAINING, FAILED

StructuredOutputSpec(kind: StructuredOutputKind, schema: str)
SamplingSpec(max_new_tokens: int, temperature=1.0, top_p=1.0, top_k=-1, ignore_eos=False,
             top_logprobs=0, return_logprobs=False, seed: int|None=None,
             stop_token_ids: tuple[int, ...]=(), structured_output: StructuredOutputSpec|None=None)
DisaggSpec(room: int, prefill_endpoint: str)
SpeculationSpec(draft_tokens: int)                                    # CR-SPEC-1
EngineRequest(request_id: str, input_ids: tuple[int, ...], sampling: SamplingSpec,
              images: tuple[bytes, ...]=(), disagg: DisaggSpec|None=None, arrival_time: float=0.0,
              speculation: SpeculationSpec|None=None)
TopLogprob(token_id: int, logprob: float)
TokenDelta(request_id: str, token_ids: tuple[int, ...], logprobs: tuple[float, ...]|None=None,
           top_logprobs: tuple[tuple[TopLogprob, ...], ...]|None=None,
           finish_reason: FinishReason|None=None, prompt_tokens=0, cached_tokens=0,
           drafted_tokens=0, accepted_tokens=0)                       # CR-SPEC-2
    .finished -> bool
ParallelLayout(data_parallel_size=1, expert_parallel_size=1, context_parallel_size=1, num_nodes=1)
EngineInfo(engine: str, role: EngineRole, model_id: str, model_family: str, max_model_len: int,
           block_size: int, parallel: ParallelLayout=ParallelLayout(), kv_transfer_endpoint: str|None=None)
EngineLoad(num_running: int, num_waiting: int, kv_blocks_used: int, kv_blocks_total: int,
           per_dp_rank_running: tuple[int, ...]=())
EngineHealth(status: HealthStatus, detail: str="")
```

Invariants:

- `TokenDelta.token_ids` may hold more than one id (speculative acceptance). `logprobs` and
  `top_logprobs`, when present, have the same length as `token_ids`.
- `prompt_tokens` and `cached_tokens` are set on the first delta of a request; later deltas send 0.
- `drafted_tokens` / `accepted_tokens` are per-delta increments (draft positions verified, and
  accepted, in the step(s) the delta covers); the server sums them per request. An engine that
  cannot honour `EngineRequest.speculation` raises `ValueError` from `generate`, never ignores it.
- `FinishReason.STOP_STRING` and `CLIENT_ABORT` are only produced by the server layer
  (`TokenizerManager`), never by an engine.
- An engine maps its native finish strings onto `FinishReason`. DeepInfer's strings and their
  mapping are in `to_finish_reason` (section 4).

## 2. The engine seam: `superinfer/engine/base.py` (implemented, owner A)

```python
class Engine(Protocol):
    @property
    def info(self) -> EngineInfo: ...                        # valid before start() returns
    async def start(self) -> None: ...                       # returns when health() is READY
    async def shutdown(self) -> None: ...                    # aborts in-flight; idempotent
    def generate(self, request: EngineRequest) -> AsyncIterator[TokenDelta]: ...
    async def abort(self, request_id: str) -> bool: ...      # False: unknown or already finished
    async def flush_cache(self) -> int: ...                  # KV blocks freed
    def health(self) -> EngineHealth: ...                    # cheap, never touches the device
    def load(self) -> EngineLoad: ...                        # cheap snapshot for routers
```

Contract for every implementation. Items 1, 3, 4 and 5 are tested against the stub today
(`tests/server/test_stub_engine.py`). Task T-A1 turns all six into a shared conformance suite that
every group-C/D/G engine must pass:

1. `generate` yields one or more deltas. Exactly one delta has `finish_reason` set, and it is the
   last one.
2. Closing the iterator early (`aclose()`, or the HTTP client disconnecting) aborts the request.
   The engine frees its KV and does not yield again.
3. `abort` on a running request makes its stream end with `FinishReason.ABORT`.
4. `request_id` is unique among in-flight requests. Submitting a duplicate raises `ValueError`.
5. A prompt of `info.max_model_len` tokens or more yields one delta with `PROMPT_TOO_LONG` and no tokens.
   It does not raise. The tokenizer manager also rejects such prompts up front with a 400.
6. `generate` with `request.disagg` set is only valid on PREFILL and DECODE roles. Other roles
   raise `ValueError`.

Implementations:

Status words are `implemented`, `partial` and `no backend` (`docs/vocabulary.md`). The table is
`superinfer.server.launch._ENGINE_STATUS`; `tests/server/test_engine_status.py` fails when the two
disagree, and checks that each `Missing` entry is what the engine's own error names.

| Class | Module | `--engine` | Group | Status | Missing |
|---|---|---|---|---|---|
| `StubEngine(model_id="stub", model_family="deepseek_v4_1", role=UNIFIED, max_model_len=4096, block_size=128, step_delay_s=0.0)` | `engine/stub.py` | `stub` | A | implemented | — |
| `DeepInferEngine(config, dp_policy, kv_transfer)` | `engine/deepinfer_adapter.py` | `deepinfer` | C | partial | prefix reuse (C-1), PD roles (C-2) |
| `MPKEngine(config)` | `engine/mpk.py` | `mpk` | G | no backend | no runtime executes its GraphPlan yet |
| `RouterEngine(pools, prefill_policy, decode_policy, poll_interval_s)` | `router/engine.py` | `router` | D | implemented | — |

`StubEngine` replays the prompt's token ids cyclically, one token per delta, until
`max_new_tokens`, the context limit, or a token in `stop_token_ids`. It has no hardware
dependency and is the fixture behind all API tests. It passes `tests/server/engine_contract.py`
for every role (`tests/server/http/test_conformance.py`).

## 3. HTTP layer: `superinfer/server/` (owner A)

```python
# server/args.py  (implemented)
ServerArgs(host="127.0.0.1", port=30000, engine="stub", role=EngineRole.UNIFIED, model=None,
           served_model_name=None, model_family=None, dp=None, ep=1, cp=1, nnodes=1, node_rank=0,
           max_model_len=None, max_num_seqs=256, max_num_batched_tokens=None,
           gpu_memory_utilization=0.85, profile=None, force_unfused_attention=None,
           prefix_cache=False, worker_start_timeout_s=600.0, draft_tokens=5,
           mpk_max_batch_size=1, expert_dtype=None, kv_transfer: KVTransferKind|None=None,
           pd_room_timeout_s=30.0, pd_lease_s=None, pd_cleanup_timeout_s=1.0,
           unified_backends=(), prefill_backends=(), decode_backends=(),
           log_settings=LogSettings())
ENGINES = ("stub", "deepinfer", "mpk", "router")
def build_parser() -> argparse.ArgumentParser
def parse_args(argv: Sequence[str] | None = None) -> ServerArgs   # exits 2 on validate() error
def validate(args: ServerArgs) -> str | None                      # error message or None

# observability/__init__.py
LogSettings(level="info", format="text")                        # frozen, spawn-safe value
def configure_logging(settings: LogSettings=LogSettings()) -> None

# server/launch.py
Runtime(engine: Engine, tokenizer: Tokenizer, spec: ModelSpec)
def build_runtime(args: ServerArgs) -> Runtime     # stub branch implemented
    _build_deepinfer(args) -> Runtime  [C]
    _build_mpk(args)       -> Runtime  [G]
    _build_router(args)    -> Runtime  [D]

# server/app.py
def create_app(engine: Engine, tokenizer: Tokenizer, spec: ModelSpec) -> FastAPI   # implemented
def route_table(app: FastAPI) -> list[tuple[str, str]]                             # implemented
    GET  /health, GET /server_info, GET /v1/models                  implemented
    POST /v1/chat/completions, /v1/completions, /generate,
         /requests/{request_id}/abort, /cache/flush                 [A]

# server/protocol.py: pydantic models for docs/openapi.yaml (implemented), and conversions:
def native_to_engine_request(request_id: str, body: GenerateRequest, arrival_time: float) -> EngineRequest  [A]
def native_sampling_to_spec(sampling: NativeSampling) -> SamplingSpec                                        [A]
def api_finish_reason(reason: FinishReason, has_tool_calls: bool) -> ApiFinishReason                         [A]
def delta_to_generate_chunk(delta: TokenDelta, completion_tokens: int) -> GenerateChunk                      [A]
```

Error mapping, already wired in `create_app`:

- request validation failure or `ValueError` → 400 `invalid_request_error`
- `NotImplementedError("group X")` → 501 `not_implemented_error` with `code = "group X"`
- abort route: `engine.abort(...)` returning False → 404 `not_found_error`, filled by A

The OpenAI routes go through `TokenizerManager`. `/generate` is token-level: it builds the
`EngineRequest` with `native_to_engine_request` and streams `GenerateChunk`s straight from
`engine.generate`, with no text pipeline. That is the route `router.client` speaks.

## 4. DeepInfer adapter: `superinfer/engine/deepinfer_adapter.py` (group C)

```python
DeepInferEngineConfig(model_path: str, served_model_name: str, model_family: str, role: EngineRole,
                      parallel: ParallelLayout, node_rank=0, max_model_len: int|None=None,
                      max_num_seqs=256, max_num_batched_tokens: int|None=None,
                      gpu_memory_utilization=0.85, chunked_prefill=True, lookahead_tokens=0,
                      trust_remote_code=True, ipc_dir="/tmp/superinfer",
                      worker_start_timeout_s=600.0, profile=None, force_unfused_attention=None,
                      prefix_cache=False, draft_tokens=5, log_settings: LogSettings|None=None)

class DeepInferEngine:     # implements Engine
    def __init__(self, config: DeepInferEngineConfig, dp_policy: DPRankPolicy,
                 kv_transfer: KVTransferBackend | None) -> None

def load_tokenizer(model_path: str, trust_remote_code: bool) -> Tokenizer
def run_engine_worker(config: DeepInferEngineConfig, dp_rank: int, addresses: IpcAddresses) -> None
def engine_class_for_role(role: EngineRole, kv_transfer: KVTransferBackend | None) -> type
def to_sampling_params(spec: SamplingSpec) -> Any           # -> deepinfer SamplingParams
def to_token_delta(request_output: Any, request_id: str, first: bool) -> TokenDelta
def to_finish_reason(deepinfer_reason: str) -> FinishReason
```

Serving configuration comes from these constructor fields and matching CLI flags, with defaults
in code. `--log-level` and `--log-format` construct one `LogSettings` value passed to workers;
an embedded engine's default `log_settings=None` preserves its caller's logging sinks.
`force_unfused_attention=None` uses the profile choice, which defaults to true.
`--expert-dtype` is an explicit dry-run precision override. MPK receives
`ServerArgs.mpk_max_batch_size` as `MPKEngineConfig.max_batch_size`.
Only `CUDA_VISIBLE_DEVICES` and `DEVICE_OFFSET` are read from the environment by the serving
adapter, as launcher-provided device facts. DeepInfer continues to own its substrate switches;
the adapter supplies its explicit `draft_tokens` choice when setting up each worker.

These are the DeepInfer calls the adapter makes. It is the only place they appear:

| Adapter step | DeepInfer call |
|---|---|
| build engine on rank r | `examples/_config.py:create_llm` order: set `CUDA_VISIBLE_DEVICES`, then import, `EngineArgs(...)`, `LLMEngine(...)` (`deepinfer/engine/llm_engine.py`) |
| submit | `LLMEngine.add_request` (llm_engine.py:472) |
| abort | `LLMEngine.abort_request` (llm_engine.py:633) |
| step decision | `LLMEngine.has_unfinished_requests` (llm_engine.py:665, all-reduce over DP: every rank calls it each iteration) |
| step | `LLMEngine.step` (llm_engine.py:860), or `flush_inflight_reqs` (977) on shutdown |
| PD hooks | `init_pd_split` (801), `do_save_kvcache` (815), `send_processed_prompts` (848), overridden in the subclass returned by `engine_class_for_role` |

`to_finish_reason` mapping:

| DeepInfer string | `FinishReason` |
|---|---|
| `stop` | STOP |
| `length` | LENGTH |
| `abort` | ABORT |
| `prompt_length_exceeded` | PROMPT_TOO_LONG |
| `insufficient_system_resource` | OUT_OF_RESOURCES |
| `xgrammar runtime errors or timeout` | GRAMMAR_ERROR |
| `ve_error` | VISION_ERROR |
| anything else | `ValueError` (fail loudly; the worker reports `WorkerFailed`) |

### IPC: `superinfer/engine/ipc.py` (implemented types, transport by C)

The transport is ZMQ over `ipc://`. There is one PUSH socket per DP rank for commands and one
shared PULL socket for events. Messages are pickled dataclasses and never carry deepinfer types.

```python
# HTTP process -> worker rank
SubmitBatch(requests: tuple[EngineRequest, ...])
AbortBatch(request_ids: tuple[str, ...])
FlushCache()
Shutdown()
# worker rank -> HTTP process
WorkerReady(dp_rank: int, num_gpu_blocks: int, block_size: int, max_model_len: int)
DeltaBatch(dp_rank: int, deltas: tuple[TokenDelta, ...], load: EngineLoad)
CacheFlushed(dp_rank: int, freed_blocks: int)
WorkerFailed(dp_rank: int, traceback: str)

IpcAddresses(commands: tuple[str, ...], events: str)
    @staticmethod under(directory: str, data_parallel_size: int) -> IpcAddresses   # implemented
```

The worker sends exactly one `DeltaBatch` per `LLMEngine.step` that produced output. `load` is that
rank's load after the step, and it is what `DPRankPolicy` sees.

## 5. Text pipeline: `superinfer/managers/`, `superinfer/models/{chat,parsers,tokenizer}.py` (group B)

```python
# models/tokenizer.py
class Tokenizer(Protocol):
    vocab_size: int (property); eos_token_ids: tuple[int, ...] (property)
    def encode(self, text: str, add_special_tokens: bool) -> list[int]
    def decode(self, token_ids: list[int], skip_special_tokens: bool) -> str
    def token_to_bytes(self, token_id: int) -> bytes
class ByteTokenizer   # implemented: one id per UTF-8 byte (0..255), EOS = 256; used with StubEngine
def load_hf_tokenizer(path: str, trust_remote_code: bool) -> Tokenizer   [B]

# models/chat.py
EncodedPrompt(input_ids: tuple[int, ...], images: tuple[bytes, ...], thinking: bool)
class ChatEncoder(Protocol):
    def encode(self, messages: list[ChatMessage], tools: list[Tool] | None,
               tool_choice: Literal["none", "auto", "required"] | NamedToolChoice | None,
               reasoning_effort: ReasoningEffort | None) -> EncodedPrompt
DeepSeekV41ChatEncoder(tokenizer) / GLM53ChatEncoder(tokenizer) / KimiK3ChatEncoder(tokenizer)   [B]

# models/parsers.py: stateful per request, fed text deltas in order, never token ids
ReasoningSplit(reasoning: str, content: str)
ToolCallFragment(index: int, call_id: str|None, name: str|None, arguments: str)
ToolSplit(content: str, calls: tuple[ToolCallFragment, ...])
class ReasoningParser(Protocol): feed(text) -> ReasoningSplit; finish() -> ReasoningSplit
class ToolCallParser(Protocol):  feed(text) -> ToolSplit;      finish() -> ToolSplit
{DeepSeekV41,GLM53,KimiK3}ReasoningParser(thinking: bool)    [B]
{DeepSeekV41,GLM53,KimiK3}ToolCallParser()                   [B]

# managers/detokenizer.py
IncrementalDetokenizer(tokenizer, skip_special_tokens): feed(token_ids) -> str; finish() -> str   [B]
StopStringMatcher(stop: tuple[str, ...]): feed(text) -> tuple[str, bool]; finish() -> str          [B]

# managers/tokenizer_manager.py
DecodedLogprob(token: str, token_bytes: bytes, logprob: float, top: tuple[tuple[str, bytes, float], ...])
UsageCounts(prompt_tokens: int, completion_tokens: int, cached_tokens: int,
            drafted_tokens: int=0, accepted_tokens: int=0)                                     # CR-SPEC-3
PreparedRequest(engine_request: EngineRequest, stop_strings: tuple[str, ...], thinking: bool,
                parse_tools: bool, skip_special_tokens: bool)
GenerationEvent(content="", reasoning="", tool_calls=(), logprobs=(), finish_reason=None, usage=None)
class TokenizerManager:
    def __init__(self, engine: Engine, tokenizer: Tokenizer, spec: ModelSpec) -> None              [B]
    def prepare_chat(self, request_id: str, body: ChatCompletionRequest, arrival_time: float) -> PreparedRequest        [B]
    def prepare_completion(self, request_id: str, body: CompletionRequest, arrival_time: float) -> PreparedRequest  [B]
    def stream(self, prepared: PreparedRequest) -> AsyncIterator[GenerationEvent]                  [B]
```

Contract:

- `prepare_*` raises `ValueError` (which becomes a 400) for these cases: prompt over
  `max_model_len`, images on a family with `supports_images=False`, `top_logprobs` without
  `logprobs`, or a `tool_choice` naming an unknown tool. Nothing else in the API layer validates
  semantics.
- `stream` yields `GenerationEvent`s. The last one carries `finish_reason` and `usage`. A
  stop-string match aborts the engine request and finishes with `STOP_STRING`. The stop string
  itself is never emitted.
- Encoders and parsers are looked up by `ModelSpec.chat_encoder`, `.reasoning_parser` and
  `.tool_parser`, so `server/` never names a family.
- The router runs this pipeline once. Backends behind a router only see `/generate`.

## 6. Model registry: `superinfer/models/registry.py` (data implemented, owner E)

```python
class ModelFamily(StrEnum):   DEEPSEEK_V4_1, GLM_5_3, KIMI_K3
class AttentionKind(StrEnum): SPARSE_MLA_SWA, KDA_SPARSE_MLA, KDA_MLA_ATTNRES
class StateKind(StrEnum):     SWA_WINDOW, RECURRENT
ModelSpec(family, default_repo, hf_architectures: tuple[str, ...], engine_architecture: str|None,
          attention, state, max_context: int|None, total_params_b: float|None,
          active_params_b: float|None, prefix_tail_margin: int, chat_encoder: str,
          reasoning_parser: str|None, tool_parser: str|None, supports_images: bool)
def spec_for(family: ModelFamily) -> ModelSpec            # implemented
def resolve_family(hf_config: dict) -> ModelSpec          [E]
```

`engine_architecture` names the class resolved by DeepInfer's worker-local model registry.
Owner D-2 allows ports in `superinfer/models/ports/`, imported at runtime only by the engine
worker. `ports.worker.register_models(runtime_factory)` extends that registry in memory; it
never changes files under `deepinfer/`. The deepinfer-import allowlist includes that directory,
while the ban on module-level heavy imports remains (see `docs/CHANGE-REQUESTS.md`). CPU tests
may inspect the pure topology plans without loading a GPU stack. The runtime factory must own
the family checkpoint, kernels, metadata and cache integration; topology alone is not serving.
It is `None` for GLM-5.3 and Kimi-K3 until their ports run (decision D-2). `DeepInferEngine.start`
must fail fast with a `ValueError` when it is `None`.

## 7. Balancing and prefix index: `superinfer/balance/`, `superinfer/cache/` (group D)

```python
# balance/policy.py: pure functions of (request, load snapshot)
RankLoad(dp_rank: int, num_running: int, num_waiting_tokens: int, kv_tokens: int)
InstanceLoad(url: str, load: EngineLoad)
class DPRankPolicy(Protocol):   def choose(self, request: EngineRequest, ranks: Sequence[RankLoad]) -> int
class InstancePolicy(Protocol): def choose(self, request: EngineRequest, instances: Sequence[InstanceLoad]) -> str
RoundRobinRankPolicy() / PrefillQuotaRankPolicy() / DecodeBalanceRankPolicy(short_request_tokens: int)   [D]
LeastLoadedInstancePolicy()                                                                              [D]

# cache/prefix_index.py: one instance per DP rank, owned by the worker (group C calls it)
PrefixHit(num_tokens: int, block_ids: tuple[int, ...], state_slot: int | None)
def chain_hashes(token_ids: tuple[int, ...], block_size: int) -> list[int]                         [D]
class PrefixIndex:
    def __init__(self, block_size: int, state_kind: StateKind, tail_margin: int, capacity_blocks: int)   [D]
    def lookup(self, token_ids: tuple[int, ...]) -> PrefixHit       # pins until release()
    def release(self, hit: PrefixHit) -> None
    def insert(self, token_ids: tuple[int, ...], block_ids: tuple[int, ...], checkpoints: dict[int, int]) -> None
    def evict(self, num_blocks: int) -> tuple[list[int], list[int]]   # (blocks, state slots) freed
    def clear(self) -> tuple[list[int], list[int]]
    num_cached_blocks: int (property)
```

`PrefixIndex` is pure Python bookkeeping. It owns no device memory. Group C wires its results into
DeepInfer's block manager (`fork_seq`/`pin_blocks` in `csrc/engine/scheduler.hpp` and
`block_manager.hpp`) without editing DeepInfer. The pin/retain gap is decision D-11.

## 8. Router: `superinfer/router/` (group D)

```python
BackendPools(unified=(), prefill=(), decode=())
    def validate(self) -> None            # unified XOR (prefill and decode)   [D]
class RouterEngine:                       # implements Engine; role ROUTER
    def __init__(self, pools: BackendPools, prefill_policy: InstancePolicy,
                 decode_policy: InstancePolicy, poll_interval_s: float, *,
                 pd_room_timeout_s=30.0, pd_cleanup_timeout_s=1.0) -> None         [D]
    backends: Sequence[str] (property)
class InstanceClient:                     # native routes only
    def __init__(self, base_url: str, timeout_s: float) -> None                   [D]
    base_url: str (property)
    async def server_info(self) -> tuple[EngineInfo, EngineLoad]
    async def healthy(self) -> bool
    def generate(self, request: EngineRequest) -> AsyncIterator[TokenDelta]       # POST /generate, SSE
    async def abort(self, request_id: str) -> bool                                # False on 404
    async def flush_cache(self) -> int
    async def close(self) -> None
```

## 9. PD disaggregation: `superinfer/disagg/` (group F)

```python
# transfer.py
class KVTransferKind(StrEnum): LOOPBACK, MOONCAKE, NIXL
KVLayout(block_bytes: int, num_blocks: int, state_bytes: int, num_state_slots: int, base_ptrs: tuple[int, ...], fingerprint: str="")
KVExport(room: int, request_id: str, block_ids: tuple[int, ...], state_slot: int|None, num_tokens: int, first_token_id: int, fingerprint: str="")
KVImport(room: int, request_id: str, block_ids: tuple[int, ...], state_slot: int|None)
class TransferState(StrEnum): PENDING, DONE, FAILED
class KVTransferBackend(Protocol):
    endpoint: str (property)
    def register(self, layout: KVLayout) -> None
    def publish(self, export: KVExport) -> None                    # prefill side, non-blocking
    def pull(self, peer_endpoint: str, target: KVImport) -> None   # decode side, non-blocking
    def poll(self, room: int) -> TransferState
    def release(self, room: int) -> None
LoopbackTransfer(*, room_timeout_s=30.0, lease_s=None)               [F]  (same-process host backend)
def make_kv_transfer(kind: KVTransferKind, bind_host: str, *,
                     room_timeout_s=30.0, lease_s=None) -> KVTransferBackend     [F]

# orchestrate.py
def mint_room() -> int                                                                     [F]
def run_pd(request: EngineRequest, prefill: InstanceClient, decode: InstanceClient, *,
           room_timeout_s=30.0, cleanup_timeout_s=1.0) -> AsyncIterator[TokenDelta]   [F]
```

Split of PD work: F owns the backends and `run_pd`. C owns the role subclass from
`engine_class_for_role`, which converts DeepInfer `Sequence` objects into `KVExport`/`KVImport` and
calls the backend. Backends never import deepinfer.

PD-CR1 is the approved fingerprint extension: callers supply a stable model id, KV dtype,
block-byte size and format version (for example `v1:stub-model:fp16:128`). Empty layout/export
fingerprints cannot transfer; descriptor and both layouts must agree before any bytes move.
Native role scaffolding may still construct an unversioned descriptor, but cannot publish it.
No native model/format identity is guessed while C-2 is unresolved.

Loopback and router rooms default to a 30-second deadline (`ServerArgs.pd_room_timeout_s`).
Loopback leases use `ServerArgs.pd_lease_s`, which defaults to the room deadline; no renewal is implemented.
The router bounds cleanup separately (`ServerArgs.pd_cleanup_timeout_s`, default 1 second).
All values must be positive and finite. Poll/registry operations drive expiry and reclamation;
there is no background scavenger. Released rooms retain a bounded internal tombstone, with
`PD_ROOM_RELEASED` in a local/completed-peer KeyError and FAILED propagated to an interrupted peer. Failed
rooms log a stable `PD_*` error code; the frozen poll result remains TransferState.FAILED.

The decode instance owns the stream. The prefill instance's single token comes back as
`KVExport.first_token_id`, and the decode instance emits it as its first delta. The router does
not stitch two streams together.

## 10. MPK and kernels: `superinfer/engine/mpk.py`, `superinfer/kernels/` (group G)

```python
MPKEngineConfig(model_path: str, served_model_name: str, model_family: str, max_model_len: int,
                max_batch_size=1, device=0, kernel_cache_dir="/tmp/superinfer/mpk")
class MPKEngine:   # implements Engine; UNIFIED only; flush_cache() returns 0
    def __init__(self, config: MPKEngineConfig) -> None                            [G]

class ProbeStatus(StrEnum): OK, UNSUPPORTED_ARCH, NOT_BUILT, NO_DEVICE
KernelProbe(model_family: str, kernel: str, status: ProbeStatus,
            device_capability: tuple[int, int] | None, detail: str)
def probe() -> list[KernelProbe]     # one per docs/kernels.md row                [G]
def main() -> None                   # python -m superinfer.kernels.probe; JSON lines   [G]
```

`KernelProbe.kernel` is the `Probe key` column of `docs/kernels.md`. The two must list the same
rows (task T-G1).
