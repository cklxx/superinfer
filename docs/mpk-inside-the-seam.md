# MPK stays inside Engine

The frozen public boundary is `engine.base.Engine`: **seven methods plus `info`**.
`MPKEngine` implements that protocol; callers never select a different route or request schema.
Its concrete class/config names are hide debt in the freeze; retain their behavior behind Engine.
`_create_backend` builds the DeepSeek-V4.1 backend (`superinfer/engine/_mpk_v41.py`) on the owned Mirage runtime
(`superinfer/mpk/adapters/mirage/runtime`); any other family fails startup. The earlier qwen3-only backend was removed
in item 7 (`docs/reports/non-goal-removed.md`). CPU tests prove host lifecycle/streaming; no Mirage inference has run
on SM90 yet ([report](reports/mpk-vendor.md), [audit](reviews/mpk.md), [V4](verify/V4.md)).

| Engine member | Required behavior and permitted refusal |
| --- | --- |
| `info -> EngineInfo` | Neutral model/role facts, available before startup; current role is UNIFIED, block size is metadata rather than proof of an allocator. |
| `async start() -> None` | Build/load/warm the private backend; READY only on success. Refuse unavailable dependencies, unsupported architecture/model or an unimplementable lifecycle with an actionable error; never replay a fake. |
| `async shutdown() -> None` | Idempotent; end active requests, complete cleanup, then stop/free backend resources. |
| `generate(request: EngineRequest) -> AsyncIterator[TokenDelta]` | Submit full sampling spec; preserve first-delta usage, aligned probabilities and one last terminal reason. Refuse disagg, images, structured output, nonzero speculative drafts and unsupported sampling before device submission. Capacity exhaustion returns OUT_OF_RESOURCES. |
| `async abort(request_id: str) -> bool` | Unknown/finished IDs return false; live requests cancel and await safe cleanup. Cancelling a Python task alone is insufficient device cancellation. |
| `async flush_cache() -> int` | Return zero while nothing is retained, as today. Do not claim prefix reuse or introduce a second cache API. |
| `health() -> EngineHealth`; `load() -> EngineLoad` | Cheap cached snapshots. Current load counts host requests; zero KV counters do not establish measured device utilization. |

All members remain required: refuse unsupported **operations/configurations**, not the protocol's
abort/shutdown obligations. Keep failed startup if the backend cannot meet ownership/cleanup semantics.
The single private device boundary already exists; implement it rather than add a second one:

```python
@dataclass(frozen=True, slots=True)
class _Step:
    token_id: int
    eos: bool = False
    logprob: float | None = None
    top_logprobs: tuple[TopLogprob, ...] | None = None

class _DeviceBackend(Protocol):
    async def start(self) -> None: ...
    async def shutdown(self) -> None: ...
    async def submit(self, request: EngineRequest) -> None: ...
    async def step(self, request_id: str) -> _Step: ...
    async def release(self, request_id: str) -> None: ...

def _create_backend(config: MPKEngineConfig) -> _DeviceBackend: ...
```

These are the exact current signatures. `_create_backend` may construct a private implementation;
Mirage imports, tensors, compiled artifacts and integer device IDs stay behind it. Operations must
not block the event loop. `release` handles partial submission, shares cleanup with abort/shutdown,
and does not release/reuse a row or buffer while the device still owns it. The audited upstream
`abandon_request` defers reclamation until completion; it does not establish immediate cancellation.

Capability differences are **private immutable data**, consumed by launch/admission/backend
validation, not `if engine == "mpk"` in Surface. Keep existing `MPKEngineConfig.max_batch_size=1`
and `EngineInfo.role=UNIFIED`; launch currently fixes batch 1, though direct construction accepts
larger host admission limits. For a future compiled backend, its private build descriptor records
supported roles, batch limit, compiled temperature/top-p/top-k/seed policy, logprob support, images,
structured output and speculation support. Compare each requested sampling setting against that
descriptor before `submit`; reject differences instead of ignoring them. Host stop/budget handling
must also stop device ownership safely. This descriptor is proposed internal data, **not present
today**; the audit finds graph-wide sampling upstream, not working per-request sampling here.
`EngineInfo` has no general capability field: add neither a field nor a discovery method this round.
Keep validation inside the engine and existing error flow; any later public capability change must
satisfy the freeze's two-removals rule.

The minimal private descriptor is data of the following shape; `compiled_sampling` comes from
the actual compiled graph, never assumed defaults:

```python
{"max_batch_size": 1, "roles": ("unified",), "sampling_mode": "compiled",
 "sampling_values": compiled_sampling, "logprobs": False, "images": False,
 "structured_output": False, "speculation": False}
```

MPK must never **add a route**, **add a request field**, **call into Surface**, or **leak a Mirage
type into any boundary signature**. Validate adaptation with existing MPK contract tests first;
claim GPU support only after pinned-upstream, real-model numerical/lifecycle runs on the target
device. The missing `verify/V5.md` cannot supply that evidence.
