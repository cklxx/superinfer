"""Types that cross the engine boundary.

Every engine implementation (stub, DeepInfer, MPK, router) consumes `EngineRequest` and produces
`TokenDelta`. All types are plain frozen dataclasses so they pickle over ZMQ without a schema layer.
Text never crosses this boundary: tokenization and detokenization happen in the server layer.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field


class EngineRole(enum.StrEnum):
    """What an engine instance does. Maps 1:1 onto `deepinfer.engine.engine_type.EngineType`."""

    UNIFIED = "unified"  # EngineType.NORMAL: prefill and decode in one instance
    PREFILL = "prefill"  # EngineType.PROMPT: prefill only, ships KV to a decode instance
    DECODE = "decode"  # EngineType.COMPLETION: decode only, receives KV from a prefill instance
    ROUTER = "router"  # no model; routes to UNIFIED / PREFILL+DECODE instances over HTTP


class FinishReason(enum.StrEnum):
    """Why a request stopped. Engine-neutral; `deepinfer_adapter.to_finish_reason` maps DeepInfer's
    `get_finished_reason` strings (csrc/engine/sequence.hpp) onto these. `STOP_STRING` and
    `CLIENT_ABORT` are produced by the server layer itself."""

    STOP = "stop"
    LENGTH = "length"
    ABORT = "abort"
    PROMPT_TOO_LONG = "prompt_too_long"  # DeepInfer: "prompt_length_exceeded"
    OUT_OF_RESOURCES = "out_of_resources"  # DeepInfer: "insufficient_system_resource"
    GRAMMAR_ERROR = "grammar_error"  # DeepInfer: "xgrammar runtime errors or timeout"
    VISION_ERROR = "vision_error"  # DeepInfer: "ve_error"
    STOP_STRING = "stop_string"
    CLIENT_ABORT = "client_abort"


class StructuredOutputKind(enum.StrEnum):
    """Grammar kinds accepted by `deepinfer.structure_output.compiler.dispatch_and_compile`."""

    JSON_SCHEMA = "json"
    REGEX = "regex"
    EBNF = "ebnf"


@dataclass(frozen=True, slots=True)
class StructuredOutputSpec:
    kind: StructuredOutputKind
    schema: str  # JSON schema text, regex, or EBNF grammar


@dataclass(frozen=True, slots=True)
class SamplingSpec:
    """Engine-neutral sampling parameters. Validated by the server layer before construction."""

    max_new_tokens: int
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1  # -1 disables top-k
    ignore_eos: bool = False
    top_logprobs: int = 0  # 0 returns no per-position alternatives
    return_logprobs: bool = False
    seed: int | None = None  # uint64; None lets the engine draw one
    stop_token_ids: tuple[int, ...] = ()
    structured_output: StructuredOutputSpec | None = None


@dataclass(frozen=True, slots=True)
class DisaggSpec:
    """Pairs one prefill and one decode execution of the same request.

    The router mints `room` and sends the same value to both instances. The prefill side publishes
    KV under `room`; the decode side pulls it from `prefill_endpoint`.
    """

    room: int
    prefill_endpoint: str  # KV transfer endpoint advertised by the prefill instance's EngineInfo


@dataclass(frozen=True, slots=True)
class SpeculationSpec:
    """Request-scoped draft-and-verify policy. Verification is lossless: it changes latency, never tokens."""

    draft_tokens: int  # draft positions proposed per decode step; 0 disables speculation


@dataclass(frozen=True, slots=True)
class EngineRequest:
    request_id: str
    input_ids: tuple[int, ...]
    sampling: SamplingSpec
    images: tuple[bytes, ...] = ()  # raw encoded image bytes; the engine expands image tokens
    disagg: DisaggSpec | None = None
    arrival_time: float = 0.0  # time.perf_counter() at the HTTP frontend
    speculation: SpeculationSpec | None = None  # None: the engine's own policy


@dataclass(frozen=True, slots=True)
class TopLogprob:
    token_id: int
    logprob: float


@dataclass(frozen=True, slots=True)
class TokenDelta:
    """Tokens produced for one request since the previous delta. The last delta has `finish_reason` set."""

    request_id: str
    token_ids: tuple[int, ...]
    logprobs: tuple[float, ...] | None = None  # aligned with token_ids when return_logprobs is set
    top_logprobs: tuple[tuple[TopLogprob, ...], ...] | None = None  # aligned with token_ids
    finish_reason: FinishReason | None = None
    prompt_tokens: int = 0  # set on the first delta
    cached_tokens: int = 0  # prompt tokens served from the prefix cache; set on the first delta
    drafted_tokens: int = 0  # draft positions verified in the step(s) this delta covers
    accepted_tokens: int = 0  # of those, how many the target model accepted

    @property
    def finished(self) -> bool:
        return self.finish_reason is not None


@dataclass(frozen=True, slots=True)
class ParallelLayout:
    """DeepInfer's parallel axes. There is no tensor parallelism (see docs/server-architecture.md)."""

    data_parallel_size: int = 1
    expert_parallel_size: int = 1
    context_parallel_size: int = 1
    num_nodes: int = 1


@dataclass(frozen=True, slots=True)
class EngineInfo:
    """Static facts about a running engine instance, served by GET /server_info."""

    engine: str  # implementation name: "stub" | "deepinfer" | "mpk" | "router"
    role: EngineRole
    model_id: str  # served model name, the `id` in GET /v1/models
    model_family: str  # superinfer.models.registry.ModelFamily value
    max_model_len: int
    block_size: int  # tokens per KV block (prefix-cache granularity)
    parallel: ParallelLayout = field(default_factory=ParallelLayout)
    kv_transfer_endpoint: str | None = None  # set on PREFILL instances


@dataclass(frozen=True, slots=True)
class EngineLoad:
    """Instantaneous load, cheap to compute, polled by routers."""

    num_running: int
    num_waiting: int
    kv_blocks_used: int
    kv_blocks_total: int
    per_dp_rank_running: tuple[int, ...] = ()


class HealthStatus(enum.StrEnum):
    STARTING = "starting"  # process up, engine still loading weights / warming up
    READY = "ready"
    DRAINING = "draining"  # shutting down, refuses new requests
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class EngineHealth:
    status: HealthStatus
    detail: str = ""
