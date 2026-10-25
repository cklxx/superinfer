"""External HTTP contract. Mirrors docs/openapi.yaml field for field.

Request models forbid unknown fields: a misspelled or unsupported OpenAI parameter is a 400, never
silently ignored. Extensions to the OpenAI shapes are marked `# ext` and documented in docs/api.md.
"""

from __future__ import annotations

import base64
import binascii
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from superinfer.engine.types import (
    DisaggSpec, EngineRequest, FinishReason, SamplingSpec, SpeculationSpec, StructuredOutputKind,
    StructuredOutputSpec, TokenDelta,
)


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _Response(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------------------------
# Shared pieces
# ---------------------------------------------------------------------------------------------

ApiFinishReason = Literal["stop", "length", "tool_calls", "abort", "error"]


class ErrorBody(_Response):
    message: str
    type: Literal["invalid_request_error", "not_found_error", "server_error", "unavailable_error", "not_implemented_error"]
    code: str | None = None  # for not_implemented_error: the owning group tag, e.g. "group A"


class ErrorResponse(_Response):
    error: ErrorBody


class StreamOptions(_Request):
    include_usage: bool = False


class PromptTokensDetails(_Response):
    cached_tokens: int


class Usage(_Response):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    prompt_tokens_details: PromptTokensDetails


class DisaggregationParams(_Request):  # ext; set only by a superinfer router
    room: Annotated[int, Field(ge=0, lt=2**63)]
    prefill_endpoint: str


class SpeculationParams(_Request):  # ext; omitted: the engine's draft-and-verify policy
    draft_tokens: Annotated[int, Field(ge=0, le=16)]  # 0 disables speculation for this request


class SpeculationStats(_Response):  # ext; only on the chunk / response that carries finish_reason
    accepted_tokens: int
    drafted_tokens: int
    acceptance_rate: float | None  # accepted / drafted; null when nothing was drafted


def speculation_stats(drafted: int, accepted: int) -> SpeculationStats:
    return SpeculationStats(accepted_tokens=accepted, drafted_tokens=drafted,
                            acceptance_rate=accepted / drafted if drafted else None)


class JsonSchemaFormat(_Request):
    name: str
    schema_: Annotated[dict, Field(alias="schema")]
    strict: bool = True


class ResponseFormatText(_Request):
    type: Literal["text"]


class ResponseFormatJsonObject(_Request):
    type: Literal["json_object"]


class ResponseFormatJsonSchema(_Request):
    type: Literal["json_schema"]
    json_schema: JsonSchemaFormat


class ResponseFormatRegex(_Request):  # ext
    type: Literal["regex"]
    regex: str


class ResponseFormatEbnf(_Request):  # ext
    type: Literal["ebnf"]
    ebnf: str


ResponseFormat = Annotated[
    ResponseFormatText | ResponseFormatJsonObject | ResponseFormatJsonSchema | ResponseFormatRegex | ResponseFormatEbnf,
    Field(discriminator="type"),
]


class TopLogprobEntry(_Response):
    token: str
    logprob: float
    bytes: list[int] | None


class TokenLogprobEntry(_Response):
    token: str
    logprob: float
    bytes: list[int] | None
    top_logprobs: list[TopLogprobEntry]


class ChoiceLogprobs(_Response):
    content: list[TokenLogprobEntry]


# ---------------------------------------------------------------------------------------------
# POST /v1/chat/completions
# ---------------------------------------------------------------------------------------------


class TextPart(_Request):
    type: Literal["text"]
    text: str


class ImageUrl(_Request):
    url: str  # https://... or data:image/<fmt>;base64,...


class ImagePart(_Request):
    type: Literal["image_url"]
    image_url: ImageUrl


ContentPart = Annotated[TextPart | ImagePart, Field(discriminator="type")]


class FunctionCall(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    arguments: str  # JSON text, as produced by the model


class ToolCall(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    type: Literal["function"]
    function: FunctionCall


class SystemMessage(_Request):
    role: Literal["system"]
    content: str | list[TextPart]


class UserMessage(_Request):
    role: Literal["user"]
    content: str | list[ContentPart]


class AssistantMessage(_Request):
    role: Literal["assistant"]
    content: str | list[TextPart] | None = None
    reasoning_content: str | None = None  # ext; prior-turn thinking, fed back to the chat encoder
    tool_calls: list[ToolCall] | None = None


class ToolMessage(_Request):
    role: Literal["tool"]
    tool_call_id: str
    content: str | list[TextPart]


ChatMessage = Annotated[SystemMessage | UserMessage | AssistantMessage | ToolMessage, Field(discriminator="role")]


class FunctionDefinition(_Request):
    name: str
    description: str | None = None
    parameters: dict | None = None  # JSON schema
    strict: bool = False


class Tool(_Request):
    type: Literal["function"]
    function: FunctionDefinition


class NamedFunction(_Request):
    name: str


class NamedToolChoice(_Request):
    type: Literal["function"]
    function: NamedFunction


class ChatCompletionRequest(_Request):
    model: str
    messages: Annotated[list[ChatMessage], Field(min_length=1)]
    stream: bool = False
    stream_options: StreamOptions | None = None
    max_completion_tokens: Annotated[int, Field(ge=1)] | None = None  # None: up to max_model_len
    temperature: Annotated[float, Field(ge=0.0, le=2.0)] = 1.0
    top_p: Annotated[float, Field(gt=0.0, le=1.0)] = 1.0
    top_k: Annotated[int, Field(ge=-1)] = -1  # ext; -1 disables, 0 is rejected
    seed: Annotated[int, Field(ge=0, lt=2**64)] | None = None
    stop: str | Annotated[list[str], Field(max_length=16)] | None = None
    logprobs: bool = False
    top_logprobs: Annotated[int, Field(ge=0, le=20)] | None = None  # requires logprobs=true
    tools: list[Tool] | None = None
    tool_choice: Literal["none", "auto", "required"] | NamedToolChoice | None = None
    parallel_tool_calls: bool = True
    response_format: ResponseFormat | None = None
    reasoning_effort: Literal["none", "low", "medium", "high"] | None = None  # None: model family default
    disaggregation: DisaggregationParams | None = None  # ext
    speculation: SpeculationParams | None = None  # ext


class ChatMessageOut(_Response):
    role: Literal["assistant"]
    content: str | None
    reasoning_content: str | None = None  # ext
    tool_calls: list[ToolCall] | None = None


class ChatChoice(_Response):
    index: int
    message: ChatMessageOut
    finish_reason: ApiFinishReason
    logprobs: ChoiceLogprobs | None = None


class ChatCompletionResponse(_Response):
    id: str
    object: Literal["chat.completion"]
    created: int
    model: str
    choices: list[ChatChoice]
    usage: Usage
    speculation: SpeculationStats  # ext


class ToolCallDelta(_Response):
    index: int
    id: str | None = None
    type: Literal["function"] | None = None
    function: dict[str, str] | None = None  # {"name": ...} first, then {"arguments": <fragment>}


class ChatDelta(_Response):
    role: Literal["assistant"] | None = None
    content: str | None = None
    reasoning_content: str | None = None  # ext
    tool_calls: list[ToolCallDelta] | None = None


class ChatChunkChoice(_Response):
    index: int
    delta: ChatDelta
    finish_reason: ApiFinishReason | None = None
    logprobs: ChoiceLogprobs | None = None


class ChatCompletionChunk(_Response):
    id: str
    object: Literal["chat.completion.chunk"]
    created: int
    model: str
    choices: list[ChatChunkChoice]
    usage: Usage | None = None  # only on the final chunk, only when stream_options.include_usage
    speculation: SpeculationStats | None = None  # ext; only on the chunk that carries finish_reason


# ---------------------------------------------------------------------------------------------
# POST /v1/completions
# ---------------------------------------------------------------------------------------------


class CompletionRequest(_Request):
    model: str
    prompt: str | Annotated[list[Annotated[int, Field(ge=0)]], Field(min_length=1)]
    stream: bool = False
    stream_options: StreamOptions | None = None
    max_tokens: Annotated[int, Field(ge=1)] = 16
    temperature: Annotated[float, Field(ge=0.0, le=2.0)] = 1.0
    top_p: Annotated[float, Field(gt=0.0, le=1.0)] = 1.0
    top_k: Annotated[int, Field(ge=-1)] = -1  # ext
    seed: Annotated[int, Field(ge=0, lt=2**64)] | None = None
    stop: str | Annotated[list[str], Field(max_length=16)] | None = None
    logprobs: Annotated[int, Field(ge=0, le=5)] | None = None
    response_format: ResponseFormat | None = None  # ext
    disaggregation: DisaggregationParams | None = None  # ext
    speculation: SpeculationParams | None = None  # ext


class CompletionLogprobs(_Response):
    tokens: list[str]
    token_logprobs: list[float]
    top_logprobs: list[dict[str, float]] | None
    text_offset: list[int]


class CompletionChoice(_Response):
    index: int
    text: str
    finish_reason: ApiFinishReason | None
    logprobs: CompletionLogprobs | None = None


class CompletionResponse(_Response):
    id: str
    object: Literal["text_completion"]
    created: int
    model: str
    choices: list[CompletionChoice]
    usage: Usage | None = None  # always set on the non-streaming response
    speculation: SpeculationStats | None = None  # ext; set on the non-streaming response and the finish chunk


# ---------------------------------------------------------------------------------------------
# POST /generate  (native, token-in / token-out)
# ---------------------------------------------------------------------------------------------


class StructuredOutput(_Request):
    kind: Literal["json", "regex", "ebnf"]
    schema_: Annotated[str, Field(alias="schema")]


class NativeSampling(_Request):
    max_new_tokens: Annotated[int, Field(ge=1)]
    temperature: Annotated[float, Field(ge=0.0)] = 1.0
    top_p: Annotated[float, Field(gt=0.0, le=1.0)] = 1.0
    top_k: Annotated[int, Field(ge=-1)] = -1
    ignore_eos: bool = False
    seed: Annotated[int, Field(ge=0, lt=2**64)] | None = None
    stop_token_ids: list[Annotated[int, Field(ge=0)]] = []
    return_logprobs: bool = False
    top_logprobs: Annotated[int, Field(ge=0, le=1000)] = 0
    structured_output: StructuredOutput | None = None


class GenerateRequest(_Request):
    input_ids: Annotated[list[Annotated[int, Field(ge=0)]], Field(min_length=1)]
    images: list[str] = []  # base64-encoded image files, consumed in prompt order by image placeholder tokens
    sampling: NativeSampling
    stream: bool = False
    disaggregation: DisaggregationParams | None = None
    speculation: SpeculationParams | None = None


class NativeUsage(_Response):
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int


class NativeTopLogprob(_Response):
    token_id: int
    logprob: float


NativeFinishReason = Literal[
    "stop",
    "length",
    "abort",
    "prompt_too_long",
    "out_of_resources",
    "grammar_error",
    "vision_error",
    "stop_string",
    "client_abort",
]


class GenerateResponse(_Response):
    request_id: str
    output_ids: list[int]
    logprobs: list[float] | None = None
    top_logprobs: list[list[NativeTopLogprob]] | None = None
    finish_reason: NativeFinishReason
    usage: NativeUsage
    speculation: SpeculationStats


class GenerateChunk(_Response):
    request_id: str
    token_ids: list[int]
    logprobs: list[float] | None = None
    top_logprobs: list[list[NativeTopLogprob]] | None = None
    finish_reason: NativeFinishReason | None = None
    usage: NativeUsage | None = None  # only on the chunk that carries finish_reason
    speculation: SpeculationStats | None = None  # only on the chunk that carries finish_reason


# ---------------------------------------------------------------------------------------------
# Commands and info
# ---------------------------------------------------------------------------------------------


class AbortResponse(_Response):
    request_id: str
    aborted: Literal[True]


class FlushCacheResponse(_Response):
    freed_blocks: int


class HealthResponse(_Response):
    status: Literal["starting", "ready", "draining", "failed"]
    detail: str = ""


class ModelCard(_Response):
    id: str
    object: Literal["model"]
    created: int
    owned_by: Literal["superinfer"]
    max_model_len: int  # ext


class ModelList(_Response):
    object: Literal["list"]
    data: list[ModelCard]


class ParallelInfo(_Response):
    data_parallel_size: int
    expert_parallel_size: int
    context_parallel_size: int
    num_nodes: int


class LoadInfo(_Response):
    num_running: int
    num_waiting: int
    kv_blocks_used: int
    kv_blocks_total: int
    per_dp_rank_running: list[int]


class ServerInfo(_Response):
    version: str
    engine: Literal["stub", "deepinfer", "mpk", "router"]
    role: Literal["unified", "prefill", "decode", "router"]
    model_id: str
    model_family: str
    max_model_len: int
    block_size: int
    parallel: ParallelInfo
    kv_transfer_endpoint: str | None
    disagg: bool  # deployable cross-process PD; false until a native KV transport exists
    disagg_reason: str  # why disagg is false
    load: LoadInfo


# ---------------------------------------------------------------------------------------------
# Conversions (owned by group A)
# ---------------------------------------------------------------------------------------------


def native_to_engine_request(request_id: str, body: GenerateRequest, arrival_time: float) -> EngineRequest:
    """Validate images (base64 decode) and build the engine request. Raises ValueError on bad input."""
    try:
        images = tuple(base64.b64decode(image, validate=True) for image in body.images)
    except (ValueError, binascii.Error) as exc:
        raise ValueError("images must contain valid base64") from exc
    disagg = body.disaggregation
    return EngineRequest(
        request_id=request_id, input_ids=tuple(body.input_ids),
        sampling=native_sampling_to_spec(body.sampling), images=images,
        disagg=DisaggSpec(disagg.room, disagg.prefill_endpoint) if disagg is not None else None,
        arrival_time=arrival_time, speculation=speculation_spec(body.speculation),
    )


def speculation_spec(params: SpeculationParams | None) -> SpeculationSpec | None:
    return SpeculationSpec(params.draft_tokens) if params is not None else None


def native_sampling_to_spec(sampling: NativeSampling) -> SamplingSpec:
    if sampling.top_k == 0:
        raise ValueError("top_k must be -1 or positive")
    if sampling.top_logprobs and not sampling.return_logprobs:
        raise ValueError("top_logprobs requires return_logprobs")
    structured = sampling.structured_output
    return SamplingSpec(
        max_new_tokens=sampling.max_new_tokens, temperature=sampling.temperature,
        top_p=sampling.top_p, top_k=sampling.top_k, ignore_eos=sampling.ignore_eos,
        top_logprobs=sampling.top_logprobs, return_logprobs=sampling.return_logprobs,
        seed=sampling.seed, stop_token_ids=tuple(sampling.stop_token_ids),
        structured_output=StructuredOutputSpec(StructuredOutputKind(structured.kind), structured.schema_)
        if structured is not None else None,
    )


def api_finish_reason(reason: FinishReason, has_tool_calls: bool) -> ApiFinishReason:
    """stop/stop_string -> "stop" (or "tool_calls" when the parser emitted calls); length/prompt_too_long
    -> "length"; abort/client_abort/out_of_resources -> "abort"; grammar_error/vision_error -> "error"."""
    if reason in (FinishReason.STOP, FinishReason.STOP_STRING):
        return "tool_calls" if has_tool_calls else "stop"
    if reason in (FinishReason.LENGTH, FinishReason.PROMPT_TOO_LONG):
        return "length"
    if reason in (FinishReason.ABORT, FinishReason.CLIENT_ABORT, FinishReason.OUT_OF_RESOURCES):
        return "abort"
    if reason in (FinishReason.GRAMMAR_ERROR, FinishReason.VISION_ERROR):
        return "error"
    raise ValueError(f"unknown finish reason {reason!r}")


def delta_to_generate_chunk(delta: TokenDelta, completion_tokens: int) -> GenerateChunk:
    """`delta`'s usage and draft counters are the request's running totals; they are reported only
    when it finishes, so non-terminal chunks keep their shape."""
    extra = {"speculation": speculation_stats(delta.drafted_tokens, delta.accepted_tokens)} if delta.finished else {}
    return GenerateChunk(
        request_id=delta.request_id, token_ids=list(delta.token_ids),
        logprobs=list(delta.logprobs) if delta.logprobs is not None else None,
        top_logprobs=[[NativeTopLogprob(token_id=p.token_id, logprob=p.logprob) for p in row]
                      for row in delta.top_logprobs] if delta.top_logprobs is not None else None,
        finish_reason=delta.finish_reason.value if delta.finished else None,
        usage=NativeUsage(prompt_tokens=delta.prompt_tokens, completion_tokens=completion_tokens,
                          cached_tokens=delta.cached_tokens) if delta.finished else None,
        **extra,
    )
