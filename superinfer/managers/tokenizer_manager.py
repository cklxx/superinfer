"""TokenizerManager: the text side of a request, between the HTTP routes and the `Engine`.

Same role as SGLang's `TokenizerManager` (python/sglang/srt/managers/tokenizer_manager.py), minus the
scheduler IPC: it talks to whatever `Engine` it was given, in-process. Per request it

    1. encodes chat messages (ChatEncoder) or a raw prompt into input ids,
    2. builds the `EngineRequest` (sampling, stop tokens, structured output, images, disagg),
    3. consumes the `TokenDelta` stream and turns it into `GenerationEvent`s: detokenized text,
       stop-string handling (aborting the engine request on a match), reasoning / tool-call splits,
       logprob decoding and usage.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass

from superinfer.engine.base import Engine
from superinfer.engine.types import EngineRequest, FinishReason
from superinfer.models.parsers import ToolCallFragment
from superinfer.models.registry import ModelSpec
from superinfer.models.tokenizer import Tokenizer
from superinfer.server.protocol import ChatCompletionRequest, CompletionRequest


@dataclass(frozen=True, slots=True)
class DecodedLogprob:
    token: str
    token_bytes: bytes
    logprob: float
    top: tuple[tuple[str, bytes, float], ...]  # (token, bytes, logprob) alternatives


@dataclass(frozen=True, slots=True)
class UsageCounts:
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int


@dataclass(frozen=True, slots=True)
class PreparedRequest:
    """An `EngineRequest` plus everything the output pipeline needs that the engine does not."""

    engine_request: EngineRequest
    stop_strings: tuple[str, ...]
    thinking: bool  # run the family's reasoning parser
    parse_tools: bool  # run the family's tool-call parser
    skip_special_tokens: bool


@dataclass(frozen=True, slots=True)
class GenerationEvent:
    content: str = ""
    reasoning: str = ""
    tool_calls: tuple[ToolCallFragment, ...] = ()
    logprobs: tuple[DecodedLogprob, ...] = ()
    finish_reason: FinishReason | None = None
    usage: UsageCounts | None = None  # set on the event carrying finish_reason


class TokenizerManager:
    def __init__(self, engine: Engine, tokenizer: Tokenizer, spec: ModelSpec) -> None:
        raise NotImplementedError("group B")

    def prepare_chat(self, request_id: str, body: ChatCompletionRequest, arrival_time: float) -> PreparedRequest:
        """Raises ValueError (-> HTTP 400) for prompts over max_model_len, images on text-only families,
        top_logprobs without logprobs, or an unresolvable tool_choice."""
        raise NotImplementedError("group B")

    def prepare_completion(self, request_id: str, body: CompletionRequest, arrival_time: float) -> PreparedRequest:
        raise NotImplementedError("group B")

    def stream(self, prepared: PreparedRequest) -> AsyncIterator[GenerationEvent]:
        """Drive `engine.generate`. Closing this iterator aborts the engine request."""
        raise NotImplementedError("group B")
