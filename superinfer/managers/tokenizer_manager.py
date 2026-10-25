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
import json
from dataclasses import dataclass

from superinfer.engine.base import Engine
from superinfer.engine.types import (
    DisaggSpec, EngineRequest, FinishReason, SamplingSpec, StructuredOutputKind, StructuredOutputSpec,
)
from superinfer.managers.detokenizer import IncrementalDetokenizer, StopStringMatcher
from superinfer.models.chat import CHAT_ENCODERS
from superinfer.models.parsers import REASONING_PARSERS, TOOL_PARSERS, ReasoningSplit, ToolCallFragment, ToolSplit
from superinfer.models.registry import ModelSpec
from superinfer.models.tokenizer import Tokenizer
from superinfer.server.protocol import ChatCompletionRequest, CompletionRequest, speculation_spec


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
    drafted_tokens: int = 0  # summed TokenDelta.drafted_tokens
    accepted_tokens: int = 0  # summed TokenDelta.accepted_tokens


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


class _ChatRequest(PreparedRequest):
    """Internal request kind without adding fields to the frozen PreparedRequest seam."""
    __slots__ = ()


def _structured(format) -> StructuredOutputSpec | None:
    if format is None or format.type == "text":
        return None
    if format.type == "json_object":
        return StructuredOutputSpec(StructuredOutputKind.JSON_SCHEMA, '{"type":"object"}')
    if format.type == "json_schema":
        return StructuredOutputSpec(StructuredOutputKind.JSON_SCHEMA, json.dumps(format.json_schema.schema_, ensure_ascii=False))
    if format.type == "regex":
        return StructuredOutputSpec(StructuredOutputKind.REGEX, format.regex)
    return StructuredOutputSpec(StructuredOutputKind.EBNF, format.ebnf)


def _stops(stop) -> tuple[str, ...]:
    return (stop,) if isinstance(stop, str) else tuple(stop or ())


def _disagg(body) -> DisaggSpec | None:
    value = body.disaggregation
    return DisaggSpec(value.room, value.prefill_endpoint) if value else None


class TokenizerManager:
    def __init__(self, engine: Engine, tokenizer: Tokenizer, spec: ModelSpec) -> None:
        self._engine = engine
        self._tokenizer = tokenizer
        self._spec = spec
        self._encoder = CHAT_ENCODERS[spec.chat_encoder](tokenizer)

    def _validate_length(self, ids: tuple[int, ...]) -> None:
        if len(ids) >= self._engine.info.max_model_len:
            raise ValueError("prompt length must be less than max_model_len")

    def prepare_chat(self, request_id: str, body: ChatCompletionRequest, arrival_time: float) -> PreparedRequest:
        """Validate semantic inputs and encode one chat without contacting the engine."""
        if body.top_logprobs is not None and not body.logprobs:
            raise ValueError("top_logprobs requires logprobs=true")
        if not self._spec.supports_images and any(
            isinstance(m.content, list) and any(p.type == "image_url" for p in m.content)
            for m in body.messages
        ):
            raise ValueError("images are not supported by this model family")
        prompt = self._encoder.encode(body.messages, body.tools, body.tool_choice, body.reasoning_effort)
        self._validate_length(prompt.input_ids)
        sampling = SamplingSpec(
            max_new_tokens=body.max_completion_tokens or (self._engine.info.max_model_len - len(prompt.input_ids)),
            temperature=body.temperature, top_p=body.top_p, top_k=body.top_k, seed=body.seed,
            stop_token_ids=self._tokenizer.eos_token_ids, return_logprobs=body.logprobs,
            top_logprobs=body.top_logprobs or 0, structured_output=_structured(body.response_format),
        )
        request = EngineRequest(request_id, prompt.input_ids, sampling, prompt.images, _disagg(body), arrival_time,
                                speculation_spec(body.speculation))
        # Keep control tokens visible to the parsers, even when HF marks them special.
        return _ChatRequest(request, _stops(body.stop), prompt.thinking,
                            bool(body.tools) and body.tool_choice != "none", False)

    def prepare_completion(self, request_id: str, body: CompletionRequest, arrival_time: float) -> PreparedRequest:
        ids = tuple(self._tokenizer.encode(body.prompt, add_special_tokens=True)) if isinstance(body.prompt, str) else tuple(body.prompt)
        # Tokenizers without BOS (including the byte stub) may encode the
        # valid empty string as no tokens. Seed it with EOS as a start token;
        # the engine contract requires a sequence it can prefill/replay.
        if not ids:
            ids = self._tokenizer.eos_token_ids[:1]
        self._validate_length(ids)
        sampling = SamplingSpec(
            max_new_tokens=body.max_tokens, temperature=body.temperature, top_p=body.top_p,
            top_k=body.top_k, seed=body.seed, stop_token_ids=self._tokenizer.eos_token_ids,
            return_logprobs=body.logprobs is not None, top_logprobs=body.logprobs or 0,
            structured_output=_structured(body.response_format),
        )
        request = EngineRequest(request_id, ids, sampling, disagg=_disagg(body), arrival_time=arrival_time,
                                speculation=speculation_spec(body.speculation))
        return PreparedRequest(request, _stops(body.stop), False, False, True)

    def stream(self, prepared: PreparedRequest) -> AsyncIterator[GenerationEvent]:
        """Drive generation; close or cancellation aborts and closes the engine iterator.

        Stop IDs are enforced here as well as being sent to the engine (D-8).
        Engines that only honor EOS can decode one extra token before abort reaches
        them; speculative bundles can already contain several generated tokens.
        Usage counts every token in each received bundle, including stop tokens, but never more
        than `max_new_tokens`: a bundle that would cross the budget is cut and finishes `LENGTH`.
        """
        return self._stream(prepared)

    def _logprob(self, token_id: int, value: float, top) -> DecodedLogprob:
        return DecodedLogprob(
            self._tokenizer.decode([token_id], skip_special_tokens=False),
            self._tokenizer.token_to_bytes(token_id), value,
            tuple((self._tokenizer.decode([t.token_id], skip_special_tokens=False),
                   self._tokenizer.token_to_bytes(t.token_id), t.logprob) for t in top),
        )

    async def _stream(self, prepared: PreparedRequest) -> AsyncIterator[GenerationEvent]:
        request = prepared.engine_request
        detok = IncrementalDetokenizer(self._tokenizer, prepared.skip_special_tokens)
        matcher = StopStringMatcher(prepared.stop_strings)
        is_chat = isinstance(prepared, _ChatRequest) or prepared.thinking or prepared.parse_tools
        reasoning = (REASONING_PARSERS[self._spec.reasoning_parser](prepared.thinking)
                     if is_chat and self._spec.reasoning_parser else None)
        tools = TOOL_PARSERS[self._spec.tool_parser]() if prepared.parse_tools and self._spec.tool_parser else None

        def parse(text: str) -> GenerationEvent:
            split = reasoning.feed(text) if reasoning else ReasoningSplit("", text)
            tool_split = tools.feed(split.content) if tools else ToolSplit(split.content, ())
            return GenerationEvent(content=tool_split.content, reasoning=split.reasoning, tool_calls=tool_split.calls)

        def nonempty(event: GenerationEvent) -> bool:
            return bool(event.content or event.reasoning or event.tool_calls or event.logprobs)

        completion_tokens, cached_tokens, drafted, accepted = 0, 0, 0, 0
        budget = request.sampling.max_new_tokens
        prompt_tokens = len(request.input_ids)
        source = self._engine.generate(request)
        ended, aborted = False, False
        reason = None
        try:
            first = True
            async for delta in source:
                if first:
                    prompt_tokens = delta.prompt_tokens or prompt_tokens
                    cached_tokens = delta.cached_tokens
                    first = False
                drafted += delta.drafted_tokens
                accepted += delta.accepted_tokens
                token_ids = delta.token_ids[:budget - completion_tokens]
                completion_tokens += len(token_ids)
                for index, token in enumerate(token_ids):
                    if token in request.sampling.stop_token_ids and not (
                        request.sampling.ignore_eos and token in self._tokenizer.eos_token_ids
                    ):
                        reason = FinishReason.STOP
                        break
                    text, matched = matcher.feed(detok.feed((token,)))
                    event = parse(text)
                    if delta.logprobs is not None:
                        top = delta.top_logprobs[index] if delta.top_logprobs is not None else ()
                        event = GenerationEvent(event.content, event.reasoning, event.tool_calls,
                                                (self._logprob(token, delta.logprobs[index], top),))
                    if nonempty(event):
                        yield event
                    if matched:
                        reason = FinishReason.STOP_STRING
                        break
                if reason is not None:
                    await self._engine.abort(request.request_id)
                    aborted = True
                    break
                if delta.finish_reason is not None:
                    reason = delta.finish_reason
                    break
                if completion_tokens == budget:
                    reason = FinishReason.LENGTH
                    await self._engine.abort(request.request_id)
                    aborted = True
                    break
            if reason is None:
                raise RuntimeError("engine stream ended without a finish reason")
            # Flush in pipeline order, so trailing partial markers and UTF-8 are
            # treated exactly like ordinary deltas. A stop found at UTF-8 flush
            # takes precedence over a natural engine finish.
            text, matched = matcher.feed(detok.finish())
            if matched:
                reason = FinishReason.STOP_STRING
                if not aborted:
                    await self._engine.abort(request.request_id)
                    aborted = True
            for text in (text, matcher.finish()):
                event = parse(text)
                if nonempty(event):
                    yield event
            if reasoning:
                split = reasoning.finish()
                tool_split = tools.feed(split.content) if tools else ToolSplit(split.content, ())
                event = GenerationEvent(tool_split.content, split.reasoning, tool_split.calls)
                if nonempty(event):
                    yield event
            if tools:
                split = tools.finish()
                if split.content or split.calls:
                    yield GenerationEvent(content=split.content, tool_calls=split.calls)
            ended = True
            yield GenerationEvent(finish_reason=reason,
                                  usage=UsageCounts(prompt_tokens, completion_tokens, cached_tokens, drafted, accepted))
        finally:
            try:
                if not ended and not aborted:
                    await self._engine.abort(request.request_id)
            finally:
                close = getattr(source, "aclose", None)
                if close:
                    await close()
