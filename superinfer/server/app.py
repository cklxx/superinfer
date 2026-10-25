"""The HTTP app: eight routes over one `Engine` (see docs/api.md for the contract)."""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace

import anyio
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.openapi.utils import get_openapi
from fastapi.responses import JSONResponse, Response, StreamingResponse

from superinfer import __version__
from superinfer.engine.base import Engine
from superinfer.engine.types import EngineRole, FinishReason, HealthStatus
from superinfer.managers.tokenizer_manager import TokenizerManager
from superinfer.models.registry import ModelSpec
from superinfer.models.tokenizer import Tokenizer
from superinfer.observability import ObservedEngine, RequestObservation, current_request, emit, instance_id
from superinfer.server.protocol import (
    AbortResponse,
    ChatCompletionRequest,
    ChatChoice,
    ChatChunkChoice,
    ChatCompletionChunk,
    ChatCompletionResponse,
    ChatDelta,
    ChatMessageOut,
    ChoiceLogprobs,
    CompletionChoice,
    CompletionLogprobs,
    CompletionRequest,
    CompletionResponse,
    ErrorBody,
    ErrorResponse,
    FlushCacheResponse,
    FunctionCall,
    GenerateChunk,
    GenerateRequest,
    GenerateResponse,
    HealthResponse,
    LoadInfo,
    ModelCard,
    ModelList,
    ParallelInfo,
    PromptTokensDetails,
    ServerInfo,
    TokenLogprobEntry,
    ToolCall,
    ToolCallDelta,
    TopLogprobEntry,
    Usage,
    api_finish_reason,
    delta_to_generate_chunk,
    native_to_engine_request,
    speculation_stats,
)

REQUEST_ID_HEADER = "X-Request-Id"


class _APIError(Exception):
    def __init__(self, status: int, kind: str, message: str):
        self.status, self.kind, self.message = status, kind, message


class _StreamResponse(StreamingResponse):
    """Also close a primed producer when the client leaves before the first write."""

    def __init__(self, content, producer):
        super().__init__(content, media_type="text/event-stream", headers={"Cache-Control": "no-cache"})
        self.producer = producer

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                try:
                    await self.body_iterator.aclose()
                finally:
                    await self.producer.aclose()


def _event(body) -> str:
    return f"data: {body.model_dump_json(exclude_unset=True)}\n\n"


def _cut(delta, n, reason):
    return replace(
        delta, token_ids=delta.token_ids[:n],
        logprobs=delta.logprobs[:n] if delta.logprobs is not None else None,
        top_logprobs=delta.top_logprobs[:n] if delta.top_logprobs is not None else None,
        finish_reason=reason,
    )


async def _native_chunks(engine, request):
    prompt_tokens = cached_tokens = completion_tokens = drafted = accepted = 0
    budget = request.sampling.max_new_tokens
    source = engine.generate(request)
    try:
        async for delta in source:
            prompt_tokens += delta.prompt_tokens
            cached_tokens += delta.cached_tokens
            drafted += delta.drafted_tokens
            accepted += delta.accepted_tokens
            for i, token in enumerate(delta.token_ids):
                if token in request.sampling.stop_token_ids:
                    delta = _cut(delta, i + 1, FinishReason.STOP)
                    break
            # A speculative bundle must not carry the request past its budget.
            room = budget - completion_tokens
            if len(delta.token_ids) > room:
                delta = _cut(delta, room, FinishReason.LENGTH)
            elif delta.token_ids and len(delta.token_ids) == room and not delta.finished:
                delta = replace(delta, finish_reason=FinishReason.LENGTH)
            completion_tokens += len(delta.token_ids)
            chunk = delta_to_generate_chunk(
                replace(delta, prompt_tokens=prompt_tokens, cached_tokens=cached_tokens,
                        drafted_tokens=drafted, accepted_tokens=accepted), completion_tokens,
            )
            yield chunk
            if delta.finished:
                return
        raise RuntimeError("engine stream ended without a finish reason")
    finally:
        await source.aclose()


def _usage(counts):
    return Usage(
        prompt_tokens=counts.prompt_tokens, completion_tokens=counts.completion_tokens,
        total_tokens=counts.prompt_tokens + counts.completion_tokens,
        prompt_tokens_details=PromptTokensDetails(cached_tokens=counts.cached_tokens),
    )


async def _prepend(first, stream):
    yield first
    async for item in stream:
        yield item


async def _openai_chunks(source, rid, model, created, *, chat, include_usage, logprobs, streaming, observation=None):
    """Serialize the frozen GenerationEvent seam; family parsing stays in the manager."""
    has_tools = False
    offset = 0

    def chunk(choices, **kwargs):
        if chat:
            return ChatCompletionChunk(id=rid, object="chat.completion.chunk", created=created,
                                       model=model, choices=choices, **kwargs)
        return CompletionResponse(id=rid, object="text_completion", created=created,
                                  model=model, choices=choices, **kwargs)

    try:
        # Preparation and the first engine step fail before HTTP headers are sent.
        try:
            first = await anext(source)
        except StopAsyncIteration as exc:
            raise RuntimeError("generation stream was empty") from exc
        if chat:
            yield chunk([ChatChunkChoice(index=0, delta=ChatDelta(role="assistant"))])
        try:
            async for event in _prepend(first, source):
                if observation is not None:
                    observation.finish(event.finish_reason)
                has_tools |= bool(event.tool_calls)
                reason = api_finish_reason(event.finish_reason, has_tools) if event.finish_reason is not None else None
                if event.finish_reason is not None and event.usage is None:
                    raise RuntimeError("generation finished without usage")
                if chat:
                    delta = {}
                    if event.content:
                        delta["content"] = event.content
                    if event.reasoning:
                        delta["reasoning_content"] = event.reasoning
                    if event.tool_calls:
                        calls = []
                        for call in event.tool_calls:
                            fields = {"index": call.index}
                            if call.call_id is not None:
                                fields.update(id=call.call_id, type="function")
                            function = {}
                            if call.name is not None:
                                function["name"] = call.name
                            if call.arguments:
                                function["arguments"] = call.arguments
                            if function:
                                fields["function"] = function
                            calls.append(ToolCallDelta(**fields))
                        delta["tool_calls"] = calls
                    choice = ChatChunkChoice(index=0, delta=ChatDelta(**delta), finish_reason=reason)
                    if logprobs:
                        choice.logprobs = ChoiceLogprobs(content=[TokenLogprobEntry(
                            token=p.token, logprob=p.logprob, bytes=list(p.token_bytes),
                            top_logprobs=[TopLogprobEntry(token=t, bytes=list(b), logprob=v) for t, b, v in p.top],
                        ) for p in event.logprobs])
                else:
                    choice = CompletionChoice(index=0, text=event.content, finish_reason=reason)
                    if logprobs:
                        offsets = []
                        for p in event.logprobs:
                            offsets.append(offset)
                            offset += len(p.token)
                        choice.logprobs = CompletionLogprobs(
                            tokens=[p.token for p in event.logprobs],
                            token_logprobs=[p.logprob for p in event.logprobs],
                            top_logprobs=[{t: v for t, _, v in p.top} for p in event.logprobs], text_offset=offsets,
                        )
                if event.finish_reason is not None:
                    yield chunk([choice], speculation=speculation_stats(event.usage.drafted_tokens,
                                                                        event.usage.accepted_tokens))
                else:
                    yield chunk([choice])
                if event.finish_reason is not None:
                    if include_usage:
                        yield chunk([], usage=_usage(event.usage))
                    return
            raise RuntimeError("generation stream ended without a finish reason")
        except Exception as exc:
            if observation is not None:
                observation.fail(exc)
            if not streaming:
                raise
            choice = (ChatChunkChoice(index=0, delta=ChatDelta(), finish_reason="error") if chat
                      else CompletionChoice(index=0, text="", finish_reason="error"))
            yield chunk([choice])
    finally:
        await source.aclose()


def _collect_openai(chunks, *, chat):
    first = chunks[0]
    choices = [choice for chunk in chunks for choice in chunk.choices]
    usage = next(chunk.usage for chunk in reversed(chunks) if chunk.usage is not None)
    speculation = next(chunk.speculation for chunk in reversed(chunks) if chunk.speculation is not None)
    if chat:
        content, reasoning, calls, probs = [], [], {}, []
        for choice in choices:
            delta = choice.delta
            if delta.content:
                content.append(delta.content)
            if delta.reasoning_content:
                reasoning.append(delta.reasoning_content)
            for call in delta.tool_calls or []:
                accumulated = calls.setdefault(call.index, {"id": "", "name": "", "arguments": ""})
                if call.id is not None:
                    accumulated["id"] = call.id
                for key, value in (call.function or {}).items():
                    accumulated[key] += value
            if choice.logprobs is not None:
                probs.extend(choice.logprobs.content)
        message = ChatMessageOut(
            role="assistant", content="".join(content) if content else None,
            reasoning_content="".join(reasoning) if reasoning else None,
            tool_calls=[ToolCall(id=call["id"], type="function", function=FunctionCall(
                name=call["name"], arguments=call["arguments"],
            )) for _, call in sorted(calls.items())] if calls else None,
        )
        choice = ChatChoice(index=0, message=message, finish_reason=choices[-1].finish_reason,
                            logprobs=ChoiceLogprobs(content=probs) if any(c.logprobs is not None for c in choices) else None)
        return ChatCompletionResponse(id=first.id, object="chat.completion", created=first.created,
                                      model=first.model, choices=[choice], usage=usage, speculation=speculation)
    logprobs = None
    logs = [c.logprobs for c in choices if c.logprobs is not None]
    if logs:
        logprobs = CompletionLogprobs(
            tokens=[t for log in logs for t in log.tokens],
            token_logprobs=[p for log in logs for p in log.token_logprobs],
            top_logprobs=[p for log in logs for p in (log.top_logprobs or [])],
            text_offset=[p for log in logs for p in log.text_offset],
        )
    return CompletionResponse(
        id=first.id, object="text_completion", created=first.created, model=first.model,
        choices=[CompletionChoice(index=0, text="".join(c.text for c in choices),
                                  finish_reason=choices[-1].finish_reason, logprobs=logprobs)], usage=usage,
        speculation=speculation,
    )


def create_app(engine: Engine, tokenizer: Tokenizer, spec: ModelSpec) -> FastAPI:
    created = int(time.time())
    active: set[str] = set()
    observed_engine = ObservedEngine(engine)
    owner = f"engine-{id(engine):x}"

    def log_health():
        state, load = engine.health(), engine.load()
        emit("health", level=logging.ERROR if state.status == HealthStatus.FAILED else logging.INFO,
             request_id=None, instance_id=instance_id(owner),
             engine=engine.info.engine, role=str(engine.info.role), model_id=engine.info.model_id,
             health=dict(status=str(state.status), detail=state.detail,
                         num_running=load.num_running, num_waiting=load.num_waiting,
                         kv_blocks_used=load.kv_blocks_used, kv_blocks_total=load.kv_blocks_total))
        return state

    async def watch_health():
        previous = log_health()
        ticks = 0
        while True:
            await anyio.sleep(1)
            ticks += 1
            state = engine.health()
            if state != previous or ticks >= 30:
                previous = log_health()
                ticks = 0

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        await engine.start()
        async with anyio.create_task_group() as tasks:
            tasks.start_soon(watch_health)
            try:
                yield
            finally:
                tasks.cancel_scope.cancel()
                with anyio.CancelScope(shield=True):
                    await engine.shutdown()
                    log_health()

    app = FastAPI(title="superinfer", version=__version__, lifespan=lifespan)
    app.state.engine = engine
    app.state.tokenizer = tokenizer
    app.state.spec = spec
    app.state.tokenizer_manager = None

    def manager():
        if app.state.tokenizer_manager is None:
            app.state.tokenizer_manager = TokenizerManager(observed_engine, tokenizer, spec)
        return app.state.tokenizer_manager

    def validate_generation(request: Request, disaggregation, model=None):
        if engine.health().status != HealthStatus.READY:
            raise _APIError(503, "unavailable_error", "engine is not ready")
        if request.state.request_id in active:
            raise ValueError(f"duplicate request_id {request.state.request_id!r}")
        if model is not None and model != engine.info.model_id:
            raise ValueError(f"unknown model {model!r}")
        is_pd = engine.info.role in (EngineRole.PREFILL, EngineRole.DECODE)
        if is_pd != (disaggregation is not None):
            raise ValueError("disaggregation is required only on prefill/decode instances")

    async def owned_stream(source, rid, observation):
        try:
            async for item in source:
                reason = getattr(item, "finish_reason", None)
                if reason is None and observation.finish_reason is None:
                    reason = next((choice.finish_reason for choice in item.choices
                                   if choice.finish_reason is not None), None) if hasattr(item, "choices") else None
                observation.finish(reason)
                yield item
        except (ValueError, NotImplementedError) as exc:
            observation.reject("not_implemented_error" if isinstance(exc, NotImplementedError) else "invalid_request_error")
            raise
        except Exception as exc:
            if observation.error_code is None:
                observation.fail(exc)
            raise _APIError(500, "server_error", "engine failed") from exc
        except BaseException as exc:
            if observation.fate is None:
                observation.fail(exc)
            raise
        finally:
            with anyio.CancelScope(shield=True):
                try:
                    await source.aclose()
                except BaseException as exc:
                    observation.fail(exc)
                    raise
                finally:
                    try:
                        await engine.abort(rid)
                    except BaseException as exc:
                        observation.fail(exc)
                        raise
                    finally:
                        active.discard(rid)
                        observation.terminal()

    async def open_stream(source, rid, observation):
        active.add(rid)
        stream = owned_stream(source, rid, observation)
        try:
            first = await anext(stream)
        except BaseException:
            await stream.aclose()
            raise
        return stream, first

    async def openai_response(body, request, *, chat):
        validate_generation(request, body.disaggregation, body.model)
        if body.top_k == 0:
            raise ValueError("top_k must be -1 or positive")
        pipeline = manager()
        prepare = pipeline.prepare_chat if chat else pipeline.prepare_completion
        prepared = prepare(request.state.request_id, body, time.perf_counter())
        source = _openai_chunks(
            pipeline.stream(prepared), request.state.request_id, engine.info.model_id, int(time.time()),
            chat=chat, include_usage=not body.stream or bool(body.stream_options and body.stream_options.include_usage),
            logprobs=body.logprobs if chat else body.logprobs is not None, streaming=body.stream,
            observation=request.state.observation,
        )
        stream, first = await open_stream(source, request.state.request_id, request.state.observation)
        if body.stream:
            async def events():
                async for chunk in _prepend(first, stream):
                    yield _event(chunk)
                yield "data: [DONE]\n\n"
            return _StreamResponse(events(), stream)
        try:
            chunks = [first] + [chunk async for chunk in stream]
            return JSONResponse(_collect_openai(chunks, chat=chat).model_dump())
        finally:
            await stream.aclose()

    @app.exception_handler(_APIError)
    async def on_api_error(request: Request, exc: _APIError):
        reject(request, exc.kind)
        return _error(exc.status, exc.kind, exc.message)

    @app.exception_handler(RuntimeError)
    async def on_engine_error(request: Request, exc: RuntimeError):
        reject(request, "engine_error")
        return _error(500, "server_error", "engine failed")

    def reject(request, code):
        observation = getattr(request.state, "observation", None)
        if observation is not None and not observation.sent:
            observation.reject(code)
            observation.terminal()

    @app.middleware("http")
    async def request_id(request: Request, call_next):
        request.state.request_id = request.headers.get(REQUEST_ID_HEADER) or uuid.uuid4().hex
        observation = None
        if request.method == "POST" and request.url.path in ("/generate", "/v1/completions", "/v1/chat/completions"):
            observation = RequestObservation(request.state.request_id, engine.info, owner)
            request.state.observation = observation
            emit("accepted", request_id=observation.request_id, instance_id=instance_id(owner),
                 engine=engine.info.engine, role=str(engine.info.role), model_id=engine.info.model_id)
        token = current_request.set(observation)
        try:
            response = await call_next(request)
            response.headers[REQUEST_ID_HEADER] = request.state.request_id
            return response
        except BaseException as exc:
            if observation is not None and not observation.sent:
                observation.fail(exc)
                observation.terminal()
            raise
        finally:
            current_request.reset(token)

    @app.exception_handler(RequestValidationError)
    async def on_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        reject(request, "invalid_request_error")
        message = "; ".join(f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors())
        return _error(400, "invalid_request_error", message)

    @app.exception_handler(ValueError)
    async def on_value_error(request: Request, exc: ValueError) -> JSONResponse:
        reject(request, "invalid_request_error")
        return _error(400, "invalid_request_error", str(exc))

    @app.exception_handler(NotImplementedError)
    async def on_not_implemented(request: Request, exc: NotImplementedError) -> JSONResponse:
        reject(request, "not_implemented_error")
        group = str(exc) or None
        return _error(501, "not_implemented_error", f"{request.url.path} is not implemented yet", code=group)

    # -- info ---------------------------------------------------------------------------------

    @app.get("/health", response_model=HealthResponse, responses={503: {"model": HealthResponse}})
    async def health() -> JSONResponse:
        state = engine.health()
        body = HealthResponse(status=state.status.value, detail=state.detail)
        return JSONResponse(body.model_dump(), status_code=200 if state.status == HealthStatus.READY else 503)

    @app.get("/server_info", response_model=ServerInfo)
    async def server_info() -> ServerInfo:
        info, load = engine.info, engine.load()
        return ServerInfo(
            version=__version__,
            engine=info.engine,
            role=info.role.value,
            model_id=info.model_id,
            model_family=info.model_family,
            max_model_len=info.max_model_len,
            block_size=info.block_size,
            parallel=ParallelInfo(
                data_parallel_size=info.parallel.data_parallel_size,
                expert_parallel_size=info.parallel.expert_parallel_size,
                context_parallel_size=info.parallel.context_parallel_size,
                num_nodes=info.parallel.num_nodes,
            ),
            kv_transfer_endpoint=info.kv_transfer_endpoint,
            disagg=False,
            disagg_reason=(
                "DeepInfer PD requires the native KV layout and first-token metadata bridge (C-2)"
                if info.engine == "deepinfer" else
                "Only same-process host loopback is available; cross-process KV transport is unsupported"
            ),
            load=LoadInfo(
                num_running=load.num_running,
                num_waiting=load.num_waiting,
                kv_blocks_used=load.kv_blocks_used,
                kv_blocks_total=load.kv_blocks_total,
                per_dp_rank_running=list(load.per_dp_rank_running),
            ),
        )

    @app.get("/v1/models", response_model=ModelList)
    async def list_models() -> ModelList:
        info = engine.info
        card = ModelCard(id=info.model_id, object="model", created=created, owned_by="superinfer", max_model_len=info.max_model_len)
        return ModelList(object="list", data=[card])

    # -- generation ---------------------------------------------------------------------------

    @app.post("/v1/chat/completions", response_model=ChatCompletionResponse,
              responses=_generation_responses(ChatCompletionChunk))
    async def chat_completions(body: ChatCompletionRequest, request: Request) -> Response:
        """JSON ChatCompletionResponse, or SSE of ChatCompletionChunk when body.stream."""
        return await openai_response(body, request, chat=True)

    @app.post("/v1/completions", response_model=CompletionResponse,
              responses=_generation_responses(CompletionResponse))
    async def completions(body: CompletionRequest, request: Request) -> Response:
        """JSON CompletionResponse, or SSE of CompletionResponse chunks when body.stream."""
        return await openai_response(body, request, chat=False)

    @app.post("/generate", response_model=GenerateResponse, responses=_generation_responses(GenerateChunk))
    async def generate(body: GenerateRequest, request: Request) -> Response:
        """Token-level native route. JSON GenerateResponse, or SSE of GenerateChunk when body.stream."""
        validate_generation(request, body.disaggregation)
        if len(body.input_ids) >= engine.info.max_model_len:
            raise ValueError("prompt must be shorter than max_model_len")
        prepared = native_to_engine_request(request.state.request_id, body, time.perf_counter())
        stream, first = await open_stream(_native_chunks(observed_engine, prepared), prepared.request_id,
                                          request.state.observation)
        if body.stream:
            async def events():
                yield _event(first)
                async for chunk in stream:
                    yield _event(chunk)
                yield "data: [DONE]\n\n"
            return _StreamResponse(events(), stream)
        chunks = [first]
        try:
            chunks.extend([chunk async for chunk in stream])
            last = chunks[-1]
            result = GenerateResponse(
                request_id=prepared.request_id, output_ids=[t for chunk in chunks for t in chunk.token_ids],
                logprobs=[p for chunk in chunks for p in (chunk.logprobs or [])]
                if body.sampling.return_logprobs else None,
                top_logprobs=[p for chunk in chunks for p in (chunk.top_logprobs or [])]
                if body.sampling.return_logprobs and body.sampling.top_logprobs else None,
                finish_reason=last.finish_reason, usage=last.usage, speculation=last.speculation,
            )
            return JSONResponse(result.model_dump())
        finally:
            await stream.aclose()

    # -- commands -----------------------------------------------------------------------------

    @app.post("/requests/{request_id}/abort", response_model=AbortResponse, responses={
        404: {"model": ErrorResponse, "description": "No running request with this id."},
        501: _ERRORS[501],
    })
    async def abort_request(request_id: str) -> AbortResponse:
        """engine.abort(request_id); 404 not_found_error when the engine does not know the id."""
        if not await engine.abort(request_id):
            return _error(404, "not_found_error", f"unknown or finished request {request_id!r}")
        return AbortResponse(request_id=request_id, aborted=True)

    @app.post("/cache/flush", response_model=FlushCacheResponse, responses={501: _ERRORS[501], 503: _ERRORS[503]})
    async def flush_cache() -> FlushCacheResponse:
        """engine.flush_cache(); 503 unavailable_error while requests are running."""
        load = engine.load()
        if engine.health().status != HealthStatus.READY or active or load.num_running or load.num_waiting:
            raise _APIError(503, "unavailable_error", "cache cannot be flushed while unavailable or busy")
        return FlushCacheResponse(freed_blocks=await engine.flush_cache())

    app.openapi = lambda: _openapi(app)
    return app


_ERRORS = {
    400: {"model": ErrorResponse, "description": "Validation failure or unsupported parameter."},
    500: {"model": ErrorResponse, "description": "The engine failed before the response started."},
    501: {"model": ErrorResponse, "description": "Not implemented by this engine; `error.code` names the owner."},
    503: {"model": ErrorResponse, "description": "Engine not ready, draining, or (for /cache/flush) busy."},
}
_STREAM_MODELS = (ChatCompletionChunk, CompletionResponse, GenerateChunk)


def _generation_responses(chunk) -> dict:
    """200 is JSON (the route's response_model) or, when body.stream, SSE of `chunk` events."""
    sse = {"text/event-stream": {"schema": {"$ref": f"#/components/schemas/{chunk.__name__}"}}}
    return {200: {"content": sse}, **{status: _ERRORS[status] for status in (400, 500, 501, 503)}}


def _openapi(app: FastAPI) -> dict:
    """FastAPI's document, minus the 422 no handler returns (validation maps to 400), plus the SSE
    chunk schemas that only the text/event-stream entries reference."""
    if app.openapi_schema is None:
        schema = get_openapi(title=app.title, version=app.version, routes=app.routes)
        for operations in schema["paths"].values():
            for operation in operations.values():
                operation["responses"].pop("422", None)
        components = schema["components"]["schemas"]
        for name in ("HTTPValidationError", "ValidationError"):
            components.pop(name, None)
        for model in _STREAM_MODELS:
            chunk = model.model_json_schema(ref_template="#/components/schemas/{model}", mode="serialization")
            for name, definition in chunk.pop("$defs", {}).items():
                components.setdefault(name, definition)
            components.setdefault(model.__name__, chunk)
        app.openapi_schema = schema
    return app.openapi_schema


def _error(status: int, type_: str, message: str, code: str | None = None) -> JSONResponse:
    body = ErrorResponse(error=ErrorBody(message=message, type=type_, code=code))
    return JSONResponse(body.model_dump(), status_code=status)


def route_table(app: FastAPI) -> list[tuple[str, str]]:
    """(METHOD, path) for every API route, excluding FastAPI's own docs routes."""
    skip = {"/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc"}
    rows = []
    for route in app.routes:
        path = getattr(route, "path", None)
        if path in skip or path is None:
            continue
        for method in sorted(getattr(route, "methods", ()) - {"HEAD"}):
            rows.append((method, path))
    return rows
