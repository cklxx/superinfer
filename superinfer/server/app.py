"""The HTTP app: eight routes over one `Engine` (see docs/api.md for the contract)."""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace

import anyio
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse

from superinfer import __version__
from superinfer.engine.base import Engine
from superinfer.engine.types import EngineRole, FinishReason, HealthStatus
from superinfer.models.registry import ModelSpec
from superinfer.models.tokenizer import Tokenizer
from superinfer.server.protocol import (
    AbortResponse,
    ChatCompletionRequest,
    CompletionRequest,
    ErrorBody,
    ErrorResponse,
    FlushCacheResponse,
    GenerateRequest,
    GenerateResponse,
    HealthResponse,
    LoadInfo,
    ModelCard,
    ModelList,
    ParallelInfo,
    ServerInfo,
    delta_to_generate_chunk,
    native_to_engine_request,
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
                await self.body_iterator.aclose()
                await self.producer.aclose()


def _event(body) -> str:
    return f"data: {body.model_dump_json(exclude_unset=True)}\n\n"


async def _native_chunks(engine, request):
    prompt_tokens = cached_tokens = completion_tokens = 0
    source = engine.generate(request)
    try:
        async for delta in source:
            prompt_tokens += delta.prompt_tokens
            cached_tokens += delta.cached_tokens
            for i, token in enumerate(delta.token_ids):
                if token in request.sampling.stop_token_ids:
                    delta = replace(
                        delta, token_ids=delta.token_ids[:i+1],
                        logprobs=delta.logprobs[:i+1] if delta.logprobs is not None else None,
                        top_logprobs=delta.top_logprobs[:i+1] if delta.top_logprobs is not None else None,
                        finish_reason=FinishReason.STOP,
                    )
                    break
            completion_tokens += len(delta.token_ids)
            chunk = delta_to_generate_chunk(
                replace(delta, prompt_tokens=prompt_tokens, cached_tokens=cached_tokens), completion_tokens,
            )
            yield chunk
            if delta.finished:
                return
        raise RuntimeError("engine stream ended without a finish reason")
    finally:
        await source.aclose()


def create_app(engine: Engine, tokenizer: Tokenizer, spec: ModelSpec) -> FastAPI:
    created = int(time.time())
    active: set[str] = set()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        await engine.start()
        try:
            yield
        finally:
            await engine.shutdown()

    app = FastAPI(title="superinfer", version=__version__, lifespan=lifespan)
    app.state.engine = engine
    app.state.tokenizer = tokenizer
    app.state.spec = spec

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

    async def owned_stream(source, rid):
        try:
            async for item in source:
                yield item
        finally:
            with anyio.CancelScope(shield=True):
                try:
                    await source.aclose()
                finally:
                    try:
                        await engine.abort(rid)
                    finally:
                        active.discard(rid)

    async def open_stream(source, rid):
        active.add(rid)
        stream = owned_stream(source, rid)
        try:
            first = await anext(stream)
        except BaseException:
            await stream.aclose()
            raise
        return stream, first

    @app.exception_handler(_APIError)
    async def on_api_error(request: Request, exc: _APIError):
        return _error(exc.status, exc.kind, exc.message)

    @app.exception_handler(RuntimeError)
    async def on_engine_error(request: Request, exc: RuntimeError):
        return _error(500, "server_error", "engine failed")

    @app.middleware("http")
    async def request_id(request: Request, call_next):
        request.state.request_id = request.headers.get(REQUEST_ID_HEADER) or uuid.uuid4().hex
        response = await call_next(request)
        response.headers[REQUEST_ID_HEADER] = request.state.request_id
        return response

    @app.exception_handler(RequestValidationError)
    async def on_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        message = "; ".join(f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors())
        return _error(400, "invalid_request_error", message)

    @app.exception_handler(ValueError)
    async def on_value_error(request: Request, exc: ValueError) -> JSONResponse:
        return _error(400, "invalid_request_error", str(exc))

    @app.exception_handler(NotImplementedError)
    async def on_not_implemented(request: Request, exc: NotImplementedError) -> JSONResponse:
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

    @app.post("/v1/chat/completions", response_model=None)
    async def chat_completions(body: ChatCompletionRequest, request: Request) -> Response:
        """JSON ChatCompletionResponse, or SSE of ChatCompletionChunk when body.stream."""
        raise NotImplementedError("group A")

    @app.post("/v1/completions", response_model=None)
    async def completions(body: CompletionRequest, request: Request) -> Response:
        """JSON CompletionResponse, or SSE of CompletionResponse chunks when body.stream."""
        raise NotImplementedError("group A")

    @app.post("/generate", response_model=None)
    async def generate(body: GenerateRequest, request: Request) -> Response:
        """Token-level native route. JSON GenerateResponse, or SSE of GenerateChunk when body.stream."""
        validate_generation(request, body.disaggregation)
        if len(body.input_ids) >= engine.info.max_model_len:
            raise ValueError("prompt must be shorter than max_model_len")
        prepared = native_to_engine_request(request.state.request_id, body, time.perf_counter())
        stream, first = await open_stream(_native_chunks(engine, prepared), prepared.request_id)
        if body.stream:
            async def events():
                yield _event(first)
                try:
                    async for chunk in stream:
                        yield _event(chunk)
                except Exception:
                    yield _event(ErrorResponse(error=ErrorBody(type="server_error", message="engine failed")))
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
                finish_reason=last.finish_reason, usage=last.usage,
            )
            return JSONResponse(result.model_dump())
        finally:
            await stream.aclose()

    # -- commands -----------------------------------------------------------------------------

    @app.post("/requests/{request_id}/abort", response_model=AbortResponse, responses={404: {"model": ErrorResponse}})
    async def abort_request(request_id: str) -> AbortResponse:
        """engine.abort(request_id); 404 not_found_error when the engine does not know the id."""
        if not await engine.abort(request_id):
            return _error(404, "not_found_error", f"unknown or finished request {request_id!r}")
        return AbortResponse(request_id=request_id, aborted=True)

    @app.post("/cache/flush", response_model=FlushCacheResponse)
    async def flush_cache() -> FlushCacheResponse:
        """engine.flush_cache(); 503 unavailable_error while requests are running."""
        load = engine.load()
        if engine.health().status != HealthStatus.READY or active or load.num_running or load.num_waiting:
            raise _APIError(503, "unavailable_error", "cache cannot be flushed while unavailable or busy")
        return FlushCacheResponse(freed_blocks=await engine.flush_cache())

    return app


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
