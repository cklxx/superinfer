"""The HTTP app: eight routes over one `Engine` (see docs/api.md for the contract).

Routes that read engine state are implemented and work against `StubEngine`; routes that generate
or mutate wait on the tokenizer manager (group B) and conversions (group A) and answer 501 until then.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response

from superinfer import __version__
from superinfer.engine.base import Engine
from superinfer.engine.types import HealthStatus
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
    HealthResponse,
    LoadInfo,
    ModelCard,
    ModelList,
    ParallelInfo,
    ServerInfo,
)

REQUEST_ID_HEADER = "X-Request-Id"


def create_app(engine: Engine, tokenizer: Tokenizer, spec: ModelSpec) -> FastAPI:
    created = int(time.time())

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
        raise NotImplementedError("group A")

    # -- commands -----------------------------------------------------------------------------

    @app.post("/requests/{request_id}/abort", response_model=AbortResponse, responses={404: {"model": ErrorResponse}})
    async def abort_request(request_id: str) -> AbortResponse:
        """engine.abort(request_id); 404 not_found_error when the engine does not know the id."""
        raise NotImplementedError("group A")

    @app.post("/cache/flush", response_model=FlushCacheResponse)
    async def flush_cache() -> FlushCacheResponse:
        """engine.flush_cache(); 503 unavailable_error while requests are running."""
        raise NotImplementedError("group A")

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
