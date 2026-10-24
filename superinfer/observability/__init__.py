"""Bounded request observations. No sinks or configuration run on import.

Durations are observer wall times, not device timings. Missing scheduler/transfer
telemetry stays null; counters refer to engine deltas before rendering/filtering.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import socket
import time
import uuid
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import wraps

import httpx

LOGGER = logging.getLogger("superinfer.observability")
LOGGER.addHandler(logging.NullHandler())
_PROCESS_ID = uuid.uuid4().hex
current_request = ContextVar("request_observation", default=None)


class RecordFormatter(logging.Formatter):
    def __init__(self, log_format="text"):
        super().__init__()
        self.log_format = log_format

    def format(self, record):
        fields = record.fields
        if self.log_format == "json":
            return json.dumps(fields, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        return " ".join(f"{key}={json.dumps(value, ensure_ascii=False)}" for key, value in fields.items())


def configure_logging(level="info", log_format="text"):
    """Configure the serving logger only; library callers and tests own their sinks."""
    if log_format not in ("json", "text"):
        raise ValueError("log_format must be json or text")
    handler = logging.StreamHandler()
    handler.setFormatter(RecordFormatter(log_format))
    for old in LOGGER.handlers:
        old.close()
    LOGGER.handlers[:] = [handler]
    LOGGER.setLevel(level.upper())
    LOGGER.propagate = False


def instance_id(owner, rank="frontend"):
    return f"{socket.gethostname()}:{os.getpid()}:{_PROCESS_ID}:{owner}:{rank}"


def emit(event, *, level=logging.INFO, **fields):
    if LOGGER.isEnabledFor(level):
        LOGGER.log(level, event, extra={"fields": {
            "time": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "event": event, **fields,
        }})


def error_code(exc):
    if isinstance(exc, ServingError):
        return exc.error_code
    if isinstance(exc, (GeneratorExit, asyncio.CancelledError)):
        return "client_abort"
    if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
        return "timeout"
    if isinstance(exc, httpx.HTTPStatusError):
        return "backend_http_error"
    if isinstance(exc, (OSError, httpx.TransportError)):
        return "transport_error"
    if isinstance(exc, NotImplementedError):
        return "not_implemented_error"
    if isinstance(exc, ValueError):
        return "invalid_request_error"
    return "engine_error"


class ServingError(RuntimeError):
    """An internal error code without changing Engine/IPC exception signatures."""

    def __init__(self, code, detail):
        super().__init__(detail)
        self.error_code = code


class RequestObservation:
    """Primitive counter updates in streams; serialize only at lifecycle boundaries."""

    def __init__(self, request_id, info, owner):
        self.request_id = request_id
        self.info = info
        self.owner = owner
        self.rank = "frontend"
        self.started = time.perf_counter()
        self.first_token = None
        self.ended = None
        self.prompt_tokens = None
        self.cached_tokens = None
        self.completion_tokens = 0
        self.room = None
        self.finish_reason = None
        self.error_code = None
        self.fate = None
        self.sent = False
        self.seen_delta = False

    def bind(self, request):
        self.prompt_tokens = len(request.input_ids)  # fallback before the first delta
        self.room = request.disagg.room if request.disagg else None

    def observe(self, delta):
        if not self.seen_delta:
            self.prompt_tokens = delta.prompt_tokens or self.prompt_tokens
            self.cached_tokens = delta.cached_tokens
            self.seen_delta = True
        self.completion_tokens += len(delta.token_ids)
        if self.first_token is None and delta.token_ids:
            self.first_token = time.perf_counter()

    def finish(self, reason):
        if reason is None:
            return
        self.finish_reason = str(reason)
        self.ended = time.perf_counter()
        if self.error_code is not None:
            return
        if self.finish_reason in ("abort", "client_abort"):
            self.fate, self.error_code = "aborted", self.finish_reason
            if str(self.info.role) == "router":
                self.fate = "unknown"  # the router cannot confirm remote cleanup
        elif self.finish_reason in ("stop", "length", "stop_string", "tool_calls"):
            self.fate = "completed"
        else:
            self.fate, self.error_code = "failed", self.finish_reason

    def fail(self, exc):
        self.error_code = error_code(exc)
        self.fate = "aborted" if self.error_code == "client_abort" else "failed"
        if self.error_code == "client_abort" and str(self.info.role) == "router":
            self.fate = "unknown"  # remote cleanup is attempted, not confirmed
        self.ended = time.perf_counter()

    def reject(self, code):
        self.error_code, self.fate = code, "rejected"
        self.ended = time.perf_counter()

    def fields(self):
        end = self.ended if self.ended is not None else time.perf_counter()
        return {
            "request_id": self.request_id,
            "instance_id": instance_id(self.owner, self.rank),
            "engine": self.info.engine, "role": str(self.info.role), "model_id": self.info.model_id,
            "room": self.room,
            "queue_ms": None, "prefill_ms": None,
            "handoff_ms": 0.0 if str(self.info.role) == "unified" else None,
            "decode_ms": (end - self.first_token) * 1000 if self.first_token is not None else None,
            "ttft_ms": (self.first_token - self.started) * 1000 if self.first_token is not None else None,
            "total_ms": (end - self.started) * 1000,
            "prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
            "cached_tokens": self.cached_tokens, "batch_size_max": None,
            "finish_reason": self.finish_reason, "error_code": self.error_code, "fate": self.fate,
        }

    def terminal(self, event="terminal"):
        if self.sent:
            return
        self.sent = True
        if self.fate is None:
            self.fate, self.error_code = "unknown", "incomplete_stream"
        emit(event, level=logging.ERROR if self.fate in ("failed", "unknown") else logging.INFO, **self.fields())


class ObservedEngine:
    """A private Engine proxy for counting native and text requests at the same seam."""

    def __init__(self, engine):
        self.engine = engine

    def __getattr__(self, name):
        return getattr(self.engine, name)

    async def generate(self, request):
        observation = current_request.get()
        if observation is not None:
            observation.bind(request)
        source = self.engine.generate(request)
        try:
            async for delta in source:
                if observation is not None:
                    observation.observe(delta)
                yield delta
        except Exception as exc:
            if observation is not None:
                observation.fail(exc)
            raise
        finally:
            await source.aclose()


def log_stage(generate):
    """One stage summary on the router/adapter side, including direct Engine callers."""
    @wraps(generate)
    async def observed(self, request):
        observation = RequestObservation(request.request_id, self.info, f"engine-{id(self):x}")
        observation.bind(request)
        source = generate(self, request)
        try:
            async for delta in source:
                observation.observe(delta)
                observation.finish(delta.finish_reason)
                yield delta
        except BaseException as exc:
            if observation.finish_reason is None or isinstance(exc, Exception):
                observation.fail(exc)
            raise
        finally:
            try:
                await source.aclose()
            except BaseException as exc:
                observation.fail(exc)
                raise
            finally:
                observation.terminal("stage")
    return observed
