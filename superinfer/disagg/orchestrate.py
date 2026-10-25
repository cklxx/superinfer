"""Router-side PD flow for one request. Same shape as SGLang's mini_lb PD path: the router sends the
same token-level request to a prefill and a decode instance, tagged with one `room`, and streams the
decode instance's output.

    room = mint_room()
    prefill.generate(req, disagg=DisaggSpec(room, prefill.kv_endpoint))   # max_new_tokens forced to 1
    decode.generate(req,  disagg=DisaggSpec(room, prefill.kv_endpoint))   # pulls KV, then decodes
    yield from decode stream; on any failure abort both sides
"""

from __future__ import annotations

import asyncio
import logging
import secrets
import threading
import time
from collections.abc import AsyncIterator
from dataclasses import replace

from superinfer.disagg._lifecycle import PDError, seconds
from superinfer.engine.types import DisaggSpec, EngineRequest, EngineRole, FinishReason, TokenDelta
from superinfer.router.client import InstanceClient


_active_rooms: set[int] = set()
_room_lock = threading.RLock()
_log = logging.getLogger(__name__)


def mint_room() -> int:
    """Random 63-bit room id, unique among in-flight rooms of this router."""
    with _room_lock:
        while (room := secrets.randbits(63)) in _active_rooms:
            pass
        return room


def run_pd(
    request: EngineRequest,
    prefill: InstanceClient,
    decode: InstanceClient,
    *,
    room_timeout_s: float = 30.0,
    cleanup_timeout_s: float = 1.0,
) -> AsyncIterator[TokenDelta]:
    """Raises RuntimeError if either side fails before the first decode delta; aborts both sides on close."""
    return _run_pd(request, prefill, decode, room_timeout_s, cleanup_timeout_s)


async def _run_pd(
    request: EngineRequest,
    prefill: InstanceClient,
    decode: InstanceClient,
    room_timeout_s: float,
    cleanup_timeout_s: float,
) -> AsyncIterator[TokenDelta]:
    timeout = seconds("room_timeout_s", room_timeout_s)
    cleanup_timeout = seconds("cleanup_timeout_s", cleanup_timeout_s)
    deadline = time.monotonic() + timeout

    def remaining() -> float:
        value = deadline - time.monotonic()
        if value <= 0:
            raise PDError("PD_ROOM_DEADLINE", "room deadline elapsed")
        return value

    with _room_lock:
        room = mint_room()
        _active_rooms.add(room)
    tasks: list[asyncio.Task] = []
    streams: list[AsyncIterator[TokenDelta]] = []
    completed = False
    emitted = False
    try:
        discovery_budget = remaining()
        info, _ = await asyncio.wait_for(prefill.server_info(), discovery_budget)
        if info.role != EngineRole.PREFILL or not info.kv_transfer_endpoint:
            raise RuntimeError("prefill instance must advertise a PREFILL role and KV transfer endpoint")
        disagg = DisaggSpec(room, info.kv_transfer_endpoint)
        prefill_request = replace(request, disagg=disagg, sampling=replace(request.sampling, max_new_tokens=1))
        decode_request = replace(request, disagg=disagg)
        prefill_stream = aiter(prefill.generate(prefill_request))
        streams.append(prefill_stream)
        decode_stream = aiter(decode.generate(decode_request))
        streams.append(decode_stream)
        prefill_task = asyncio.create_task(_drain_prefill(prefill_stream))
        tasks.append(prefill_task)
        while True:
            remaining()
            decode_task = asyncio.create_task(anext(decode_stream))
            tasks.append(decode_task)
            while not decode_task.done():
                watched = {decode_task}
                if not prefill_task.done():
                    watched.add(prefill_task)
                else:
                    prefill_task.result()
                done, _ = await asyncio.wait(watched, timeout=remaining(), return_when=asyncio.FIRST_COMPLETED)
                if not done:
                    raise PDError("PD_ROOM_DEADLINE", "source never published or peer stopped progressing")
                # Check prefill first even when both tasks completed in the same turn.
                if prefill_task.done():
                    prefill_task.result()
            if prefill_task.done():
                prefill_task.result()
            try:
                delta = decode_task.result()
            except StopAsyncIteration as exc:
                raise PDError("PD_DECODE_INCOMPLETE", "decode stream ended without a terminal delta") from exc
            except Exception as exc:
                raise PDError("PD_DECODE_FAILED", f"decode stream failed: {exc}") from exc
            if not emitted and delta.finished and delta.finish_reason not in (FinishReason.STOP, FinishReason.LENGTH):
                raise PDError("PD_DECODE_FAILED", f"decode failed: {delta.finish_reason}")
            if delta.finished:
                await asyncio.wait_for(prefill_task, remaining())
                completed = True
            emitted = True
            yield delta
            if completed:
                return
            tasks.remove(decode_task)
    except TimeoutError as exc:
        raise PDError("PD_ROOM_DEADLINE", f"PD request {request.request_id!r} exceeded {timeout}s") from exc
    except Exception as exc:
        code = exc.code if isinstance(exc, PDError) else "PD_PEER_FAILED"
        raise PDError(code, f"PD request {request.request_id!r} failed: {exc}") from exc
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()

        async def cleanup():
            await asyncio.gather(*tasks, return_exceptions=True)
            operations = []
            if not completed:
                operations.extend((prefill.abort(request.request_id), decode.abort(request.request_id)))
            for stream in streams:
                close = getattr(stream, "aclose", None)
                if close is not None:
                    operations.append(close())
            await asyncio.gather(*operations, return_exceptions=True)

        try:
            await asyncio.wait_for(cleanup(), cleanup_timeout)
        except TimeoutError:
            _log.warning("PD_CLEANUP_TIMEOUT request_id=%s room=%s", request.request_id, room)
        finally:
            with _room_lock:
                _active_rooms.discard(room)


async def _drain_prefill(stream: AsyncIterator[TokenDelta]) -> None:
    try:
        async for delta in stream:
            if delta.finished:
                if delta.finish_reason not in (FinishReason.STOP, FinishReason.LENGTH):
                    raise PDError("PD_PREFILL_FAILED", f"prefill failed: {delta.finish_reason}")
                return
        raise PDError("PD_PREFILL_FAILED", "prefill stream ended without a terminal delta")
    except PDError:
        raise
    except Exception as exc:
        raise PDError("PD_PREFILL_FAILED", f"prefill failed: {exc}") from exc
