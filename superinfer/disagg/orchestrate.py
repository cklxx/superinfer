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
import secrets
import threading
from collections.abc import AsyncIterator
from contextlib import suppress
from dataclasses import replace

from superinfer.engine.types import DisaggSpec, EngineRequest, EngineRole, FinishReason, TokenDelta
from superinfer.router.client import InstanceClient


_active_rooms: set[int] = set()
_room_lock = threading.RLock()


def mint_room() -> int:
    """Random 63-bit room id, unique among in-flight rooms of this router."""
    with _room_lock:
        while (room := secrets.randbits(63)) in _active_rooms:
            pass
        return room


def run_pd(request: EngineRequest, prefill: InstanceClient, decode: InstanceClient) -> AsyncIterator[TokenDelta]:
    """Raises RuntimeError if either side fails before the first decode delta; aborts both sides on close."""
    return _run_pd(request, prefill, decode)


async def _run_pd(request: EngineRequest, prefill: InstanceClient, decode: InstanceClient) -> AsyncIterator[TokenDelta]:
    with _room_lock:
        room = mint_room()
        _active_rooms.add(room)
    tasks: list[asyncio.Task] = []
    streams: list[AsyncIterator[TokenDelta]] = []
    completed = False
    emitted = False
    try:
        info, _ = await prefill.server_info()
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
            decode_task = asyncio.create_task(anext(decode_stream))
            tasks.append(decode_task)
            while not decode_task.done():
                watched = {decode_task}
                if not prefill_task.done():
                    watched.add(prefill_task)
                else:
                    prefill_task.result()
                await asyncio.wait(watched, return_when=asyncio.FIRST_COMPLETED)
                # Check prefill first even when both tasks completed in the same turn.
                if prefill_task.done():
                    prefill_task.result()
            if prefill_task.done():
                prefill_task.result()
            try:
                delta = decode_task.result()
            except StopAsyncIteration as exc:
                raise RuntimeError("decode stream ended without a terminal delta") from exc
            if not emitted and delta.finished and delta.finish_reason not in (FinishReason.STOP, FinishReason.LENGTH):
                raise RuntimeError(f"decode failed: {delta.finish_reason}")
            if delta.finished:
                await prefill_task
                completed = True
            emitted = True
            yield delta
            if completed:
                return
            tasks.remove(decode_task)
    except Exception as exc:
        raise RuntimeError(f"PD request {request.request_id!r} failed: {exc}") from exc
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if not completed:
            await asyncio.gather(prefill.abort(request.request_id), decode.abort(request.request_id), return_exceptions=True)
        for stream in streams:
            close = getattr(stream, "aclose", None)
            if close is not None:
                with suppress(Exception):
                    await close()
        with _room_lock:
            _active_rooms.discard(room)


async def _drain_prefill(stream: AsyncIterator[TokenDelta]) -> None:
    async for delta in stream:
        if delta.finished:
            if delta.finish_reason not in (FinishReason.STOP, FinishReason.LENGTH):
                raise RuntimeError(f"prefill failed: {delta.finish_reason}")
            return
    raise RuntimeError("prefill stream ended without a terminal delta")
