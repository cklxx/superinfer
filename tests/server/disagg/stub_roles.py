"""Test-only role emulation; production DeepInfer role subclasses remain C's responsibility.

The packed block stores a prompt; the state slot stores its token count and first
sampled token. This deliberately uses only the frozen transfer methods, so the
first token and continuation state really pass through host memory.
"""

from __future__ import annotations

import asyncio
import ctypes
import struct
from dataclasses import replace

from superinfer.disagg.transfer import KVExport, KVImport, KVLayout, LoopbackTransfer, TransferState
from superinfer.engine.stub import StubEngine
from superinfer.engine.types import EngineRequest, EngineRole


class RoleStub(StubEngine):
    def __init__(self, role, **kwargs):
        super().__init__(role=role, **kwargs)
        self.backend = LoopbackTransfer()
        self.buffer = ctypes.create_string_buffer(32 * (128 + 16))
        self.backend.register(KVLayout(128, 32, 16, 32, (ctypes.addressof(self.buffer),),
                                       fingerprint="v1:stub-model:fp16:128"))
        self._info = replace(self.info, kv_transfer_endpoint=self.backend.endpoint if role == EngineRole.PREFILL else None)
        self._slots = list(range(32)) if role == EngineRole.PREFILL else list(reversed(range(32)))
        self.received = []

    async def generate(self, request):
        if request.disagg is None:
            raise ValueError("PD role needs disaggregation")
        slot = self._slots.pop()
        room = request.disagg.room
        inner = None
        try:
            if self.info.role == EngineRole.PREFILL:
                inner = super().generate(request)
                async for delta in inner:
                    if delta.token_ids:
                        prompt = struct.pack(f"<{len(request.input_ids)}q", *request.input_ids)
                        ctypes.memmove(ctypes.addressof(self.buffer) + slot * 128, prompt, len(prompt))
                        state = struct.pack("<Qq", len(request.input_ids), delta.token_ids[0])
                        ctypes.memmove(ctypes.addressof(self.buffer) + 32 * 128 + slot * 16, state, 16)
                        self.backend.publish(KVExport(room, request.request_id, (slot,), slot,
                                                      len(request.input_ids), delta.token_ids[0],
                                                      fingerprint="v1:stub-model:fp16:128"))
                    yield delta
            else:
                self.backend.pull(request.disagg.prefill_endpoint, KVImport(room, request.request_id, (slot,), slot))
                while (status := self.backend.poll(room)) == TransferState.PENDING:
                    await asyncio.sleep(0)
                if status != TransferState.DONE:
                    raise RuntimeError("stub KV import failed")
                count, first_token = struct.unpack_from("<Qq", self.buffer, 32 * 128 + slot * 16)
                prompt = struct.unpack_from(f"<{count}q", self.buffer, slot * 128)
                self.received.append((room, prompt, first_token))
                restored = replace(request, input_ids=prompt)
                inner = super().generate(restored)
                first = True
                async for delta in inner:
                    if first and delta.token_ids:
                        delta = replace(delta, token_ids=(first_token,))
                    first = False
                    yield delta
        finally:
            if inner is not None:
                await inner.aclose()
            self.backend.release(room)
            self._slots.append(slot)


class EngineClient:
    """InstanceClient-shaped in-process transport while D's HTTP client remains a stub."""

    def __init__(self, engine):
        self.engine = engine
        self.requests: list[EngineRequest] = []
        self.aborts = []

    async def server_info(self):
        return self.engine.info, self.engine.load()

    def generate(self, request):
        self.requests.append(request)
        return self.engine.generate(request)

    async def abort(self, request_id):
        self.aborts.append(request_id)
        return await self.engine.abort(request_id)
