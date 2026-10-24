"""Real process fault fixtures. No cross-process KV transport is implemented here."""

from __future__ import annotations

import asyncio
import ctypes
import json
import os
import sys
import time
import traceback

from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

from superinfer.disagg.transfer import KVExport, KVImport, KVLayout, LoopbackTransfer

app = FastAPI()


@app.get("/health")
async def health():
    return {"status": "ready"}


@app.post("/generate")
async def generate(request: Request):
    body = await request.json()
    assert body["disaggregation"]["room"] >= 0
    request_id = request.headers["X-Request-Id"]

    async def stream():
        yield "data: " + json.dumps({"request_id": request_id, "token_ids": [17]}) + "\n\n"
        await asyncio.Event().wait()

    return StreamingResponse(stream(), media_type="text/event-stream")


def crash_probe(role: str) -> None:
    """Fork a registry snapshot; reap its real owner before polling from the survivor.

    Host arenas/registry are copied by fork, never sent between processes. In particular,
    this tests PID reclamation of inherited descriptors, not operating native PD.
    """
    def arena():
        buffer = ctypes.create_string_buffer(16)
        backend = LoopbackTransfer()
        backend.register(KVLayout(8, 2, 0, 0, (ctypes.addressof(buffer),), "v1:probe:fp16:8"))
        return backend, buffer

    victim, victim_buffer = arena()
    if role == "prefill":
        victim.publish(KVExport(71, "probe", (0,), None, 1, 17, "v1:probe:fp16:8"))
    read_fd, write_fd = os.pipe()
    if os.fork():
        os.close(write_fd)
        assert os.read(read_fd, 1) == b"R"
        os._exit(0)
    os.close(read_fd)
    try:
        survivor, survivor_buffer = arena()
        source, target = (victim, survivor) if role == "prefill" else (survivor, victim)
        if role == "decode":
            source.publish(KVExport(71, "probe", (0,), None, 1, 17, "v1:probe:fp16:8"))
        target.pull(source.endpoint, KVImport(71, "probe", (0,), None))
        assert target.poll(71).value == "pending"
        os.write(write_fd, b"R")
        os.close(write_fd)
        deadline = time.monotonic() + 5
        while victim._alive(victim._owner_pid) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not victim._alive(victim._owner_pid)
        states = [survivor.poll(71).value, victim.poll(71).value]
        codes = [survivor._rooms[71].error_code, victim._rooms[71].error_code]
        assert victim_buffer.raw == survivor_buffer.raw == bytes(16)
        print(json.dumps({"states": states, "codes": codes}), flush=True)
    except BaseException:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    os._exit(0)


if __name__ == "__main__":
    crash_probe(sys.argv[1])
