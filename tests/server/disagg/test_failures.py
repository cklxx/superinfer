from __future__ import annotations

import asyncio
import contextlib
import json
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import replace

import httpx
import pytest
from fastapi.testclient import TestClient

from superinfer.disagg import orchestrate
from superinfer.disagg._lifecycle import PDError
from superinfer.disagg.orchestrate import run_pd
from superinfer.engine.stub import StubEngine
from superinfer.engine.types import EngineRole, TokenDelta
from superinfer.models.registry import ModelFamily, spec_for
from superinfer.models.tokenizer import ByteTokenizer
from superinfer.router.client import InstanceClient
from superinfer.server.app import create_app
from tests.server.disagg.stub_roles import EngineClient, RoleStub
from tests.server.disagg.test_orchestrate import ScriptClient, collect, request, stall, success


@pytest.mark.parametrize("role", ["prefill", "decode"])
def test_dead_owner_pid_fails_inherited_registry_rooms(role):
    process = subprocess.Popen(
        [sys.executable, "-m", "tests.server.disagg.process_peer", role],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        # Reap the owner, otherwise kill(pid, 0) also sees its zombie as present.
        assert process.wait(timeout=5) == 0
        stdout, stderr = process.communicate(timeout=7)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)
    assert stdout, stderr
    result = json.loads(stdout)
    assert result == {"states": ["failed", "failed"], "codes": ["PD_OWNER_DEAD", "PD_OWNER_DEAD"]}
    assert "PD_OWNER_DEAD" in stderr


@contextlib.contextmanager
def decode_process():
    with socket.socket() as listener, tempfile.TemporaryFile() as log:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        process = subprocess.Popen([
            sys.executable, "-m", "uvicorn", "tests.server.disagg.process_peer:app",
            "--fd", str(listener.fileno()), "--log-level", "warning",
        ], pass_fds=(listener.fileno(),), stdout=log, stderr=log)
        listener.close()
        try:
            deadline = time.monotonic() + 5
            with httpx.Client(timeout=0.2, trust_env=False) as client:
                while time.monotonic() < deadline and process.poll() is None:
                    try:
                        if client.get(url + "/health").status_code == 200:
                            break
                    except httpx.HTTPError:
                        pass
                    time.sleep(0.02)
                else:
                    log.seek(0)
                    raise AssertionError(log.read().decode())
            yield process, url
        finally:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=5)


def test_real_decode_process_death_mid_stream_reclaims_request(monkeypatch):
    monkeypatch.setenv("SUPERINFER_PD_ROOM_TIMEOUT_S", "2")

    async def check(process, url):
        prefill = EngineClient(RoleStub(EngineRole.PREFILL))
        decode = InstanceClient(url, 0.5)
        baseline = set(orchestrate._active_rooms)
        stream = run_pd(request(), prefill, decode)
        try:
            delta = await asyncio.wait_for(anext(stream), 2)
            assert delta.token_ids == (17,) and not delta.finished
            room = prefill.requests[0].disagg.room
            assert room in orchestrate._active_rooms
            process.kill()  # Real SIGKILL of the process owning the active HTTP/SSE stream.
            process.wait(timeout=5)
            with pytest.raises(PDError) as error:
                await asyncio.wait_for(anext(stream), 2)
            assert error.value.code == "PD_DECODE_FAILED"
            assert prefill.aborts == ["r"]
            assert prefill.engine._slots and len(prefill.engine._slots) == 32
            assert prefill.engine.load().num_running == 0
            assert prefill.engine.backend._released[room].released
            assert prefill.engine.backend._released[room].state.value == "failed"
            assert orchestrate._active_rooms == baseline
        finally:
            await stream.aclose()
            await decode.close()

    with decode_process() as (process, url):
        asyncio.run(check(process, url))


@pytest.mark.parametrize("phase", ["discovery", "unpublished", "after_delta", "prefill_terminal"])
def test_room_deadline_bounds_stalls(monkeypatch, phase):
    monkeypatch.setenv("SUPERINFER_PD_ROOM_TIMEOUT_S", "0.03")

    async def check():
        prefill = ScriptClient(EngineRole.PREFILL, stall)
        decode = ScriptClient(EngineRole.DECODE, success if phase == "prefill_terminal" else stall)
        if phase == "discovery":
            async def stuck_info():
                await asyncio.Event().wait()
            prefill.server_info = stuck_info
        if phase == "after_delta":
            async def partial(item):
                yield TokenDelta(item.request_id, (17,))
                await asyncio.Event().wait()
            decode.script = partial
        baseline = set(orchestrate._active_rooms)
        stream = run_pd(request(), prefill, decode)
        if phase == "after_delta":
            assert not (await anext(stream)).finished
        with pytest.raises(PDError) as error:
            await asyncio.wait_for(collect(stream), 0.5)
        assert error.value.code == "PD_ROOM_DEADLINE"
        assert prefill.aborts == decode.aborts == ["r"]
        assert orchestrate._active_rooms == baseline
        if phase != "discovery":
            assert prefill.closed and decode.closed
    asyncio.run(check())


def test_cleanup_deadline_does_not_leak_router_room(monkeypatch, caplog):
    monkeypatch.setenv("SUPERINFER_PD_ROOM_TIMEOUT_S", "0.02")
    monkeypatch.setenv("SUPERINFER_PD_CLEANUP_TIMEOUT_S", "0.02")

    async def stuck_abort(request_id):
        await asyncio.Event().wait()

    async def check():
        prefill = ScriptClient(EngineRole.PREFILL, stall)
        decode = ScriptClient(EngineRole.DECODE, stall)
        prefill.abort = decode.abort = stuck_abort
        baseline = set(orchestrate._active_rooms)
        with pytest.raises(PDError, match="PD_ROOM_DEADLINE"):
            await asyncio.wait_for(collect(run_pd(request(), prefill, decode)), 0.5)
        assert orchestrate._active_rooms == baseline
        assert "PD_CLEANUP_TIMEOUT" in caplog.text
    asyncio.run(check())


def test_hung_abort_does_not_prevent_stream_release(monkeypatch, caplog):
    monkeypatch.setenv("SUPERINFER_PD_CLEANUP_TIMEOUT_S", "0.02")

    async def stuck_abort(request_id):
        await asyncio.Event().wait()

    async def broken(item):
        yield TokenDelta(item.request_id, (17,))
        raise OSError("decode disconnected")

    async def check():
        prefill = EngineClient(RoleStub(EngineRole.PREFILL))
        decode = ScriptClient(EngineRole.DECODE, broken)
        prefill.abort = decode.abort = stuck_abort
        stream = run_pd(request(), prefill, decode)
        await anext(stream)
        with pytest.raises(PDError, match="PD_DECODE_FAILED"):
            await asyncio.wait_for(anext(stream), 0.5)
        room = prefill.requests[0].disagg.room
        assert prefill.engine.backend._released[room].released
        assert len(prefill.engine._slots) == 32
        assert room not in orchestrate._active_rooms
        assert decode.closed
        assert "PD_CLEANUP_TIMEOUT" in caplog.text
    asyncio.run(check())


@pytest.mark.parametrize("name", ["deepinfer", "stub"])
def test_server_info_declares_no_deployment_disagg_capability(name):
    engine = StubEngine()
    engine._info = replace(engine.info, engine=name)
    app = create_app(engine, ByteTokenizer(), spec_for(ModelFamily.DEEPSEEK_V4_1))
    with TestClient(app) as client:
        body = client.get("/server_info").json()
    assert body["disagg"] is False
    assert body["disagg_reason"]
    if name == "deepinfer":
        assert body["disagg_reason"] == (
            "DeepInfer PD requires the native KV layout and first-token metadata bridge (C-2)"
        )
    else:
        assert "same-process host loopback" in body["disagg_reason"]
