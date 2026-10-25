from __future__ import annotations

import socket
import subprocess
import sys
import time
from pathlib import Path

# The console-script pytest entry point does not add this uninstalled source tree.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import httpx
import pytest
from fastapi.testclient import TestClient

from superinfer.server.app import create_app
from superinfer.server.args import ServerArgs
from superinfer.server.launch import build_runtime


@pytest.fixture
def client():
    runtime = build_runtime(ServerArgs(engine="stub", served_model_name="stub-model"))
    with TestClient(create_app(runtime.engine, runtime.tokenizer, runtime.spec)) as client:
        yield client


@pytest.fixture
def live_server():
    # Inherit the listening socket so another process cannot race for the port.
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        code = '''
import sys, uvicorn
from superinfer.engine.stub import StubEngine
from superinfer.models.registry import ModelFamily, spec_for
from superinfer.models.tokenizer import ByteTokenizer
from superinfer.server.app import create_app
app = create_app(StubEngine(step_delay_s=0.02), ByteTokenizer(), spec_for(ModelFamily.DEEPSEEK_V4_1))
uvicorn.run(app, fd=int(sys.argv[1]), log_level="error")
'''
        process = subprocess.Popen([sys.executable, "-c", code, str(listener.fileno())],
                                   pass_fds=(listener.fileno(),), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=5, trust_env=False) as client:
                deadline = time.monotonic() + 10
                while True:
                    if process.poll() is not None:
                        pytest.fail("test HTTP server exited: " + process.stderr.read().decode())
                    try:
                        if client.get("/health").status_code == 200:
                            break
                    except httpx.TransportError:
                        pass
                    assert time.monotonic() < deadline, "test HTTP server did not become ready"
                    time.sleep(0.02)
                yield client
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            process.stderr.close()
