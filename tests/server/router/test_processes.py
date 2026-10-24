"""Real stub + router subprocess coverage; native handlers remain owned by A."""
from __future__ import annotations

import asyncio
import contextlib
import socket
import subprocess
import sys
import tempfile
import time

import httpx
import pytest

from superinfer.router.client import InstanceClient
from superinfer.server.args import ServerArgs
from superinfer.server.launch import _build_router


class ServerProcess:
    def __init__(self, *args):
        # Bind port 0, then hand that free port to the child. Retry the whole
        # startup on the rare race in which another process acquires it first.
        self.args = args
        self.process = None
        self.log = tempfile.TemporaryFile(mode="w+")
        for _ in range(3):
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                port = listener.getsockname()[1]
            self.url = f"http://127.0.0.1:{port}"
            self.process = subprocess.Popen(
                [sys.executable, "-m", "superinfer.server", "--port", str(port), "--log-level", "warning", *args],
                stdout=self.log, stderr=self.log,
            )
            deadline = time.monotonic() + 10
            with httpx.Client(timeout=0.5, trust_env=False) as client:
                while self.process.poll() is None and time.monotonic() < deadline:
                    try:
                        if client.get(self.url + "/health").status_code == 200:
                            return
                    except httpx.HTTPError:
                        pass
                    time.sleep(0.025)
            self.stop()
            self.log.seek(0)
            output = self.log.read()
            if "address already in use" not in output.lower():
                self.log.close()
                raise AssertionError(f"server failed to start: {args}\n{output}")
        self.log.close()
        raise AssertionError("unable to reserve a free server port")

    def stop(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)

    def close(self):
        self.stop()
        self.log.close()


@contextlib.contextmanager
def cluster(pd=False):
    with contextlib.ExitStack() as stack:
        def start(*args):
            server = ServerProcess(*args)
            stack.callback(server.close)
            return server
        backend_a = start("--engine", "stub", "--model", "routed-model", "--max-model-len", "64",
                          "--role", "prefill" if pd else "unified")
        backend_b = start("--engine", "stub", "--model", "routed-model", "--max-model-len", "64",
                          "--role", "decode" if pd else "unified")
        pool_args = ("--prefill-backends", backend_a.url, "--decode-backends", backend_b.url) if pd else (
            "--unified-backends", backend_a.url + "," + backend_b.url)
        proxy = start("--engine", "router", *pool_args)
        yield backend_a, backend_b, proxy


@pytest.mark.parametrize("pd", [False, True], ids=["unified", "pd"])
def test_real_router_info_health_models_and_instance_client(pd):
    with cluster(pd) as (a, b, proxy), httpx.Client(timeout=2, trust_env=False) as client:
        response = client.get(proxy.url + "/health", headers={"X-Request-Id": "through-router"})
        assert response.status_code == 200
        assert response.headers["X-Request-Id"] == "through-router"
        assert response.json() == {"status": "ready", "detail": ""}
        body = client.get(proxy.url + "/server_info").json()
        assert body["engine"] == "router" and body["role"] == "router"
        assert body["model_id"] == "routed-model" and body["model_family"] == "deepseek_v4_1"
        assert body["max_model_len"] == 64 and body["load"]["num_running"] == 0
        models = client.get(proxy.url + "/v1/models").json()
        assert models["object"] == "list"
        assert models["data"][0]["id"] == "routed-model"
        assert models["data"][0]["max_model_len"] == 64

        async def verify_client():
            instance = InstanceClient(proxy.url, 2)
            try:
                assert await instance.healthy()
                info, load = await instance.server_info()
                assert info.model_id == "routed-model" and info.engine == "router"
                assert load.num_running == 0
            finally:
                await instance.close()
        asyncio.run(verify_client())


def wait_for_health(client, url, status):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        response = client.get(url + "/health")
        if response.status_code == status:
            return response
        time.sleep(0.025)
    raise AssertionError(f"health did not reach {status}: {response.text}")


def test_real_backend_death_leaves_unified_router_healthy():
    with cluster() as (a, b, proxy), httpx.Client(timeout=2, trust_env=False) as client:
        a.process.kill()
        a.process.wait(timeout=5)
        # Give the polling loop time to observe the death before asserting READY.
        time.sleep(0.6)
        assert client.get(proxy.url + "/health").status_code == 200
        assert client.get(proxy.url + "/v1/models").json()["data"][0]["id"] == "routed-model"
        b.stop()
        assert wait_for_health(client, proxy.url, 503).json()["status"] == "failed"


def test_real_pd_requires_both_roles_healthy():
    with cluster(pd=True) as (a, b, proxy), httpx.Client(timeout=2, trust_env=False) as client:
        a.stop()
        assert wait_for_health(client, proxy.url, 503).json()["status"] == "failed"


def test_build_router_discovers_stub_tokenizer_without_network_model_load():
    server = ServerProcess("--engine", "stub", "--model", "an-alias-not-an-hf-repo")
    try:
        runtime = _build_router(ServerArgs(engine="router", unified_backends=(server.url,)))
        assert runtime.tokenizer.encode("abc", add_special_tokens=False) == [97, 98, 99]
        assert runtime.spec.family.value == "deepseek_v4_1"
        asyncio.run(runtime.engine.shutdown())
        with pytest.raises(ValueError, match="model-family"):
            _build_router(ServerArgs(engine="router", unified_backends=(server.url,), model_family="kimi_k3"))
    finally:
        server.close()
