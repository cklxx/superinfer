"""G6, black-box: `python -m superinfer.server --engine mpk --model <V4.1 dir>` as a real process on the CPU adapter,
over real HTTP. The checkpoint is the tiny 4-layer synthetic one, every weight seeded random.

- one /generate returns prompt-dependent ids, and the same prompt returns the same ids again;
- `--mpk-ranks 8` (the (8, 8, 8) cut in process) and `--mpk-pipeline-ranks 2` (two rank processes) serve exactly the
  single-rank ids;
- a pipeline rank process killed from outside fails the next request (500) and /health names the dead rank, at once;
- a world the plan does not divide stops startup with the shard's reason (exit 3); `--mpk-ranks` with
  `--mpk-pipeline-ranks` is refused on the command line (exit 2).
SUPERINFER_MPK_RUNTIME=cpu keeps a device node on the CPU adapter too.
"""

from __future__ import annotations

import contextlib
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
import pytest

from superinfer.mpk.builders import weights

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = ([7, 8], [20], [5])
CUT = {"o_groups": 8}  # tiny: one head and one o_group per rank, 1 of 8 experts


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    root = tmp_path_factory.mktemp("v41")
    return {"plain": weights.write_synthetic(root / "plain", layers=4, tiny=True),  # o_groups 2
            "cut": weights.write_synthetic(root / "cut", layers=4, tiny=True, widths=CUT)}


def _port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _command(model: Path, *extra: str, port: int = 0) -> list[str]:
    return [sys.executable, "-m", "superinfer.server", "--engine", "mpk", "--model", str(model),
            "--max-model-len", "512", "--host", "127.0.0.1", "--port", str(port), *extra]


@contextlib.contextmanager
def serve(model: Path, *extra: str):
    """The server process and an HTTP client to it, once /health is 200; the server is always killed."""
    port = _port()
    log = tempfile.TemporaryFile("w+")
    proc = subprocess.Popen(_command(model, *extra, port=port), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                            text=True, env={**os.environ, "SUPERINFER_MPK_RUNTIME": "cpu"})
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=60) as client:
            deadline = time.monotonic() + 120
            while True:
                if proc.poll() is not None:
                    log.seek(0)
                    raise AssertionError(f"the server exited {proc.returncode}: {log.read()[-2000:]}")
                try:
                    if client.get("/health").status_code == 200:
                        break
                except httpx.TransportError:
                    pass
                assert time.monotonic() < deadline, "the server did not answer /health in 120 s"
                time.sleep(0.25)
            yield client, proc
    finally:
        proc.kill()
        proc.wait()
        log.close()


def generate(client: httpx.Client, prompt: list[int]) -> list[int]:
    response = client.post("/generate", json={"input_ids": prompt, "sampling": {"max_new_tokens": 4}})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["usage"]["prompt_tokens"] == len(prompt)
    assert body["usage"]["completion_tokens"] == len(body["output_ids"]) and body["output_ids"]
    return body["output_ids"]


@pytest.mark.portable
def test_one_request_returns_prompt_dependent_ids_and_repeats_them(checkpoints):
    with serve(checkpoints["plain"]) as (client, _):
        first = [generate(client, p) for p in PROMPTS]
        again = [generate(client, p) for p in PROMPTS]
    assert first == again
    assert len({tuple(ids) for ids in first}) == len(PROMPTS), first


@pytest.mark.portable
@pytest.mark.parametrize("ranks", [("--mpk-ranks", "8"), ("--mpk-pipeline-ranks", "2")])
def test_ranks_serve_the_single_rank_ids(checkpoints, ranks):
    with serve(checkpoints["cut"]) as (client, _):
        want = [generate(client, p) for p in PROMPTS]
    with serve(checkpoints["cut"], *ranks) as (client, _):
        assert [generate(client, p) for p in PROMPTS] == want


def _rank_processes(pid: int) -> list[int]:
    """The server's multiprocessing rank children, in start order (the resource tracker is not a rank)."""
    ranks = []
    for child in subprocess.run(["pgrep", "-P", str(pid)], capture_output=True, text=True).stdout.split():
        if "spawn_main" in Path(f"/proc/{child}/cmdline").read_text():
            ranks.append(int(child))
    return sorted(ranks)


@pytest.mark.portable
@pytest.mark.parametrize("victim", [0, 1])
def test_a_killed_pipeline_rank_fails_the_request_and_health_names_it(checkpoints, victim):
    with serve(checkpoints["cut"], "--mpk-pipeline-ranks", "2") as (client, proc):
        generate(client, PROMPTS[0])
        ranks = _rank_processes(proc.pid)
        assert len(ranks) == 2, ranks
        os.kill(ranks[victim], signal.SIGKILL)
        response = client.post("/generate", json={"input_ids": PROMPTS[1], "sampling": {"max_new_tokens": 4}},
                               timeout=30)  # a hang is the failure this guards against
        assert response.status_code == 500, response.text
        health = client.get("/health")
    assert health.status_code == 503 and health.json()["status"] == "failed", health.text
    assert f"(pid {ranks[victim]}) died" in health.json()["detail"], health.text


@pytest.mark.portable
def test_an_uneven_world_stops_startup_with_the_shard_reason(checkpoints):
    done = subprocess.run(_command(checkpoints["plain"], "--mpk-ranks", "8"), cwd=ROOT, capture_output=True, text=True,
                          timeout=120, env={**os.environ, "SUPERINFER_MPK_RUNTIME": "cpu"})
    assert done.returncode == 3, done.stdout + done.stderr
    assert "world=8: o_groups=2 is not divisible by 8, so the ranks cannot hold equal cuts" in done.stderr


@pytest.mark.portable
def test_tp_ranks_and_pipeline_ranks_are_exclusive(checkpoints):
    done = subprocess.run(_command(checkpoints["plain"], "--mpk-ranks", "2", "--mpk-pipeline-ranks", "2"),
                          cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert done.returncode == 2 and "--mpk-ranks and --mpk-pipeline-ranks are exclusive" in done.stderr
