# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU-less rehearsal of the generated remote script in ubuntu:24.04.

The container gets fake vllm and nvidia-smi shims and a fixture repo; the remote
script's own control flow (step ordering, exit codes, STATUS, traps, evidence) is
what runs. Skips when docker is unavailable.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
LAUNCHER = REPO / "scripts/aa-session-sxm.sh"
IMAGE = "aa-session-rehearsal:test"

DOCKERFILE = """\
FROM ubuntu:24.04
# Keep an interpreter in /opt, off the default PATH: the remote must not use
# python3 before its setup block (or the venv shim) puts it on PATH.
RUN apt-get update -qq \\
    && apt-get install -y -qq python3 curl procps ca-certificates gzip \\
    && mkdir -p /opt/py/bin \\
    && ln -s /usr/bin/python3.12 /opt/py/bin/python3 \\
    && rm -f /usr/bin/python3 \\
    && rm -rf /var/lib/apt/lists/*
"""

NODE_CHECK = """\
#!/usr/bin/env bash
echo "overlay: rehearsal"
echo "ALIGN-NODE PASS"
"""

STEP = """\
import os, sys, time

out = sys.argv[sys.argv.index("--out") + 1]
os.makedirs(out, exist_ok=True)
name = os.path.basename(os.path.dirname(os.path.abspath(__file__)))
open(os.path.join(out, "summary.json"), "w").write(
    '{{"ok": true, "endpoint_error_rate": 0.0, "failed_sessions": 0}}\\n'
)
print("{tag}: rehearsal")
if os.environ.get("AA_STEP_SLEEP"):
    time.sleep(float(os.environ["AA_STEP_SLEEP"]))
sys.exit(1 if os.environ.get("AA_STEP_FAIL") == "{fail}" else 0)
"""

SUITE = """\
import json, os, sys, time

argv = sys.argv


def value(flag):
    return argv[argv.index(flag) + 1] if flag in argv else None


problems = []
if value("--profile") != "aa":
    problems.append(f"--profile={value('--profile')}")
if value("--concurrency") != "1,10":
    problems.append(f"--concurrency={value('--concurrency')}")
if value("--price-profile") != "deepseek-v4.1-flash-1017":
    problems.append(f"--price-profile={value('--price-profile')}")
if value("--max-error-rate") != "0.01":
    problems.append(f"--max-error-rate={value('--max-error-rate')}")
for flag in ("--suite", "--root", "--url", "--model"):
    if flag not in argv:
        problems.append(f"missing {flag}")
if problems:
    print("SUITE-ARGS: FAIL " + ",".join(problems))
    sys.exit(2)
print("SUITE-ARGS: PASS")
out = argv[argv.index("--out") + 1]
os.makedirs(out, exist_ok=True)
open(os.path.join(out, "summary.json"), "w").write('{{"ok": true}}\\n')
if os.environ.get("AA_SUITE_NOT_RUN"):
    print("SUITE: workload=math concurrency=1 NOT-RUN reason=fixture")
    sys.exit(0)
if os.environ.get("AA_SUITE_HIGH_RATE"):
    print("SUITE: workload=math concurrency=1 error_rate=0.5")
    sys.exit(3)
with open(value("--suite")) as handle:
    suite = json.load(handle)
for workload in suite["workloads"]:
    for concurrency in ("1", "10"):
        print(
            f"SUITE: workload={workload['name']} concurrency={concurrency} "
            "accuracy_all=1.0000 error_rate=0.0"
        )
if os.environ.get("AA_STEP_SLEEP"):
    time.sleep(float(os.environ["AA_STEP_SLEEP"]))
sys.exit(1 if os.environ.get("AA_STEP_FAIL") == "suite" else 0)
"""

REPLAY = """\
import json, os, sys, time

argv = sys.argv


def value(flag):
    return argv[argv.index(flag) + 1] if flag in argv else None


if value("--max-error-rate") != "0.01":
    print("REPLAY-ARGS: FAIL max-error-rate")
    sys.exit(2)
if value("--mode") != "closed-loop":
    print("REPLAY-ARGS: FAIL mode")
    sys.exit(2)
out = argv[argv.index("--out") + 1]
os.makedirs(out, exist_ok=True)
if os.environ.get("AA_REPLAY_HIGH_RATE"):
    sys.exit(3)
client = 0.01 if os.environ.get("AA_REPLAY_CLIENT_INVALID") else 0.0
with open(os.path.join(out, "summary.json"), "w") as handle:
    json.dump(
        {
            "endpoint_error_rate": 0.0,
            "client_invalid_rate": client,
            "failed_sessions": 0,
        },
        handle,
    )
print(
    "AA-SHAPED: replay endpoint_error_rate=0.0000 "
    "failed_sessions=0 MEASURED(run=rehearsal)"
)
if os.environ.get("AA_STEP_SLEEP"):
    time.sleep(float(os.environ["AA_STEP_SLEEP"]))
sys.exit(1 if os.environ.get("AA_STEP_FAIL") == "replay" else 0)
"""

SWEEP = """\
import os, sys, time

out = sys.argv[sys.argv.index("--out") + 1]
os.makedirs(out, exist_ok=True)
open(os.path.join(out, "summary.json"), "w").write(
    '{{"ok": true, "endpoint_error_rate": 0.0, "failed_sessions": 0}}\\n'
)
print("SWEEP-RUN: PASS")
print("AA-CELL: workload=1k cell=aa-1k-c1 concurrency=1 requests=32")
if os.environ.get("AA_STEP_SLEEP"):
    time.sleep(float(os.environ["AA_STEP_SLEEP"]))
sys.exit(1 if os.environ.get("AA_STEP_FAIL") == "sweep" else 0)
"""

VLLM = """\
#!/usr/bin/env bash
if [ "${1:-}" = serve ]; then
  exec python3 - <<'PY'
from http.server import BaseHTTPRequestHandler, HTTPServer

class H(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"ok")

    def log_message(self, *args):
        pass

HTTPServer(("127.0.0.1", 8000), H).serve_forever()
PY
fi
echo "vllm shim: $*" >&2
exit 0
"""

NVIDIA_SMI = """\
#!/bin/sh
echo "NVIDIA H200, 580.00, 143771MiB"
"""


def docker_available() -> bool:
    if shutil.which("docker") is None:
        return False
    return (
        subprocess.run(["docker", "info"], capture_output=True, timeout=60).returncode
        == 0
    )


pytestmark = pytest.mark.skipif(not docker_available(), reason="docker unavailable")


@pytest.fixture(scope="session")
def rehearsal_image(tmp_path_factory):
    build = tmp_path_factory.mktemp("aa-rehearsal-image")
    (build / "Dockerfile").write_text(DOCKERFILE)
    result = subprocess.run(
        [
            "docker",
            "build",
            "-q",
            "-t",
            IMAGE,
            "-f",
            str(build / "Dockerfile"),
            str(build),
        ],
        capture_output=True,
        text=True,
        timeout=600,
    )
    if result.returncode != 0:
        pytest.skip(f"cannot build the rehearsal image: {result.stderr[-400:]}")
    return IMAGE


@pytest.fixture
def work(tmp_path, rehearsal_image):
    root = tmp_path
    repo = root / "repo"
    (repo / "superinfer/align").mkdir(parents=True)
    (repo / "tools/benchsuite").mkdir(parents=True)
    (repo / "tools/sweep").mkdir(parents=True)
    (repo / "superinfer/align/node_check.sh").write_text(NODE_CHECK)
    (repo / "superinfer/pins.yaml").write_text(
        "model:\n  id: test-model\n  revision: deadbeef\n"
    )
    (repo / "tools/benchsuite/run_suite.py").write_text(SUITE)
    (repo / "tools/benchsuite/replay_traces.py").write_text(REPLAY)
    (repo / "tools/benchsuite/suite.json").write_text(
        '{"workloads": [{"name": "math"}, {"name": "science"}]}\n'
    )
    (repo / "tools/sweep/run_plan.py").write_text(SWEEP)
    (repo / "tools/sweep/plan.json").write_text('{"self_destruct": true}\n')
    venv_bin = root / "venv/bin"
    venv_bin.mkdir(parents=True)
    (venv_bin / "python").symlink_to("/opt/py/bin/python3")
    (venv_bin / "python3").symlink_to("/opt/py/bin/python3")
    (venv_bin / "vllm").write_text(VLLM)
    (venv_bin / "vllm").chmod(0o755)
    shims = root / "shims"
    shims.mkdir()
    (shims / "nvidia-smi").write_text(NVIDIA_SMI)
    (shims / "nvidia-smi").chmod(0o755)
    data = root / "data"
    data.mkdir()
    (data / "tokenizer.json").write_text("{}\n")
    remote = subprocess.run(
        ["bash", str(LAUNCHER), "--print-remote"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert remote.returncode == 0, remote.stderr
    (data / "run-remote.sh").write_text(remote.stdout)
    return SimpleNamespace(root=root, data=data, venv=venv_bin, shims=shims)


def docker_env(work: SimpleNamespace, **extra: str) -> list[str]:
    default_path = (
        "/w/shims:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
    )
    values = {
        "PATH": default_path,
        "AA_SKIP_SETUP": "1",
        "AA_SKIP_WEIGHTS": "1",
        "AA_REPO": "/w/repo",
        "AA_OUT": "/data/tmp",
        "AA_EVIDENCE": "/data/evidence",
        "AA_MODEL_ID": "test-model",
        "AA_MODEL_REV": "deadbeef",
        "VENV_PY": "/w/venv/bin/python",
        "AA_PULLED_TRIES": "0",
        "AA_HEALTH_TRIES": "20",
        "AA_FAKE": "1",
    }
    values.update(extra)
    args: list[str] = []
    for key, value in values.items():
        args += ["-e", f"{key}={value}"]
    return args


def run_remote(
    work: SimpleNamespace, extra: dict | None = None, timeout: int = 180
) -> subprocess.CompletedProcess:
    command = [
        "docker",
        "run",
        "--rm",
        "-v",
        f"{work.root}:/w",
        "-v",
        f"{work.data}:/data",
        "-w",
        "/w",
        *docker_env(work, **(extra or {})),
        IMAGE,
        "bash",
        "/data/run-remote.sh",
        "rehearsal",
        "c6a7d08e4",
    ]
    return subprocess.run(command, capture_output=True, text=True, timeout=timeout)


def status(work: SimpleNamespace) -> str:
    return (work.data / "STATUS").read_text().strip()


def test_success_orders_steps_and_collects_evidence(work, rehearsal_image):
    result = run_remote(work)
    assert result.returncode == 0, result.stdout + result.stderr
    assert status(work) == "0"
    evidence = work.data / "evidence"
    for rel in (
        "node_check.log",
        "suite/summary.json",
        "sweep/summary.json",
        "agentic-replay/summary.json",
    ):
        assert (evidence / rel).is_file(), rel
    order = [
        result.stdout.index("STEP: node_check PASS"),
        result.stdout.index("STEP: suite PASS"),
        result.stdout.index("STEP: sweep PASS"),
        result.stdout.index("STEP: replay PASS"),
    ]
    assert order == sorted(order)
    assert "REMOTE: DONE" in result.stdout
    assert (work.data / "evidence.tgz").is_file()


def test_a_failed_step_stops_the_run_and_still_collects_evidence(work, rehearsal_image):
    result = run_remote(work, {"AA_STEP_FAIL": "sweep"})
    assert result.returncode != 0
    assert status(work) == "1"
    assert "STEP: sweep FAIL rc=1" in result.stdout
    assert "STEP: replay" not in result.stdout
    evidence = work.data / "evidence"
    assert (evidence / "suite/summary.json").is_file()
    assert (evidence / "sweep/summary.json").is_file()
    assert not (evidence / "agentic-replay").exists()


def test_sigterm_writes_status_143_and_collects_evidence(work, rehearsal_image):
    name = f"aa-rehearsal-term-{os.getpid()}"
    command = [
        "docker",
        "run",
        "-d",
        "--name",
        name,
        "-v",
        f"{work.root}:/w",
        "-v",
        f"{work.data}:/data",
        "-w",
        "/w",
        *docker_env(work, AA_STEP_SLEEP="30"),
        IMAGE,
        "bash",
        "/data/run-remote.sh",
        "rehearsal",
        "c6a7d08e4",
    ]
    container = subprocess.run(command, capture_output=True, text=True, timeout=120)
    assert container.returncode == 0, container.stderr
    try:
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if (work.data / "evidence/suite.log").exists():
                break
            time.sleep(0.5)
        subprocess.run(
            ["docker", "exec", name, "pkill", "-TERM", "-f", "run-remote.sh"],
            check=False,
            timeout=60,
        )
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if (work.data / "STATUS").exists():
                break
            time.sleep(0.5)
        assert status(work) == "143"
        assert (work.data / "evidence/suite.log").is_file()
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=60)


def test_without_nvidia_smi_the_script_fails_closed(work, rehearsal_image):
    env = {
        "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    }
    result = run_remote(work, env)
    assert result.returncode != 0
    assert status(work) == "127"
    assert (work.data / "evidence/git-sha.txt").is_file()


def test_a_not_run_suite_fails_the_session(work, rehearsal_image):
    result = run_remote(work, {"AA_SUITE_NOT_RUN": "1"})
    assert result.returncode != 0
    assert status(work) == "1"
    assert "STEP: suite FAIL reason=NOT-RUN" in result.stdout
    assert not (work.data / "evidence/agentic-replay").exists()


def test_a_high_suite_error_rate_fails_the_session(work, rehearsal_image):
    result = run_remote(work, {"AA_SUITE_HIGH_RATE": "1"})
    assert result.returncode != 0
    assert status(work) == "3"
    assert "STEP: suite FAIL rc=3" in result.stdout
    assert not (work.data / "evidence/agentic-replay").exists()


def test_a_high_replay_error_rate_fails_the_session(work, rehearsal_image):
    result = run_remote(work, {"AA_REPLAY_HIGH_RATE": "1"})
    assert result.returncode != 0
    assert status(work) == "3"
    assert "STEP: replay FAIL rc=3" in result.stdout


def test_a_client_invalid_replay_rate_fails_the_session(work, rehearsal_image):
    result = run_remote(work, {"AA_REPLAY_CLIENT_INVALID": "1"})
    assert result.returncode != 0
    assert status(work) == "1"
    reason = "STEP: replay FAIL reason=endpoint_error_rate_or_client_invalid"
    assert reason in result.stdout
