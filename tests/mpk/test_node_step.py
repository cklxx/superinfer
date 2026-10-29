"""Public owned-step CLI checks: real setsid/fork/ports, synthetic nvidia-smi boundary; no CUDA."""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/node_step.py"


def wait_for(predicate: Callable[[], bool], seconds: float = 5) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("condition did not become true")


def running(pid: int) -> bool:
    path = Path(f"/proc/{pid}/stat")
    try:
        return path.read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


@pytest.mark.parametrize("ending", ["timeout", "normal", "failure", "term", "int", "hup", "kill"])
def test_setsid_orphan_is_reaped_without_touching_external_sentinel(tmp_path: Path, ending: str) -> None:
    marker = tmp_path / "descendant.pid"
    log = tmp_path / "step.log"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    # Child creates a new session, double-forks, then holds a port and ignores TERM.
    detached = """
import os,signal,socket,sys,time
from pathlib import Path
os.setsid()
if os.fork(): os._exit(0)
signal.signal(signal.SIGTERM,signal.SIG_IGN)
s=socket.socket(); s.bind(('127.0.0.1',int(sys.argv[2]))); s.listen()
marker=Path(sys.argv[1]); pending=marker.with_suffix('.pending')
pending.write_text(str(os.getpid())); os.replace(pending,marker)
time.sleep(60)
"""
    command = """
import subprocess,sys,time
from pathlib import Path
p=subprocess.Popen([sys.executable,'-c',sys.argv[1],sys.argv[2],sys.argv[3]])
while not Path(sys.argv[2]).exists(): time.sleep(.01)
if sys.argv[4] in ('normal','failure'):
    print('CHILD: PASS before exit',flush=True)
    sys.exit(7 if sys.argv[4]=='failure' else 0)
time.sleep(60)
"""
    sentinel = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    proc = None
    try:
        with log.open("w") as output:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--timeout",
                    "1",
                    "--",
                    sys.executable,
                    "-c",
                    command,
                    detached,
                    str(marker),
                    str(port),
                    ending,
                ],
                stdout=output,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            wait_for(marker.exists)
            descendant = int(marker.read_text())
            signals = {"term": signal.SIGTERM, "int": signal.SIGINT, "hup": signal.SIGHUP, "kill": signal.SIGKILL}
            if ending in signals:
                proc.send_signal(signals[ending])
            rc = proc.wait(timeout=8)
            wait_for(lambda: not running(descendant))
        assert rc == {"timeout": 124, "normal": 0, "failure": 7, "term": 143, "int": 130, "hup": 129, "kill": -9}[ending], log.read_text()
        assert sentinel.poll() is None, "unrelated process was killed"
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", port))
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()
        if marker.exists():
            pid = int(marker.read_text())
            if running(pid):
                os.kill(pid, signal.SIGKILL)  # only our explicitly recorded fixture process
        sentinel.terminate()
        sentinel.wait()


@pytest.mark.parametrize("case", ["idle", "busy", "query-error", "malformed", "no-gpus", "port-busy"])
def test_idle_gate_fails_closed_before_command_launch(tmp_path: Path, case: str) -> None:
    tool = tmp_path / "nvidia-smi"
    tool.write_text(f"""#!{sys.executable}
import sys
case={case!r}
if '--query-gpu=uuid' in sys.argv:
    if case!='no-gpus': print('GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee')
else:
    if case=='query-error': sys.exit(9)
    if case=='busy': print('12345')
    if case=='malformed': print('not-a-pid')
""")
    tool.chmod(0o755)
    marker = tmp_path / "launched"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        if case == "port-busy":
            sock.listen()
        else:
            sock.close()
        done = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--timeout",
                "5",
                "--gpu-idle",
                "--port",
                str(port),
                "--",
                sys.executable,
                "-c",
                "import pathlib,sys; pathlib.Path(sys.argv[1]).touch()",
                str(marker),
            ],
            env=dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}"),
            capture_output=True,
            text=True,
            timeout=10,
        )
    assert (done.returncode == 0) == (case == "idle"), done.stdout + done.stderr
    assert marker.exists() == (case == "idle"), done.stdout + done.stderr
    if case == "busy":
        assert "12345" in done.stderr
    if case == "port-busy":
        assert f"port {port}" in done.stderr
