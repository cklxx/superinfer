"""Linux owned-step runner: survives setsid descendants and death of the public runner.

node_step.py --timeout SECONDS [--gpu-idle] -- COMMAND...
node_step.py --idle-only

A separate-session subreaper owns the command, watches a pidfd for the public runner,
and freezes/kills/reaps its descendants on every exit. No PID-pattern kills or cgroup
assumptions. Requires Linux prctl and libc pidfd APIs; missing support fails before launch.
Killing the guardian itself with SIGKILL cannot be recovered by this process; machine-wide
shutdown/namespace destruction remains the external supervisor's responsibility.
"""

from __future__ import annotations

import argparse
import ctypes
import errno
import os
import re
import select
import signal
import socket
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

LIBC = ctypes.CDLL(None, use_errno=True)


class CleanupError(RuntimeError):
    pass


def pidfd(pid: int) -> int:
    fd = LIBC.pidfd_open(pid, 0)
    if fd < 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(pid))
    return fd


def exited(fd: int) -> bool:
    return bool(select.select([fd], [], [], 0)[0])


def send(fd: int, sig: int) -> None:
    if LIBC.pidfd_send_signal(fd, sig, None, 0) < 0:
        code = ctypes.get_errno()
        if code != errno.ESRCH:
            raise OSError(code, os.strerror(code))


def stat(pid: int) -> tuple[str, int]:
    # comm may contain spaces or parentheses; fields after its last ')' start at state.
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return fields[0], int(fields[1])


def children(pid: int) -> set[int]:
    result = set()
    try:
        tasks = list(Path(f"/proc/{pid}/task").iterdir())
    except FileNotFoundError:
        return result  # exited parent's children will be adopted by the subreaper
    for task in tasks:
        with suppress(FileNotFoundError):  # a thread may exit during enumeration
            result.update(map(int, (task / "children").read_text().split()))
    return result


def cleanup() -> None:
    """Stop parents before enumerating their children; pidfds prevent PID-reuse kills."""
    root = os.getpid()
    deadline = time.monotonic() + 10
    while True:
        while True:
            try:
                pid, _ = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                return
            if pid == 0:
                break
        if time.monotonic() >= deadline:
            raise RuntimeError("owned descendants did not exit within cleanup deadline")
        handles: list[int] = []
        queue = [(pid, root, None) for pid in children(root)]
        seen = set()
        try:
            while queue:
                pid, parent, parent_fd = queue.pop()
                if pid in seen:
                    continue
                seen.add(pid)
                try:
                    fd = pidfd(pid)
                except ProcessLookupError:
                    continue
                try:
                    _, ppid = stat(pid)
                except FileNotFoundError:
                    os.close(fd)
                    continue
                # A stopped parent cannot reap and recycle a child's PID. If it exited,
                # its children are adopted here and discovered on the next root pass.
                if ppid != parent or (parent_fd is not None and exited(parent_fd)):
                    os.close(fd)
                    continue
                handles.append(fd)
                send(fd, signal.SIGSTOP)
                while not exited(fd):
                    try:
                        state, _ = stat(pid)
                    except FileNotFoundError:
                        break
                    if state in ("T", "t", "Z", "X"):
                        break
                    if time.monotonic() >= deadline:
                        raise RuntimeError(f"cannot freeze owned PID {pid}")
                    time.sleep(0.005)
                if not exited(fd):
                    queue.extend((child, pid, fd) for child in children(pid))
        finally:
            errors = []
            for fd in reversed(handles):
                try:
                    send(fd, signal.SIGKILL)
                except OSError as exc:
                    errors.append(str(exc))
                finally:
                    os.close(fd)
            if errors:
                raise RuntimeError(f"cannot kill owned descendants: {errors}")
        time.sleep(0.005)


def idle(port: int, deadline: float | None = None) -> None:
    def query(field: str) -> list[str]:
        limit = 10 if deadline is None else min(10, max(0.001, deadline - time.monotonic()))
        done = subprocess.run(
            ["nvidia-smi", field, "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=limit, check=True
        )
        if done.stderr.strip():
            raise RuntimeError(f"GPU query diagnostics: {done.stderr.strip()}")
        return done.stdout.splitlines()

    gpus = query("--query-gpu=uuid")
    if not gpus or any(not re.fullmatch(r"GPU-[0-9a-fA-F-]+", row.strip()) for row in gpus):
        raise RuntimeError("GPU inventory missing or malformed")
    apps = query("--query-compute-apps=pid")
    if any(not row.strip().isdecimal() or int(row) <= 0 for row in apps):
        raise RuntimeError(f"GPU compute-app query malformed: {apps!r}")
    if apps:
        raise RuntimeError(f"GPU compute applications still active: PIDs {', '.join(apps)}")
    for family, address in ((socket.AF_INET, "0.0.0.0"), (socket.AF_INET6, "::")):
        try:
            with socket.socket(family, socket.SOCK_STREAM) as listener:
                if family == socket.AF_INET6:
                    listener.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
                listener.bind((address, port))
        except OSError as exc:
            if family == socket.AF_INET6 and exc.errno == errno.EAFNOSUPPORT:
                continue
            raise RuntimeError(f"port {port} unavailable at {address}: {exc}") from exc
    print(f"NODE-IDLE: PASS {len(gpus)} GPUs without compute apps; port {port} free (point-in-time check)", flush=True)


def guardian(args: argparse.Namespace, parent_fd: int, control: int) -> int:
    os.setsid()
    # PR_SET_CHILD_SUBREAPER: orphaned double-fork/setsid descendants stay owned here.
    if LIBC.prctl(36, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "PR_SET_CHILD_SUBREAPER failed")
    stopped = 0

    def stop(sig: int, _frame: object) -> None:
        nonlocal stopped
        stopped = sig

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, stop)
    child = None
    rc = 1
    start = time.monotonic()
    try:
        if args.gpu_idle or args.idle_only:
            idle(args.port, None if args.timeout is None else start + args.timeout)
        if args.idle_only:
            return 0
        if args.timeout is not None and time.monotonic() - start >= args.timeout:
            raise RuntimeError("step deadline expired during idle check")
        if exited(parent_fd):
            raise RuntimeError("public runner exited before launch")
        if stopped or select.select([control], [], [], 0)[0]:
            raise RuntimeError("step cancelled before launch")
        child = subprocess.Popen(args.command, start_new_session=True)
        print(f"NODE-STEP: started PID {child.pid}, guardian {os.getpid()}", flush=True)
        while True:
            code = child.poll()
            if code is not None:
                rc = code if code >= 0 else 128 - code
                break
            ready = select.select([parent_fd, control], [], [], 0.02)[0]
            if stopped or ready:
                requested = signal.SIGTERM
                if control in ready:
                    message = os.read(control, 1)
                    if message:
                        requested = message[0]
                rc = 128 + (stopped or requested)
                print("NODE-STEP: cancelled or public runner exited; cleaning owned descendants", flush=True)
                break
            if args.timeout is not None and time.monotonic() - start >= args.timeout:
                rc = 124
                print(f"NODE-STEP: TIMEOUT after {args.timeout:g}s; cleaning owned descendants", flush=True)
                break
        return rc
    finally:
        try:
            cleanup()
        except BaseException as exc:
            raise CleanupError(f"owned cleanup incomplete: {exc}") from exc
        # cleanup reaps the direct command too; don't let Popen warn about it on GC.
        if child is not None and child.returncode is None:
            child.returncode = rc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=float)
    parser.add_argument("--gpu-idle", action="store_true")
    parser.add_argument("--idle-only", action="store_true")
    parser.add_argument("--port", type=int, default=29500)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command[:1] == ["--"]:
        args.command.pop(0)
    if (args.timeout is not None and not 0 < args.timeout < float("inf")) or not 0 < args.port < 65536:
        parser.error("timeout must be positive and finite; port must be 1..65535")
    if bool(args.command) == args.idle_only:
        parser.error("provide a command, or --idle-only without a command")
    try:
        for name in ("pidfd_open", "pidfd_send_signal", "prctl"):
            if not hasattr(LIBC, name):
                raise RuntimeError(f"required libc {name} unavailable")
        signal.signal(signal.SIGCHLD, signal.SIG_DFL)  # retain waitable children even if caller ignored SIGCHLD
        parent_fd = pidfd(os.getpid())
        control_r, control_w = os.pipe()
        result_r, result_w = os.pipe()
        pid = os.fork()
        if pid == 0:
            os.close(control_w)
            os.close(result_r)
            try:
                rc = guardian(args, parent_fd, control_r)
            except BaseException as exc:
                print(f"NODE-STEP: FAIL {exc}", file=sys.stderr, flush=True)
                rc = 125 if isinstance(exc, CleanupError) else 1
            with suppress(BrokenPipeError):  # public runner died; cleanup has still completed
                os.write(result_w, f"{rc}\n".encode())
            os._exit(0)
        os.close(parent_fd)
        os.close(control_r)
        os.close(result_w)
        os.set_blocking(control_w, False)

        def forward(sig: int, _frame: object) -> None:
            with suppress(BlockingIOError, BrokenPipeError):
                os.write(control_w, bytes([sig]))

        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            signal.signal(sig, forward)
        _, status = os.waitpid(pid, 0)
        result = os.read(result_r, 64)
        os.close(result_r)
        os.close(control_w)
        if status != 0 or not result.strip().isdigit():
            raise CleanupError(f"guardian failed without cleanup verdict (wait status {status})")
        return int(result)
    except (OSError, RuntimeError) as exc:
        print(f"NODE-STEP: FAIL {exc}", file=sys.stderr, flush=True)
        return 125 if isinstance(exc, CleanupError) else 1


if __name__ == "__main__":
    raise SystemExit(main())
