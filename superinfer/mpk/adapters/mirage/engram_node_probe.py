"""Probe staged Engram rows on each GPU before MPK; default total budget includes build and is 120 seconds.

python -m superinfer.mpk.adapters.mirage.engram_node_probe --staged /dev/shm/engram-L2 --devices 0 1 2 3
Reads only sampled rows and registers their pages, not the full table. Does not stage/download or run MPK.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import mmap
import os
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
from contextlib import suppress
from pathlib import Path


def inspect(path: Path) -> tuple[int, int, int, int, list[int]]:
    with path.open("rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError("missing safetensors header")
        length = struct.unpack("<Q", raw)[0]
        if not 0 < length <= 16 << 20:
            raise ValueError("invalid header length")
        header = json.loads(f.read(length))
    prefix = next((p for p in ("layers.1.engram.embed", "model.layers.1.engram.embed") if f"{p}.weight" in header), None)
    if prefix is None:
        raise ValueError("missing layer1 table")
    codes, scales = header[f"{prefix}.weight"], header[f"{prefix}.scale"]
    rows, dim = codes["shape"]
    if dim != 256 or not 64 <= rows < 2**31 or codes["dtype"] != "F8_E4M3":
        raise ValueError("expected FP8 layer1 [rows>=64,256]")
    if scales["shape"] != [rows, 8] or scales["dtype"] != "F8_E8M0":
        raise ValueError("expected UE8M0 layer1 scales [rows,8]")
    base, size = 8 + length, path.stat().st_size
    for entry, width in ((codes, 256), (scales, 8)):
        lo, hi = entry["data_offsets"]
        if lo < 0 or hi - lo != rows * width or base + hi > size:
            raise ValueError("truncated or invalid table extent")
    c0, c1 = codes["data_offsets"]
    s0, s1 = scales["data_offsets"]
    if c0 < s1 and s0 < c1:
        raise ValueError("overlapping codes and scales")
    samples = sorted({0, rows - 1, *(r for r in (2**28 - 1, 2**28 + 1) if r < rows)})
    return rows, base + c0, base + s0, size, samples


def reference(codes: bytes, scales: bytes) -> list[int]:
    """CPU FP8 E4M3FN x UE8M0, round-to-nearest-even BF16 bits, matching the gather."""
    import numpy as np

    c = np.frombuffer(codes, dtype=np.uint8).astype(np.int32)
    exponent, mantissa = (c >> 3) & 15, c & 7
    value = np.where(exponent == 0, mantissa / 8 * 2.0**-6, (1 + mantissa / 8) * np.exp2(exponent - 7))
    value = np.where(c & 128, -value, value).astype(np.float32)
    value[(exponent == 15) & (mantissa == 7)] = np.nan
    s = np.frombuffer(scales, dtype=np.uint8).astype(np.uint32)
    scale = np.where(s == 0, np.uint32(0x00400000), s << 23).astype(np.uint32).view(np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        values = value * np.repeat(scale, 32)
    bits = values.view(np.uint32)
    rounded = ((bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
    rounded[np.isnan(values)] = 0x7FC0
    return rounded.tolist()


def worker(path: Path, library: Path) -> int:
    rows, codes, scales, size, samples = inspect(path)
    lib = ctypes.CDLL(str(library.resolve()))
    lib.engram_probe_rows.argtypes = []
    lib.engram_probe_rows.restype = ctypes.c_int
    if lib.engram_probe_rows() != rows:
        raise ValueError("prebuilt harness row count/start does not match staged table")
    fn = lib.engram_probe_capture
    fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    fn.restype = ctypes.c_int
    with path.open("r+b") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_WRITE) as data:
        pointer = ctypes.addressof(ctypes.c_char.from_buffer(data))
        for row in samples:
            expected = reference(data[codes + row * 256 : codes + (row + 1) * 256], data[scales + row * 8 : scales + (row + 1) * 8]) * 4
            for alias in (0, 1):
                result = (ctypes.c_uint16 * 1024)()
                rc = fn(pointer, size, codes, scales, alias, row, result)
                if rc == 100 and alias == 0:
                    print("ENGRAM-PROBE host VA unsupported; device-alias read still required", flush=True)
                    continue
                if rc:
                    raise RuntimeError(f"row {row} alias {alias}: CUDA/harness error {rc}")

                def equal(a: int, b: int) -> bool:
                    nan_a, nan_b = (a & 0x7F80) == 0x7F80 and (a & 127), (b & 0x7F80) == 0x7F80 and (b & 127)
                    return a == b or bool(nan_a and nan_b)

                bad = sum(not equal(a, b) for a, b in zip(result, expected, strict=True))
                if bad:
                    raise RuntimeError(f"row {row} alias {alias}: {bad} BF16 values differ from CPU")
                print(f"ENGRAM-PROBE row={row} alias={alias}: PASS 1024 BF16 values", flush=True)
    print(f"ENGRAM-GPU-PROBE: PASS {len(samples)} sampled rows", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staged", type=Path, required=True)
    parser.add_argument("--devices", nargs="+", default=["0", "1", "2", "3"])
    parser.add_argument("--seconds", type=int, default=120)
    parser.add_argument("--inspect-only", action="store_true", help="CPU header validation only; does not certify GPU access")
    parser.add_argument("--library", type=Path, help="prebuilt matching-row harness; skips compilation")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        path = args.staged / "engram-tables.safetensors"
        rows, codes, scales, size, samples = inspect(path)
        if args.inspect_only:
            print(f"ENGRAM-NODE-INSPECT: PASS rows={rows} codes={codes} scales={scales} bytes={size} samples={samples}; NO GPU check")
            return 0
        if args.worker:
            if not args.library:
                raise ValueError("worker requires --library")
            return worker(path, args.library)
        if args.seconds <= 0 or len(set(args.devices)) != len(args.devices) or any(not d.isdecimal() for d in args.devices):
            raise ValueError("positive seconds and distinct numeric device indices required")
        deadline = time.monotonic() + args.seconds

        def run(command: list[str], **kw: object) -> subprocess.CompletedProcess:
            left = deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError("total probe budget expired")
            # Own process group: a timed-out nvcc must not leave compiler descendants running.
            with subprocess.Popen(command, start_new_session=True, **kw) as child:
                try:
                    stdout, stderr = child.communicate(timeout=left)
                except BaseException as exc:
                    with suppress(ProcessLookupError):
                        os.killpg(child.pid, signal.SIGKILL)
                    stdout, stderr = child.communicate()
                    if isinstance(exc, subprocess.TimeoutExpired):
                        exc.output, exc.stderr = stdout, stderr
                    raise
                if child.returncode:
                    raise subprocess.CalledProcessError(child.returncode, command, stdout, stderr)
                return subprocess.CompletedProcess(command, child.returncode, stdout, stderr)

        with tempfile.TemporaryDirectory(prefix="engram-node-probe-") as tmp:
            library = args.library
            if library is None:
                cap = (
                    run(
                        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader", "-i", args.devices[0]],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                    )
                    .stdout.strip()
                    .replace(".", "")
                )
                if cap not in ("89", "90"):
                    raise ValueError(f"unsupported probe arch {cap}")
                compiler = shutil.which(str(Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "bin/nvcc"))
                if compiler is None:
                    raise ValueError("nvcc not found; set CUDA_HOME or provide --library")
                library = Path(tmp) / "engram.so"
                code = "from pathlib import Path; from superinfer.mpk.adapters.mirage.engram_device_check import build; import sys; build(sys.argv[1],sys.argv[2],Path(sys.argv[3]),rows=int(sys.argv[4]))"
                run([sys.executable, "-c", code, compiler, "90a" if cap == "90" else cap, str(library), str(rows)])
            for device in args.devices:
                print(f"ENGRAM-NODE-PROBE GPU {device}: start", flush=True)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=device)
                result = run(
                    [sys.executable, "-m", __spec__.name, "--staged", str(args.staged), "--worker", "--library", str(library)],
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                print(result.stdout + result.stderr, end="", flush=True)
                if "ENGRAM-GPU-PROBE: PASS" not in result.stdout:
                    raise RuntimeError(f"GPU {device}: no probe verdict")
        print(f"ENGRAM-NODE-PROBE: PASS {len(args.devices)} GPUs, {len(samples)} rows each; NOT full MPK")
        return 0
    except (OSError, ValueError, TypeError, AttributeError, KeyError, RuntimeError, TimeoutError, subprocess.SubprocessError) as exc:
        if isinstance(exc, (subprocess.CalledProcessError, subprocess.TimeoutExpired)):
            print((exc.stdout or "") + (exc.stderr or ""), end="", flush=True)
        print(f"ENGRAM-NODE-PROBE: FAIL {exc}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
