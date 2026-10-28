"""Black-box Engram TaskDesc checks on one GPU; no full MPK scheduler or model required.

Build with --build-only --out DIR, then run --out DIR under the shared GPU flock.
Every case runs in its own process because an intentional device trap poisons its CUDA context.
Sparse cases retain the real layer-1 shape but pin only the sampled pages, not the full table.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import mmap
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REAL_ROWS = 384006168
CASES = {
    "hash-host": (64, 0, 0, 0, 0, False),
    "hash-alias": (64, 0, 1, 0, 0, False),
    "last": (64, 0, 0, 1, 63, False),
    "sentinel": (64, 0, 0, 1, -1, False),
    "upper": (64, 0, 0, 1, 64, False),
    "negative": (64, 0, 0, 1, -2, False),
    "before-start": (64, 7, 0, 1, 6, False),
    "slice-first": (64, 7, 0, 1, 7, False),
    "large-first": (REAL_ROWS, 0, 0, 1, 0, True),
    "large-cross": (REAL_ROWS, 0, 0, 1, 2**28 + 1, True),
    "large-last": (REAL_ROWS, 0, 0, 1, REAL_ROWS - 1, True),
}


def build(compiler: str, arch: str, out: Path, *, rows: int = REAL_ROWS, start: int = 0) -> ctypes.CDLL:
    cmd = [
        compiler,
        "-O2",
        "-lineinfo",
        "-std=c++17",
        "-shared",
        "-Xcompiler",
        "-fPIC",
        "-DMIRAGE_BACKEND_USE_CUDA",
        "-DNDEBUG",
        f"-gencode=arch=compute_{arch},code=sm_{arch}",
        f"-I{HERE / 'runtime/tasks/hopper'}",
        f"-I{HERE / 'runtime/tasks/common'}",
        f"-I{HERE / 'runtime/include'}",
        f"-I{HERE / 'runtime/include/mirage/persistent_kernel'}",
        f"-DENGRAM_ROWS={rows}",
        f"-DENGRAM_START={start}",
        str(HERE / "engram_device_harness.cu"),
        "-o",
        str(out),
    ]
    if host := os.environ.get("NVCC_CCBIN") or shutil.which("g++-14"):
        cmd[1:1] = ["-ccbin", host]
    subprocess.run(cmd, check=True)
    return ctypes.CDLL(str(out))


def case(out: Path, name: str) -> int:
    rows, start, alias, known, row, sparse = CASES[name]
    with tempfile.TemporaryDirectory(prefix="si-engram-", dir="/dev/shm") as tmp:
        path = Path(tmp) / "engram-tables.safetensors"
        header = {
            "layers.1.engram.embed.weight": {"dtype": "F8_E4M3", "shape": [rows, 256], "data_offsets": [0, rows * 256]},
            "layers.1.engram.embed.scale": {"dtype": "F8_E8M0", "shape": [rows, 8], "data_offsets": [rows * 256, rows * 264]},
        }
        raw = json.dumps(header).encode()
        raw += b" " * (-len(raw) % 8)
        base = len(raw) + 8
        with path.open("w+b") as f:
            f.write(struct.pack("<Q", len(raw)) + raw)
            # Guard pages make upper-bound tests fail by trap, not accidental unmapped memory.
            f.truncate((base + rows * 264 + 8191) // 4096 * 4096)
            with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_WRITE) as data:
                if sparse:
                    offset = row - start
                    data[base + offset * 256 : base + (offset + 1) * 256] = bytes([56]) * 256
                    lo = base + rows * 256 + offset * 8
                    data[lo : lo + 8] = bytes([127]) * 8
                else:
                    data[base : base + rows * 256] = bytes([56]) * (rows * 256)
                    data[base + rows * 256 : base + rows * 264] = bytes([127]) * (rows * 8)
                ptr = ctypes.addressof(ctypes.c_char.from_buffer(data))
                lib = ctypes.CDLL(str(out / f"engram-{rows}-{start}.so"))
                lib.engram_probe.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                    ctypes.c_size_t,
                    ctypes.c_size_t,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_int,
                ]
                lib.engram_probe.restype = ctypes.c_int
                rc = lib.engram_probe(ptr, len(data), base, base + rows * 256, alias, known, row, int(sparse))
                print(f"ENGRAM-CASE: {name} cuda_result={rc} backing={path.stat().st_blocks * 512} B", flush=True)
                return int(rc != 0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--arch", default="89")
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--sanitizer", help="compute-sanitizer executable; each successful case must have zero errors")
    args = parser.parse_args()
    if args.case:
        return case(args.out, args.case)
    if args.build_only:
        compiler = shutil.which(str(Path(os.environ.get("CUDA_HOME", "/opt/cuda")) / "bin/nvcc"))
        if compiler is None:
            raise RuntimeError("nvcc required")
        args.out.mkdir(parents=True, exist_ok=True)
        for rows, start in sorted({c[:2] for c in CASES.values()}):
            build(compiler, args.arch, args.out / f"engram-{rows}-{start}.so", rows=rows, start=start)
        print("ENGRAM-BUILD: PASS 3 variants")
        return 0
    for name in CASES:
        cmd = [sys.executable, "-m", __spec__.name, "--out", str(args.out), "--case", name]
        invalid = name in ("upper", "negative", "before-start")
        if args.sanitizer and not invalid:
            cmd = [args.sanitizer, "--tool", "memcheck", "--error-exitcode", "86", *cmd]
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        print(done.stdout + done.stderr, end="", flush=True)
        if invalid:
            ok = done.returncode != 0 and f"ENGRAM-CASE: {name} cuda_result=719" in done.stdout
        else:
            ok = done.returncode == 0 and "ENGRAM-DEVICE-CASE: PASS" in done.stdout
            if args.sanitizer:
                ok &= "ERROR SUMMARY: 0 errors" in done.stdout + done.stderr
        if not ok:
            print(f"ENGRAM-DEVICE-CHECK: FAIL {name}")
            return 1
    print(f"ENGRAM-DEVICE-CHECK: PASS {len(CASES)} cases (TaskDesc, mapped host reads, bounds)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
