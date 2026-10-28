"""AR-DEVICE-CHECK: the oneshot allreduce's tile task (tasks/hopper/allreduce.cuh) at world 4 on one CUDA device, the
put / fence / signal exchange against the LL one (patch 0056, -DMPK_AR_LL).

    python -m superinfer.mpk.adapters.mirage.ar_device_check [--passes 5] [--flush-mb 96] [--include DIR]

Builds ar_device_harness.cu twice per case, without and with -DMPK_AR_LL: the 4 ranks are CTA groups of one launch on
a shimmed symmetric heap (the harness's header), so both exchanges run their real code; a peer's store is a store to
another copy in the same memory. Each case runs --passes launches on one zeroed heap as consecutive passes of the
step graph, new seeded partials each pass and a pass row count that goes down and back up (a plan as wide as
MPK_MAX_NUM_BATCHED_TOKENS takes the pass's rows: plan_rows), so a word of an earlier pass must never pass for the
current one. Per case and pass:
  plain    nvshmem_oneshot_allreduce: every rank's x equal to the fp32 rank-order sum of the four partials (numpy,
           rounded to bf16), with and without LL, the pass's rows only;
  hc_post  nvshmem_oneshot_allreduce_hc_post (patch 0044): y and trunk' of every rank, the LL build's byte-equal to
           the other's.
Cases: R 1 and 6 rows, 40 tiles of 128 columns (a 5120-wide x). Prints one line per case with each build's phase
medians (MPK_AR_STAMP, thread 0's clock64 at the measured SM clock: pack, put, wait, reset, sum, total, us; the
4070 has no NVLink, so these are on-card costs, not an H200 price), then `AR-DEVICE-CHECK: PASS|FAIL`, or
`AR-DEVICE-CHECK: SKIP <why>` without nvcc, a device or NVSHMEM's headers (MPK_NVSHMEM_INC, compile_paths).
--include: a tree whose runtime/tasks replaces this one's (a mutant's).
"""

from __future__ import annotations

import argparse
import ctypes
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from superinfer.mpk.adapters.mirage.hc_device_check import device_arch, nvcc

HERE = Path(__file__).resolve().parent
HARNESS = HERE / "ar_device_harness.cu"
WORLD, COLS, TILES, HC, PHASES = 4, 128, 40, 4, 6


@dataclass(frozen=True)
class Case:
    name: str
    batch: int
    hc_post: bool
    rows: tuple[int, ...]  # per pass


CHAIN_HOLD = (2, 200000)  # rank 2's tile-0 CTA holds 200 us at chain site a between its stores and its reads
CASES = [
    Case("R1 plain", 1, False, (1, 1, 1, 1, 1)),
    Case("R1 hc_post", 1, True, (1, 1, 1, 1, 1)),
    Case("R6 plain", 6, False, (6, 2, 6, 1, 6)),
    Case("R6 hc_post", 6, True, (6, 2, 6, 1, 6)),
]


def nvshmem_include() -> Path | None:
    from superinfer.mpk.adapters.mirage import compile_paths

    inc = Path(compile_paths.resolve()["nvshmem_inc_path"])
    return inc if (inc / "device_host/nvshmem_types.h").is_file() else None


def build(compiler: str, arch: str, out: Path, tasks: Path, inc: Path, case: Case, ll: bool) -> Path:
    """The harness for `case`; the shim headers stand in for nvshmem.h and nvshmemx.h, whose definitions the harness
    supplies (a P2P put needs a real NVSHMEM job)."""
    shim = out.parent / "shim"
    shim.mkdir(exist_ok=True)
    for name in ("nvshmem.h", "nvshmemx.h"):
        (shim / name).write_text("// ar_device_harness.cu defines what allreduce.cuh calls\n")
    rt = tasks.parent
    cmd = [
        compiler,
        "-O2",
        "-std=c++17",
        "-shared",
        "-Xcompiler",
        "-fPIC",
        f"-gencode=arch=compute_{arch},code=sm_{arch}",
        f"-I{shim}",
        "-DUSE_NVSHMEM",
        "-DMIRAGE_BACKEND_USE_CUDA",
        f"-I{rt}",
        f"-I{rt / 'include'}",
        f"-I{tasks / 'hopper'}",
        f"-I{tasks / 'common'}",
        f"-I{rt / 'include/mirage/persistent_kernel'}",
        f"-I{inc}",
        f"-DAR_WORLD={WORLD}",
        f"-DAR_TILES={TILES}",
        f"-DAR_BATCH={case.batch}",
        f"-DAR_HCPOST={int(case.hc_post)}",
        f"-DMPK_MAX_NUM_BATCHED_TOKENS={case.batch}",
        *(["-DMPK_AR_LL"] if ll else []),
        str(HARNESS),
        "-o",
        str(out),
    ]
    host = os.environ.get("NVCC_CCBIN") or shutil.which("g++-14")  # nvcc 12.8 rejects gcc 15
    if host:
        cmd[1:1] = ["-ccbin", host]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return out


def bf16(x: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def f32(b: np.ndarray) -> np.ndarray:
    return (b.astype(np.uint32) << 16).view(np.float32)


def run(so: Path, case: Case, flush_mb: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """(partials, outs, trunk outs, stamps, MHz) of the case's passes."""
    lib = ctypes.CDLL(str(so))
    rng = np.random.default_rng(seed)
    b, hid, passes = case.batch, TILES * COLS, len(case.rows)
    part = bf16(rng.standard_normal((passes, WORLD, b, hid)))
    trunk = np.repeat(bf16(rng.standard_normal((1, b * HC, hid))), WORLD, axis=0)  # the same trunk on every rank
    post, pre = (rng.random((b, HC), dtype=np.float32) for _ in range(2))
    comb = rng.random((b, HC * HC), dtype=np.float32)
    out = np.zeros((passes, WORLD, b, hid), np.uint16)
    tout = np.zeros((passes, WORLD, b * HC, hid), np.uint16)
    stamps = np.zeros((passes, WORLD * TILES, PHASES), np.int64)
    rows = np.array(case.rows, np.int32)
    mhz = ctypes.c_double()

    def ptr(a: np.ndarray) -> ctypes.c_void_p:
        return a.ctypes.data_as(ctypes.c_void_p)

    rc = lib.ar_run(
        passes,
        ptr(rows),
        ptr(part),
        ptr(out),
        ptr(trunk),
        ptr(post),
        ptr(comb),
        ptr(pre),
        ptr(tout),
        flush_mb,
        ptr(stamps),
        ctypes.byref(mhz),
    )
    if rc != 0:
        raise RuntimeError(f"ar_run: {cuda_error(lib, rc)}")
    return part, out, tout, stamps, mhz.value


def cuda_error(lib: ctypes.CDLL, rc: int) -> str:
    lib.ar_error_name.restype = ctypes.c_char_p
    return f"CUDA error {rc} ({lib.ar_error_name(rc).decode()})"


def chain(so: Path, rows: tuple[int, ...], seed: int) -> list[str]:
    """ar_chain: sites a and b, len(rows) passes in one cooperative launch, rank CHAIN_HOLD[0]'s tile 0 held
    CHAIN_HOLD[1] ns at site a between its stores and reads; every rank's x of every site and pass against the fp32
    rank-order sum. The mismatches."""
    lib = ctypes.CDLL(str(so))
    b, hid, passes = max(rows), TILES * COLS, len(rows)
    part = bf16(np.random.default_rng(seed).standard_normal((passes, 2, WORLD, b, hid)))
    out = np.zeros_like(part)
    rc = lib.ar_chain(
        passes,
        np.array(rows, np.int32).ctypes.data_as(ctypes.c_void_p),
        part.ctypes.data_as(ctypes.c_void_p),
        out.ctypes.data_as(ctypes.c_void_p),
        CHAIN_HOLD[0],
        ctypes.c_longlong(CHAIN_HOLD[1]),
    )
    if rc != 0:
        return [f"ar_chain: {cuda_error(lib, rc)}"]
    bad = []
    for p, n in enumerate(rows):
        for s in range(2):
            want = bf16(sum(f32(part[p, s, r, :n]) for r in range(WORLD)))
            bad += [f"pass {p} site {'ab'[s]} rank {r}" for r in range(WORLD) if not np.array_equal(out[p, s, r, :n], want)]
    return bad


def phases(stamps: np.ndarray, mhz: float) -> str:
    d = np.diff(stamps, axis=2) / mhz
    names = ("pack", "put", "wait", "reset", "sum")
    parts = [f"{n} {np.median(d[:, :, i]):.2f}" for i, n in enumerate(names)]
    total = (stamps[:, :, 5] - stamps[:, :, 0]) / mhz
    return ", ".join(parts) + f", total {np.median(total):.2f} us"


def positive(raw: str) -> int:
    n = int(raw)
    if n <= 0:
        raise argparse.ArgumentTypeError(f"{raw}: a pass count is > 0")
    return n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--passes", type=positive, help="repeat each case's pass rows to this many passes (> 0)")
    ap.add_argument("--flush-mb", type=int, default=0, help="memset this many MB before each pass (cold L2)")
    ap.add_argument("--include", type=Path, help="a tree whose runtime/tasks to build (a mutant's)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    compiler, arch, inc = nvcc(), device_arch(), nvshmem_include()
    if compiler is None or arch is None or inc is None:
        why = "no nvcc" if compiler is None else "no CUDA device" if arch is None else "no NVSHMEM headers"
        print(f"AR-DEVICE-CHECK: SKIP {why}")
        return 0
    tasks = (a.include / "superinfer/mpk/adapters/mirage/runtime/tasks") if a.include else HERE / "runtime/tasks"
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for case in CASES:
            cycle = list(case.rows)
            if a.passes is not None:
                case = Case(case.name, case.batch, case.hc_post, tuple(cycle[i % len(cycle)] for i in range(a.passes)))
            got, sos = {}, {}
            try:
                for ll in (False, True):
                    sos[ll] = build(compiler, arch, Path(tmp) / f"ar-{case.batch}-{int(case.hc_post)}-{int(ll)}.so", tasks, inc, case, ll)
                    got[ll] = run(sos[ll], case, a.flush_mb, a.seed)
            except RuntimeError as e:  # a launch that cannot run (not co-resident) or a CUDA fault
                print(f"AR-DEVICE-CHECK {case.name}: FAIL {e}", flush=True)
                ok = False
                continue
            part, base, base_t, base_s, mhz = got[False]
            _, ll_out, ll_t, ll_s, ll_mhz = got[True]
            bad = []
            for p, rows in enumerate(case.rows):
                if not case.hc_post:
                    want = bf16(sum(f32(part[p, r, :rows]) for r in range(WORLD)))
                    for name, out in (("put", base), ("LL", ll_out)):
                        bad += [f"pass {p} {name} rank {r}" for r in range(WORLD) if not np.array_equal(out[p, r, :rows], want)]
                elif not (
                    np.array_equal(base[p, :, :rows], ll_out[p, :, :rows])
                    and np.array_equal(base_t[p, :, : rows * HC], ll_t[p, :, : rows * HC])
                ):
                    bad.append(f"pass {p} LL != put")
            ok &= not bad
            what = "y and trunk' byte-equal, LL vs put" if case.hc_post else "x = the fp32 rank-order sum, both exchanges"
            print(
                f"AR-DEVICE-CHECK {case.name} ({len(case.rows)} passes, rows {cycle} cycled): "
                f"{'ok' if not bad else 'FAIL ' + '; '.join(bad[:4])} {what}; put {phases(base_s, mhz)}; "
                f"LL {phases(ll_s, ll_mhz)} ({ll_mhz:.0f} MHz)",
                flush=True,
            )
            if not case.hc_post:  # the chain: two sites, one launch, the ranks skewed (ar_chain)
                for ll in (False, True):
                    bad = chain(sos[ll], case.rows * 2, a.seed + 1)
                    ok &= not bad
                    print(
                        f"AR-DEVICE-CHECK {case.name} chain {'LL' if ll else 'put'} (sites a, b x {2 * len(case.rows)} "
                        f"passes in one launch, rank {CHAIN_HOLD[0]} tile 0 held {CHAIN_HOLD[1] / 1e3:.0f} us at a): "
                        f"{'ok' if not bad else 'FAIL ' + '; '.join(bad[:4])} x = the fp32 rank-order sum",
                        flush=True,
                    )
    print(
        f"AR-DEVICE-CHECK: {'PASS' if ok else 'FAIL'} {len(CASES)} cases at R 1 and 6 and their skewed chains, world 4 "
        f"emulated, {TILES} tiles: the LL exchange (MPK_AR_LL) "
        f"{'equals the put exchange every pass' if ok else 'differs or fails'}"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
