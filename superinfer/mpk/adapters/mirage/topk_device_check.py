"""TOPK-DEVICE-CHECK: the V4.1 indexer's top-k (v41_index_topk) on a CUDA device at the release's shapes.

    python -m superinfer.mpk.adapters.mirage.topk_device_check [--baseline REF] [--time]

Builds topk_device_harness.cu (runtime/tasks/hopper/v41_index_hopper.cuh) for the local card twice, at index_topk
(config.json, 512) over the candidates of a 2304-position plan (2048 in + 256 out): C2, 1152 candidates at ratio 2,
and C1, 2304 at ratio 1. Each case runs the task on `rows` token rows of a pass ending at kv_len - 1 (row t at
kv_len - rows + t sees (p_t + 1) / ratio valid rows) at 256 threads (the Hopper worker) and 128, against the CPU
runtime's _index_topk on the same bf16 logits: per row the index_topk highest, highest first, ties to the lower
position, -1 past the valid count; exact ids. Cases: fewer valid rows than index_topk, 550 and every row valid, 4
token rows, a row of 7 distinct values (ties at the threshold and inside the top-k), and +-0, negatives and NaN.

`--baseline REF` builds the same harness against REF's header (`git show REF:...`) and runs every case on it with the
same inputs: the ids must be identical. `--time` prints `TOPK-TASK-TIME <shape>: <cycles> cycles` (clock64 of one warm
task, thread 0 of row 0, one row) for this tree and the baseline. Last line `TOPK-DEVICE-CHECK: PASS|FAIL`, or
`TOPK-DEVICE-CHECK: SKIP <why>` without nvcc or a device. The task is SIMT only.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import torch

from superinfer.mpk.adapters.cpu.runtime import _index_topk
from superinfer.mpk.adapters.mirage.hc_device_check import RELEASE, TASKS, device_arch, nvcc

HERE = Path(__file__).resolve().parent
HARNESS = HERE / "topk_device_harness.cu"
HEADER = "superinfer/mpk/adapters/mirage/runtime/tasks/hopper/v41_index_hopper.cuh"
POSITIONS = 2304  # the plan: 2048 in + 256 out


@dataclass(frozen=True)
class Build:
    name: str
    ratio: int

    @property
    def n(self) -> int:
        return POSITIONS // self.ratio


@dataclass(frozen=True)
class Case:
    name: str
    build: str
    kv_len: int
    rows: int = 1
    threads: int = 256
    kind: str = "random"  # random, ties (7 values), signs (+-0, negatives, NaN)


BUILDS = {"C2": Build("C2", 2), "C1": Build("C1", 1)}
CASES = (Case("C2, 20 valid", "C2", 41), Case("C2, 550 valid", "C2", 1100), Case("C2, all 1152 valid", "C2", 2304),
         Case("C2, 1152 valid, 128 threads", "C2", 2304, threads=128), Case("C2, 4 rows at 1097..1100", "C2", 1101, 4),
         Case("C2, 7 values", "C2", 2304, kind="ties"), Case("C2, +-0, negatives, NaN", "C2", 2304, kind="signs"),
         Case("C1, all 2304 valid", "C1", 2304), Case("C1, 7 values, 4 rows", "C1", 2304, 4, kind="ties"))


def build(compiler: str, arch: str, b: Build, k: int, out: Path, tasks: Path = TASKS) -> ctypes.CDLL:
    cmd = [compiler, "-O2", "-std=c++17", "-shared", "-Xcompiler", "-fPIC",
           f"-gencode=arch=compute_{arch},code=sm_{arch}", f"-I{tasks / 'hopper'}", f"-I{tasks / 'common'}",
           f"-I{TASKS.parent / 'include/mirage/persistent_kernel'}", f"-DTK_N={b.n}", f"-DTK_K={k}",
           f"-DTK_RATIO={b.ratio}", str(HARNESS), "-o", str(out)]
    host = shutil.which("g++-14")  # nvcc 12.8 rejects gcc 15
    if host:
        cmd[1:1] = ["-ccbin", host]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    lib = ctypes.CDLL(str(out))
    lib.topk_run.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 2 + [ctypes.c_int,
                                                                         ctypes.POINTER(ctypes.c_longlong)]
    return lib


def _p(t: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(t.data_ptr())


def inputs(case: Case, b: Build, g: torch.Generator) -> torch.Tensor:
    x = torch.randn(case.rows, b.n, generator=g)
    if case.kind == "ties":
        x = torch.randint(0, 7, (case.rows, b.n), generator=g).float()
    elif case.kind == "signs":
        x = x.abs()
        x[:, 0::5] = 0.0
        x[:, 1::5] = -0.0
        x[:, 2::5] *= -1
        x[:, 3::97] = float("nan")
    return x.bfloat16()


def valid(case: Case, b: Build) -> list[int]:
    return [(case.kv_len - case.rows + t + 1) // b.ratio for t in range(case.rows)]


def run(lib: ctypes.CDLL, case: Case, b: Build, k: int, x: torch.Tensor, reps: int = 1) -> tuple[torch.Tensor, int]:
    out = torch.full((case.rows, k), -7, dtype=torch.int32)
    cycles = ctypes.c_longlong(0)
    rc = lib.topk_run(case.threads, case.rows, case.rows, case.kv_len, _p(x), _p(out), reps, ctypes.byref(cycles))
    if rc != 0:
        raise RuntimeError(f"topk_run({case.name}): CUDA error {rc}")
    return out, cycles.value


def reference(case: Case, b: Build, k: int, x: torch.Tensor) -> torch.Tensor:
    logits = x.float().nan_to_num(nan=-float("inf"))  # NaN ranks lowest, as the device's key does
    rt = SimpleNamespace(shape=lambda: SimpleNamespace(index_topk=k))
    return _index_topk(rt, None, {"out": logits, "out_valid": torch.tensor(valid(case, b))}, 0, 0)["out"].int()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, default=RELEASE, help="config.json: index_topk")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--baseline", help="also run every case at this git ref's header: identical ids")
    p.add_argument("--time", action="store_true", help="clock64 cycles of one warm task per shape")
    a = p.parse_args(argv)
    compiler, arch = nvcc(), device_arch()
    if compiler is None or arch is None:
        print(f"TOPK-DEVICE-CHECK: SKIP {'no nvcc' if compiler is None else 'no CUDA device'}")
        return 0
    cfg = json.loads(a.config.read_text())
    k = int(cfg.get("text_config", cfg)["index_topk"])
    ok = True
    timed = (Case("C2, 550 valid", "C2", 1100), Case("C2, 1152 valid", "C2", 2304), Case("C1, 2304 valid", "C1", 2304))

    def timing(libs: dict[str, ctypes.CDLL], label: str) -> None:
        g = torch.Generator().manual_seed(a.seed)
        for case in timed:
            cycles = run(libs[case.build], case, BUILDS[case.build], k, inputs(case, BUILDS[case.build], g), 20)[1]
            print(f"TOPK-TASK-TIME {case.name}: {cycles} cycles ({label})")

    try:
        with tempfile.TemporaryDirectory(prefix="topk-device-check.") as tmp:
            libs = {n: build(compiler, arch, b, k, Path(tmp) / f"{n}.so") for n, b in BUILDS.items()}
            print(f"TOPK-DEVICE-CHECK: sm_{arch}; index_topk {k} over C2 {BUILDS['C2'].n} (ratio 2) and C1 "
                  f"{BUILDS['C1'].n} (ratio 1) candidates of a {POSITIONS}-position plan")
            g = torch.Generator().manual_seed(a.seed)
            ours = []
            for case in CASES:
                b = BUILDS[case.build]
                x = inputs(case, b, g)
                out = run(libs[case.build], case, b, k, x)[0]
                wrong = int((out != reference(case, b, k, x)).sum())
                ok &= wrong == 0
                ours.append(out)
                print(f"TOPK-DEVICE-CHECK {case.name} ({case.threads} threads): {'ok' if wrong == 0 else 'FAIL'} "
                      f"{wrong} of {out.numel()} ids differ (valid {valid(case, b)})")
            if a.time:
                timing(libs, "this tree")
            if a.baseline:
                base = Path(tmp) / "base"
                shutil.copytree(TASKS / "common", base / "common")
                shutil.copytree(TASKS / "hopper", base / "hopper")
                (base / "hopper" / Path(HEADER).name).write_bytes(subprocess.run(
                    ["git", "show", f"{a.baseline}:{HEADER}"], check=True, capture_output=True,
                    cwd=HERE.parents[3]).stdout)
                old = {n: build(compiler, arch, b, k, Path(tmp) / f"base-{n}.so", tasks=base)
                       for n, b in BUILDS.items()}
                g = torch.Generator().manual_seed(a.seed)
                same = sum(bool((run(old[c.build], c, BUILDS[c.build], k, inputs(c, BUILDS[c.build], g))[0] == mine)
                                .all()) for c, mine in zip(CASES, ours, strict=True))
                ok &= same == len(CASES)
                print(f"TOPK-DEVICE-CHECK identical to {a.baseline}: {same} of {len(CASES)} cases "
                      f"({'ok' if same == len(CASES) else 'FAIL'})")
                if a.time:
                    timing(old, f"baseline {a.baseline}")
    except (subprocess.CalledProcessError, RuntimeError, OSError) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        print(f"TOPK-DEVICE-CHECK: FAIL {type(exc).__name__}: {' '.join(str(detail).split())[:400]}")
        return 1
    print(f"TOPK-DEVICE-CHECK: {'PASS' if ok else 'FAIL'} {len(CASES)} cases: v41_index_topk's ids against the CPU "
          f"runtime's _index_topk (highest first, ties to the lower position)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
