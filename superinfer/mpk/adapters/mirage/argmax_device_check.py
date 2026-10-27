"""ARGMAX-DEVICE-CHECK: the lm_head argmax's partial task (argmax_partial_sm100) on a CUDA device at R = 1, 5, 8 rows.

    python -m superinfer.mpk.adapters.mirage.argmax_device_check [--baseline REF] [--time]

Builds argmax_device_harness.cu (runtime/tasks/blackwell/argmax_sm100.cuh, the SM90 path) for the local card twice:
  release  the world-4 rank's task: one task over the rank's vocab / 4 lm_head rows (config.json), 16-byte loads
  padded   two tasks of 4100 columns over 8000 real ones: a row stride that is not 16-byte aligned (the scalar
           scan), and task 1 with padding columns past 8000 that hold the largest values
and runs one task over `rows` rows of seeded bf16 logits at 256 threads (the Hopper worker) and 128. Each case is
checked against torch on the same logits: per row the task's valid columns' maximum and its first index (torch.argmax),
or (T(-inf), -1) when every value is at or below the runtime's -inf (-5e4 in worker_config.h). The `ties` case makes
rows of one value (index 0), the `floor` case rows under -5e4. The release build also runs argmax_reduce
(tasks/ampere/argmax.cuh, the SM90 path) over the 4 ranks' candidates, at 256 and 128 threads: an exact tie goes to
the lowest global id, the lower rank's (REDUCE_ROWS), as the CPU runtime's torch argmax does.

`--baseline REF` builds the same harness against REF's header (`git show REF:...`) and runs every case but `ties` on
it with the same inputs: values and indices must be bit-identical (a tie went to whichever thread's lane the old block
reduction kept). The baseline's cutlass NamedBarrier, which traps below SM90, becomes its bar.sync 6, NUM_THREADS.
`--time` prints `ARGMAX-TASK-TIME R <r>: <cycles> cycles` per R (clock64 of one warm release task, thread 0), for this
tree and the baseline. Last line `ARGMAX-DEVICE-CHECK: PASS|FAIL`, or `ARGMAX-DEVICE-CHECK: SKIP
<why>` without nvcc or a device. The task is SIMT only.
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

import torch

from superinfer.mpk.adapters.mirage.hc_device_check import RELEASE, TASKS, device_arch, nvcc

HERE = Path(__file__).resolve().parent
HARNESS = HERE / "argmax_device_harness.cu"
HEADER = "superinfer/mpk/adapters/mirage/runtime/tasks/blackwell/argmax_sm100.cuh"
BATCH, WORLD = 8, 4  # the builder's R_MAX; the release's ranks
# cutlass's NamedBarrier traps below SM90; the baseline's block reduction gets its instruction, bar.sync 6, NUM_THREADS
SM89_BARRIER = 'asm volatile("bar.sync 6, %0;" ::"r"(NUM_THREADS));'
FLOOR = float(torch.tensor(-5e4).bfloat16())  # T(-inf), worker_config.h's inf = 5e4


@dataclass(frozen=True)
class Build:
    name: str
    chunk: int
    tasks: int
    vocab: int


@dataclass(frozen=True)
class Case:
    name: str
    build: str
    rows: int
    task: int = 0
    threads: int = 256
    kind: str = "unique"  # unique (one planted maximum), ties, floor


CASES = (Case("R 1", "release", 1), Case("R 5", "release", 5), Case("R 8", "release", 8),
         Case("R 8, 128 threads", "release", 8, threads=128), Case("R 3, ties", "release", 3, kind="ties"),
         Case("R 2, under the floor", "release", 2, kind="floor"), Case("padded task 0, R 5", "padded", 5),
         Case("padded task 1, R 5", "padded", 5, task=1))


def builds(config: Path) -> dict[str, Build]:
    cfg = json.loads(config.read_text())
    vocab = int(cfg.get("text_config", cfg)["vocab_size"]) // WORLD
    return {"release": Build("release", vocab, 1, vocab), "padded": Build("padded", 4100, 2, 8000)}


def build(compiler: str, arch: str, b: Build, out: Path, tasks: Path = TASKS) -> ctypes.CDLL:
    rt = TASKS.parent
    cmd = [compiler, "-O2", "-std=c++17", "-shared", "-Xcompiler", "-fPIC", "--expt-relaxed-constexpr",
           "-DMIRAGE_BACKEND_USE_CUDA", f"-gencode=arch=compute_{arch},code=sm_{arch}", f"-I{tasks.parent}", f"-I{rt}",
           f"-I{rt / 'include'}", f"-I{rt / 'include/mirage/persistent_kernel'}", f"-I{rt / 'deps/cutlass/include'}",
           f"-DAM_BATCH={BATCH}", f"-DAM_WORLD={WORLD}", f"-DAM_CHUNK={b.chunk}", f"-DAM_TASKS={b.tasks}",
           f"-DAM_VOCAB={b.vocab}", str(HARNESS), "-o", str(out)]
    host = shutil.which("g++-14")  # nvcc 12.8 rejects gcc 15
    if host:
        cmd[1:1] = ["-ccbin", host]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    lib = ctypes.CDLL(str(out))
    lib.argmax_run.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p] * 3 + [ctypes.c_int,
                                                                          ctypes.POINTER(ctypes.c_longlong)]
    lib.argmax_reduce_run.argtypes = [ctypes.c_int] * 2 + [ctypes.c_void_p] * 3
    return lib


def _p(t: torch.Tensor) -> ctypes.c_void_p:
    return ctypes.c_void_p(t.data_ptr())


def inputs(case: Case, b: Build, g: torch.Generator) -> torch.Tensor:
    cols = b.chunk * b.tasks
    if case.kind == "ties":
        return torch.full((case.rows, cols), 1.5).bfloat16()
    if case.kind == "floor":
        return (-6e4 - torch.rand(case.rows, cols, generator=g)).bfloat16()
    x = (4 * torch.randn(case.rows, cols, generator=g)).bfloat16()
    lo, hi = case.task * b.chunk, min((case.task + 1) * b.chunk, b.vocab)
    for r in range(case.rows):  # one maximum per row, anywhere in the task's valid columns
        x[r, lo + int(torch.randint(hi - lo, (1,), generator=g))] = 64.0
    x[:, b.vocab:] = 1e4  # padding never wins
    return x


def run(lib: ctypes.CDLL, case: Case, b: Build, x: torch.Tensor, reps: int = 1) -> tuple[torch.Tensor, ...]:
    value = torch.full((case.rows, b.tasks), 7.0).bfloat16()
    index = torch.full((case.rows, b.tasks), -7, dtype=torch.int64)
    cycles = ctypes.c_longlong(0)
    rc = lib.argmax_run(case.threads, case.rows, case.task, _p(x), _p(value), _p(index), reps, ctypes.byref(cycles))
    if rc != 0:
        raise RuntimeError(f"argmax_run({case.name}): CUDA error {rc}")
    return value[:, case.task], index[:, case.task], torch.tensor(cycles.value)


def reference(case: Case, b: Build, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    seg = x[:, case.task * b.chunk:min((case.task + 1) * b.chunk, b.vocab)].float()
    best, at = seg.max(dim=1).values, seg.argmax(dim=1)  # argmax: the first maximum
    under = best <= FLOOR
    return best.masked_fill(under, FLOOR).bfloat16(), at.masked_fill(under, -1)


def check(lib: ctypes.CDLL, case: Case, b: Build, g: torch.Generator) -> tuple[bool, str, list[torch.Tensor]]:
    x = inputs(case, b, g)
    value, index, _ = run(lib, case, b, x)
    want_v, want_i = reference(case, b, x)
    ok = bool((index == want_i).all() and (value.view(torch.int16) == want_v.view(torch.int16)).all())
    line = f"indices {index.tolist()}" + ("" if ok else f", want {want_i.tolist()}")
    return ok, line, [value, index]


# argmax_reduce across the ranks' candidates (rank, rank-local index, value): an exact tie goes to the lowest global
# id, the lower rank (rank r covers [r V/N, (r+1) V/N)); rows: ties of ranks 0 and 2, 1 and 2, 1 and 3, all four
# under the floor, and no tie
TIE_02 = ((0, 5, 7.0), (1, 9, 3.0), (2, 1, 7.0), (3, 2, 1.0))
TIE_12 = ((0, 5, 1.0), (1, 9, 7.0), (2, 1, 7.0), (3, 2, 1.0))
TIE_13 = ((0, 5, 1.0), (1, 9, 7.0), (2, 1, 3.0), (3, 2, 7.0))
REDUCE_ROWS = (TIE_02, TIE_12, TIE_13, tuple((r, -1, FLOOR) for r in range(WORLD)),
               ((0, 5, 1.0), (1, 9, 2.0), (2, 1, 3.0), (3, 2, 9.0)))


def check_reduce(lib: ctypes.CDLL, b: Build, threads: int) -> tuple[bool, str]:
    value = torch.tensor([[v for _, _, v in row] for row in REDUCE_ROWS]).bfloat16()
    index = torch.tensor([[i for _, i, _ in row] for row in REDUCE_ROWS], dtype=torch.int64)
    token = torch.full((len(REDUCE_ROWS),), -7, dtype=torch.int64)
    rc = lib.argmax_reduce_run(threads, len(REDUCE_ROWS), _p(value), _p(index), _p(token))
    if rc != 0:
        raise RuntimeError(f"argmax_reduce_run: CUDA error {rc}")
    want = []
    for row in REDUCE_ROWS:
        best = max(v for _, _, v in row)
        r, i, _ = next(c for c in row if c[2] == best)  # the first, the lowest rank
        want.append(-1 if best <= FLOOR else r * b.chunk + i)
    ok = token.tolist() == want
    return ok, f"tokens {token.tolist()}" + ("" if ok else f", want {want}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, default=RELEASE, help="config.json: vocab_size")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--baseline", help="also run every case but ties at this git ref's header: bit-identical")
    p.add_argument("--time", action="store_true", help="clock64 cycles of one warm release task at R = 1, 5, 8")
    a = p.parse_args(argv)
    compiler, arch = nvcc(), device_arch()
    if compiler is None or arch is None:
        print(f"ARGMAX-DEVICE-CHECK: SKIP {'no nvcc' if compiler is None else 'no CUDA device'}")
        return 0
    bs = builds(a.config)
    ok = True
    try:
        with tempfile.TemporaryDirectory(prefix="argmax-device-check.") as tmp:
            libs = {n: build(compiler, arch, b, Path(tmp) / f"{n}.so") for n, b in bs.items()}
            print(f"ARGMAX-DEVICE-CHECK: sm_{arch}; release task over {bs['release'].vocab} of the lm_head's rows "
                  f"(vocab / {WORLD}), padded 2 x 4100 over 8000, BATCH_SIZE {BATCH}")
            g = torch.Generator().manual_seed(a.seed)
            ours = []
            for case in CASES:
                good, line, outs = check(libs[case.build], case, bs[case.build], g)
                ok &= good
                ours.append(outs)
                print(f"ARGMAX-DEVICE-CHECK {case.name} ({case.threads} threads): {'ok' if good else 'FAIL'} {line}")
            for threads in (256, 128):
                good, line = check_reduce(libs["release"], bs["release"], threads)
                ok &= good
                verdict = "ok" if good else "FAIL"
                print(f"ARGMAX-DEVICE-CHECK reduce over {WORLD} ranks ({threads} threads): {verdict} {line}")

            def timing(lib: ctypes.CDLL, label: str) -> None:
                tg = torch.Generator().manual_seed(a.seed)
                for rows in (1, 5, 8):
                    case = Case(f"R {rows}", "release", rows)
                    cycles = int(run(lib, case, bs["release"], inputs(case, bs["release"], tg), reps=20)[2])
                    print(f"ARGMAX-TASK-TIME R {rows}: {cycles} cycles ({label})")

            if a.time:
                timing(libs["release"], "this tree")
            if a.baseline:
                base = Path(tmp) / "base"
                shutil.copytree(TASKS, base / "tasks")
                (base / "tasks/blackwell" / Path(HEADER).name).write_text(subprocess.run(
                    ["git", "show", f"{a.baseline}:{HEADER}"], check=True, capture_output=True, text=True,
                    cwd=HERE.parents[3]).stdout.replace("wg_barrier.arrive_and_wait();", SM89_BARRIER))
                old = {n: build(compiler, arch, b, Path(tmp) / f"base-{n}.so", tasks=base / "tasks")
                       for n, b in bs.items()}
                g = torch.Generator().manual_seed(a.seed)
                same = total = 0
                for case, mine in zip(CASES, ours, strict=True):
                    x = inputs(case, bs[case.build], g)
                    if case.kind == "ties":
                        continue
                    theirs = run(old[case.build], case, bs[case.build], x)
                    total += 1
                    same += bool((mine[0].view(torch.int16) == theirs[0].view(torch.int16)).all()
                                 and (mine[1] == theirs[1]).all())
                exact = same == total
                ok &= exact
                print(f"ARGMAX-DEVICE-CHECK bit-exact vs {a.baseline}: {same} of {total} cases identical "
                      f"({'ok' if exact else 'FAIL'})")
                if a.time:
                    timing(old["release"], f"baseline {a.baseline}")
    except (subprocess.CalledProcessError, RuntimeError, OSError) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        print(f"ARGMAX-DEVICE-CHECK: FAIL {type(exc).__name__}: {' '.join(str(detail).split())[:400]}")
        return 1
    print(f"ARGMAX-DEVICE-CHECK: {'PASS' if ok else 'FAIL'} {len(CASES)} cases at R 1, 5, 8: argmax_partial_sm100's "
          f"value and first index against torch, padding and the -inf floor excluded; argmax_reduce's ties to the "
          f"lowest rank")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
