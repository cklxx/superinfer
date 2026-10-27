"""HOP-LATENCY: what one dependency hop of the MPK persistent kernel costs on this card (event -> scheduler -> worker).

    python -m superinfer.mpk.adapters.mirage.hop_latency --out DIR [--fan 128] [--width 1024] [--tasks 100 1000]

Builds world-1 megakernels (no NVSHMEM: use_nvshmem is world_size > 1) of N dependent layers and times them:
  chain  N rmsnorm tasks on [1, 256] (weight ones; identity has no Hopper task), each reading the one before: one task
         and one event a hop. The last output must still be the first's ones (checked every launch).
  fan    N linears of grid F over one shared [W, W] weight: every task reads all of x, so each hop is one event with F
         triggers that launches F tasks, as between two layers of the model. Only the timing and the dependencies are
         used (the values are not checked).
A launch runs --iters iterations of the graph (test mode: --iters one-step requests, one a batch), after ~20 ms of
matmuls (an idle card sits at its lowest clock). Per hop = (T(N2) - T(N1)) / (N2 - N1) from the median wall time per
iteration over --reps launches: the fixed launch and iteration cost cancels, the task's own work stays in (a norm of 256
values, a linear of W / F columns). Workers: the card's SMs rounded down to a multiple of 64, 4 schedulers.
Last line `HOP-LATENCY: PASS <us> per hop (chain), <us> per hop (fan F)`, or FAIL / SKIP <why>.
"""

from __future__ import annotations

import argparse
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

import torch


def build(n: int, out: Path, *, grid: int, width: int, linear: bool, workers: int,
          iters: int) -> tuple[Any, torch.Tensor]:
    from superinfer.mpk.adapters.mirage.runtime import persistent_kernel as pkm

    params = pkm.PersistentKernel.get_default_init_parameters()
    params.update(num_workers=workers, num_local_schedulers=4, test_mode=True, max_seq_length=8,
                  max_num_batched_tokens=1, page_size=64,
                  meta_tensors={"tokens": torch.zeros(iters, 8, dtype=torch.int64, device="cuda")})
    pk = pkm.PersistentKernel(**params)
    x = pk.attach_input(torch.ones(1, width, dtype=torch.bfloat16, device="cuda"), "x0")
    last = torch.zeros(1, width, dtype=torch.bfloat16, device="cuda")
    w = pk.attach_input(torch.full((width, width), 1.0 / width, dtype=torch.bfloat16, device="cuda") if linear else
                        torch.ones(width, dtype=torch.bfloat16, device="cuda"), "w")
    for i in range(n):
        y = pk.attach_input(last, "out") if i == n - 1 else pk.new_tensor(dims=(1, width), name=f"x{i + 1}")
        if linear:
            pk.linear_layer(input=x, weight=w, output=y, grid_dim=(grid, 1, 1), block_dim=(128, 1, 1))
        else:
            pk.rmsnorm_layer(input=x, weight=w, output=y, grid_dim=(grid, 1, 1), block_dim=(128, 1, 1))
        x = y
    pk.compile(output_dir=str(out))
    return pk, last


def per_iteration(pk: Any, last: torch.Tensor, *, iters: int, reps: int, check: bool) -> float:
    """Median wall seconds per graph iteration over `reps` launches (after one untimed)."""
    m, ts = pk.meta_tensors, []
    burn = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    for r in range(reps + 1):
        last.zero_()
        if r:  # new requests (wire.WiredKernel.generate's reset)
            m["step"].zero_()
            m["num_new_tokens"].fill_(1)
            m["prompt_lengths"].fill_(1)
            pk.init_request_func()
        for _ in range(20):
            burn @ burn
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        pk()
        pk.wait()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) / iters)
        if check and not bool((last == 1).all()):
            raise RuntimeError(f"launch {r}: the chain's last output is not the first's ones")
    return statistics.median(ts[1:])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True, help="build directories (one per graph)")
    p.add_argument("--tasks", type=int, nargs=2, default=(100, 1000), help="the two layer counts N1 N2")
    p.add_argument("--fan", type=int, default=128, help="tasks a fan layer")
    p.add_argument("--width", type=int, default=1024, help="the fan's x width (columns a task: width / fan)")
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--reps", type=int, default=5)
    a = p.parse_args(argv)
    if not torch.cuda.is_available():
        print("HOP-LATENCY: SKIP no CUDA device")
        return 0
    prop = torch.cuda.get_device_properties(0)
    workers = prop.multi_processor_count // 64 * 64
    print(f"HOP-LATENCY: sm_{prop.major}{prop.minor}, {prop.multi_processor_count} SMs: {workers} workers, "
          f"4 schedulers; N {a.tasks[0]} and {a.tasks[1]}, {a.iters} iterations a launch, median of {a.reps}")
    hops = {}
    try:
        for name, grid, width, linear in (("chain", 1, 256, False), (f"fan {a.fan}", a.fan, a.width, True)):
            t = {}
            for n in a.tasks:
                d = a.out / f"{name.replace(' ', '')}-n{n}"
                d.mkdir(parents=True, exist_ok=True)
                pk, last = build(n, d, grid=grid, width=width, linear=linear, workers=workers, iters=a.iters)
                t[n] = per_iteration(pk, last, iters=a.iters, reps=a.reps, check=not linear)
                print(f"HOP-LATENCY {name} N {n}: {1e6 * t[n]:.1f} us per iteration", flush=True)
            (n1, n2) = a.tasks
            hops[name] = 1e6 * (t[n2] - t[n1]) / (n2 - n1)
    except (RuntimeError, OSError, AssertionError, subprocess.CalledProcessError) as exc:
        print(f"HOP-LATENCY: FAIL {type(exc).__name__}: {' '.join(str(exc).split())[:400]}")
        return 1
    print("HOP-LATENCY: PASS " + ", ".join(f"{us:.2f} us per hop ({name})" for name, us in hops.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
