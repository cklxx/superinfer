"""Shared runner of the small-op microbenches in bench/small/.

An op script builds one `Op` and hands it to `main`:

    OP = Op(
        name="my_op",
        shapes=[{"tokens": t} for t in (1, 32)],
        make=lambda s, dev: {"x": torch.randn(s["tokens"], 4096, device=dev, dtype=torch.bfloat16)},
        reference=lambda x: x.float() * 2,          # fp32 torch, same device
        impls={"torch": lambda x: x * 2},
        tol=BF16_OUT,
        bytes=lambda s: s["tokens"] * 4096 * 2 * 2,
    )
    if __name__ == "__main__":
        sys.exit(main(OP))

Every shape is checked before it is timed: each impl runs on fresh clones of the inputs and is compared
with the fp32 reference by the scaled max error

    max |impl - reference| / max |reference|

(the metric of tests/server/kernels/numerics). A row whose error exceeds `tol` fails the run.

Timing, per impl and shape, CUDA only:
  eager_us   back-to-back calls on the stream, CUDA events around `iters` calls: host dispatch included,
             which is what an uncaptured decode step pays.
  graph_us   the same calls captured in one CUDA graph and replayed: device time plus inter-kernel gaps,
             which is what a graph-captured decode step pays. `None` when the impl cannot be captured.
  kernels    CUDA kernels launched by one call (torch.profiler).
Both times are the median over `rounds`. GB/s and items/s use graph_us (eager_us when there is no graph).

An op whose impls include `fused` also gets a comparison table (`fusion_table`): per shape, the fused
kernel's graph time and launches against each other CUDA impl of the same shape.

`bound` labels each CUDA row against two floors measured once per process: the graph time of a
one-kernel no-op (launch floor) and the bandwidth of a 256 MiB device copy (copy peak).
  bw       achieved bandwidth >= 50% of the copy peak
  launch   graph_us <= 2 x kernels x launch floor: the call costs about as much as launching it
  latency  neither: the kernels run longer than a launch but leave the memory system idle
"""

from __future__ import annotations

import argparse
import json
import platform
import importlib.util
import statistics
import subprocess
import sys
import time
import types
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any, Callable

import torch

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "artifacts" / "microbench-small"

# bf16 keeps 8 significant bits: one roundoff for the output cast, one for fp32 reduction order.
BF16_OUT = 2 * 2.0**-8
# e4m3 keeps 3 mantissa bits: round-to-nearest moves a value by at most 2^-4 of itself; plus bf16 slack
# for the input or intermediate materialization the unfused path performs.
FP8_OUT = 2.0**-4 + BF16_OUT
# A quantized output against a quantized reference: a 1-ulp bf16 difference upstream of the cast can flip
# one whole e4m3 step, which is <= 2^-3 of the group amax.
FP8_STEP = 2.0**-3
FP8_MAX = 448.0

Tensors = Any  # a tensor, or a tuple/list of tensors


@dataclass(frozen=True)
class Op:
    name: str
    shapes: list[dict[str, int]]
    make: Callable[[dict[str, int], str], dict[str, Any]]
    reference: Callable[..., Tensors]
    impls: dict[str, Callable[..., Tensors]]
    tol: float | Callable[[dict[str, int]], float]  # a float, or one per shape
    bytes: Callable[[dict[str, int]], int] | None = None
    items: Callable[[dict[str, int]], int] | None = None
    # (impl output, reference output, inputs) -> scaled max error; default compares tensors pairwise
    error: Callable[[Tensors, Tensors, dict[str, Any]], float] | None = None
    cuda_only: frozenset[str] = field(default_factory=lambda: frozenset({"triton"}))


def scaled_max_error(out: Tensors, ref: Tensors) -> float:
    outs = out if isinstance(out, (tuple, list)) else (out,)
    refs = ref if isinstance(ref, (tuple, list)) else (ref,)
    assert len(outs) == len(refs), (len(outs), len(refs))
    worst = 0.0
    for o, r in zip(outs, refs, strict=True):
        o, r = o.float(), r.float()
        if not torch.isfinite(o).all():
            return float("inf")
        denom = r.abs().max().item() or 1.0
        worst = max(worst, (o - r).abs().max().item() / denom)
    return worst


def dequant(q: torch.Tensor, sf: torch.Tensor, group: int) -> torch.Tensor:
    """[rows, n] e4m3 with [rows, n // group] fp32 scales -> fp32."""
    rows, n = q.shape
    return (q.float().view(rows, n // group, group) * sf.float().unsqueeze(-1)).view(rows, n)


TILELANG = all(importlib.util.find_spec(name) is not None for name in ("tilelang", "tile_kernels"))


@cache
def deepinfer_ops() -> types.SimpleNamespace:
    """DeepInfer's own TileLang ops (the chain the SM90 path runs today); call only when `TILELANG`.
    `PlatformGPU()` refuses SM89, so the SM90 profile is pinned as the numerics suite does; DeepInfer's
    `norm` issues PDL (`T.pdl_sync` / `T.pdl_trigger`), which SM89 lacks, so both are no-ops here. On SM90
    PDL lets a dependent launch start early, so the launch gap a fusion removes there is smaller."""
    import tilelang.language as T

    T.pdl_sync = lambda *args, **kwargs: None
    T.pdl_trigger = lambda *args, **kwargs: None
    sys.path.insert(0, str(ROOT))
    import deepinfer
    from deepinfer.platform import PlatformGPU, build_profile

    gpu = PlatformGPU.__new__(PlatformGPU)
    gpu.fp8_sf_type = torch.int32
    gpu.profile = build_profile("sm90")
    deepinfer.PLATFORM = gpu
    import tile_kernels
    from tile_kernels.transform import apply_rotary

    from deepinfer.model_executor.layers.tilelang_ops import flash_mla_utils, fused_transform, norm

    return types.SimpleNamespace(
        norm=norm.norm, per_token_cast=tile_kernels.quant.per_token_cast, apply_rotary=apply_rotary,
        fused_transform=fused_transform.fused_norm_rope_hadamard_cast_store_kvcache,
        NormArgs=fused_transform.NormArgs, RopeArgs=fused_transform.RopeArgs,
        convert_kv_index=flash_mla_utils.convert_kv_index,
    )


def _clone(inputs: dict[str, Any]) -> dict[str, Any]:
    return {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}


def _sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def time_eager(fn: Callable[[], Any], device: str, iters: int, rounds: int) -> float:
    for _ in range(3):
        fn()
    _sync(device)
    samples = []
    for _ in range(rounds):
        if device == "cuda":
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iters):
                fn()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end) * 1e3 / iters)
        else:
            t0 = time.perf_counter()
            for _ in range(iters):
                fn()
            samples.append((time.perf_counter() - t0) * 1e6 / iters)
    return statistics.median(samples)


def time_graph(fn: Callable[[], Any], iters: int, rounds: int) -> float | None:
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    try:
        with torch.cuda.stream(stream):
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(iters):
                fn()
    except Exception:  # noqa: BLE001 - an uncapturable impl is a measurement, not a crash
        torch.cuda.synchronize()
        return None
    graph.replay()
    torch.cuda.synchronize()
    samples = []
    for _ in range(rounds):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1e3 / iters)
    return statistics.median(samples)


def count_kernels(fn: Callable[[], Any]) -> int:
    from torch.profiler import ProfilerActivity, profile

    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA], acc_events=True) as prof:
        fn()
        torch.cuda.synchronize()
    return sum(1 for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA
               and not e.name.startswith(("Memcpy", "Memset", "cudaMem")))


_FLOORS: dict[str, Any] = {}


def floors(device: str) -> dict[str, Any]:
    """Launch floor and copy peak of this device, measured once per process."""
    if device != "cuda":
        return {}
    if not _FLOORS:
        one = torch.zeros(1, device="cuda")
        _FLOORS["launch_eager_us"] = time_eager(one.zero_, "cuda", 2000, 5)
        _FLOORS["launch_graph_us"] = time_graph(one.zero_, 200, 5)
        src = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")
        dst = torch.empty_like(src)
        us = time_eager(lambda: dst.copy_(src), "cuda", 20, 5)
        _FLOORS["copy_peak_gbs"] = 2 * src.numel() / us / 1e3
        del src, dst
    return dict(_FLOORS)


def _cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or sys.platform


def device_record(device: str) -> dict[str, Any]:
    import triton

    rec: dict[str, Any] = {"device": device, "torch": torch.__version__, "triton": triton.__version__,
                           "host_cpu": _cpu_name()}
    if device == "cuda":
        major, minor = torch.cuda.get_device_capability()
        rec |= {"name": torch.cuda.get_device_name(), "capability": f"sm{major}{minor}",
                "cuda_runtime": torch.version.cuda}
        try:
            rec["driver"] = subprocess.run(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader", "-i", "0"],
                check=True, capture_output=True, text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError) as exc:
            rec["driver"] = f"unknown ({exc})"
    return rec


def _bound(row: dict[str, Any], fl: dict[str, Any]) -> str | None:
    t = row["graph_us"] or row["eager_us"]
    if not fl or t is None:
        return None
    if row["gbs"] is not None and row["gbs"] >= 0.5 * fl["copy_peak_gbs"]:
        return "bw"
    if row["graph_us"] is not None and row["graph_us"] <= 2 * max(row["kernels"], 1) * fl["launch_graph_us"]:
        return "launch"
    return "latency"


def run(op: Op, device: str, iters: int = 200, rounds: int = 7) -> dict[str, Any]:
    fl = floors(device)
    rows = []
    for shape in op.shapes:
        torch.manual_seed(0)
        inputs = op.make(shape, device)
        ref = op.reference(**_clone(inputs))
        tol = op.tol(shape) if callable(op.tol) else op.tol
        for impl, fn in op.impls.items():
            if impl in op.cuda_only and device != "cuda":
                continue
            out = fn(**_clone(inputs))
            err = op.error(out, ref, inputs) if op.error else scaled_max_error(out, ref)
            bench_inputs = _clone(inputs)
            call = lambda fn=fn, a=bench_inputs: fn(**a)  # noqa: E731
            eager = time_eager(call, device, iters, rounds)
            graph = time_graph(call, iters, rounds) if device == "cuda" else None
            t = graph or eager
            nbytes = op.bytes(shape) if op.bytes else None
            nitems = op.items(shape) if op.items else None
            row = {
                "op": op.name, "shape": dict(shape), "impl": impl,
                "kernels": count_kernels(call) if device == "cuda" else None,
                "eager_us": round(eager, 3), "graph_us": None if graph is None else round(graph, 3),
                "bytes": nbytes, "gbs": None if nbytes is None else round(nbytes / t / 1e3, 2),
                "items_per_s": None if nitems is None else nitems / t * 1e6,
                "max_err": err, "tol": tol, "ok": bool(err <= tol),
            }
            row["bound"] = _bound(row, fl)
            rows.append(row)
    return {"op": op.name, "device": device_record(device), "floors": fl, "iters": iters, "rounds": rounds,
            "rows": rows}


def _fmt(v: Any, spec: str) -> str:
    return "-" if v is None else format(v, spec)


def table(rows: list[dict[str, Any]]) -> str:
    head = "| op | shape | impl | kernels | eager µs | graph µs | GB/s | items/s | max err | tol | ok | bound |"
    lines = [head, "|---|---|---|--:|--:|--:|--:|--:|--:|--:|---|---|"]
    for r in rows:
        shape = " ".join(f"{k}={v}" for k, v in r["shape"].items())
        lines.append(
            f"| {r['op']} | {shape} | {r['impl']} | {_fmt(r['kernels'], 'd')} | {r['eager_us']:.2f} | "
            f"{_fmt(r['graph_us'], '.2f')} | {_fmt(r['gbs'], '.1f')} | {_fmt(r['items_per_s'], '.3g')} | "
            f"{r['max_err']:.2e} | {r['tol']:.1e} | {'yes' if r['ok'] else 'NO'} | {r['bound'] or '-'} |")
    return "\n".join(lines)


def fusion_table(rows: list[dict[str, Any]]) -> str:
    """Per shape of every op with a `fused` impl: its graph time and launches against each other CUDA impl."""
    by_shape: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for r in rows:
        by_shape.setdefault((r["op"], " ".join(f"{k}={v}" for k, v in r["shape"].items())), {})[r["impl"]] = r
    lines = ["| op | shape | fused graph µs | fused kernels | vs | their graph µs | their kernels | saved µs | saved % |",
             "|---|---|--:|--:|---|--:|--:|--:|--:|"]
    for (name, shape), impls in by_shape.items():
        fused = impls.get("fused")
        if fused is None or fused["graph_us"] is None:
            continue
        for impl, base in impls.items():
            if impl == "fused" or base["graph_us"] is None:
                continue
            saved = base["graph_us"] - fused["graph_us"]
            lines.append(f"| {name} | {shape} | {fused['graph_us']:.2f} | {fused['kernels']} | {impl} | "
                         f"{base['graph_us']:.2f} | {base['kernels']} | {saved:+.2f} | {saved / base['graph_us'] * 100:+.0f}% |")
    return "\n".join(lines) if len(lines) > 2 else ""


def header(result: dict[str, Any]) -> str:
    d, fl = result["device"], result["floors"]
    text = f"device: {d.get('name', d['device'])} {d.get('capability', '')} driver {d.get('driver', '-')} " \
           f"torch {d['torch']} triton {d['triton']}"
    if fl:
        text += (f"\nfloors: launch {fl['launch_eager_us']:.2f} µs eager / {fl['launch_graph_us']:.2f} µs graph, "
                 f"copy peak {fl['copy_peak_gbs']:.0f} GB/s")
    return text


def write(result: dict[str, Any], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{result['op']}.json"
    path.write_text(json.dumps(result, indent=1) + "\n")
    return path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", choices=["cuda", "cpu"])
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="directory for <op>.json")
    p.add_argument("--iters", type=int, default=200, help="calls per timed round (and per captured graph)")
    p.add_argument("--rounds", type=int, default=7, help="timed rounds; the median is reported")
    p.add_argument("--only", help="run_all.py: comma-separated op names to run")
    args = p.parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error(f"--device cuda but torch {torch.__version__} has no CUDA device")
    return args


def main(op: Op, argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result = run(op, args.device, args.iters, args.rounds)
    print(header(result))
    print(table(result["rows"]))
    if fused := fusion_table(result["rows"]):
        print(fused)
    print(f"wrote {write(result, args.out)}")
    return 0 if all(r["ok"] for r in result["rows"]) else 1
