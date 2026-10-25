"""Shared runner of the small-op microbenches: timing, launch counting, the error check, the table.

Every case times each variant two ways on the same inputs:

- `graph_us`: CUDA-graph replay of `GRAPH_CALLS` back-to-back calls, divided by the call count. A
  decode step runs under a CUDA graph, so this is the number a fusion changes in production: kernel
  time plus the gaps between dependent kernel nodes, without CPU launch cost.
- `eager_us`: p50 (and p95) of one eager call between CUDA events, after warmup: what the op costs
  when the CPU issues it, launch overhead included.

`launches` is counted, not assumed: the CUDA kernels torch.profiler records for one call. Every case
also carries the variant's error against the case's reference; a case without a check is refused.
"""

from __future__ import annotations

import json
import platform
import statistics
import subprocess
import warnings
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "docs" / "reports" / "artifacts" / "opt-fuse"
GRAPH_CALLS = 20
WARMUP = 20


@dataclass
class Row:
    case: str
    variant: str
    launches: int
    graph_us: float
    eager_p50_us: float
    eager_p95_us: float
    error: float
    extra: dict[str, Any] = field(default_factory=dict)


def device_info() -> dict[str, str]:
    import torch

    driver = subprocess.run(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True, check=False,
    ).stdout.strip()
    major, minor = torch.cuda.get_device_capability()
    return {
        "device": torch.cuda.get_device_name(),
        "capability": f"sm{major}{minor}",
        "driver": driver or "unknown",
        "torch": torch.__version__,
        "cuda": str(torch.version.cuda),
        "triton": __import__("triton").__version__,
        "host": platform.node(),
    }


def count_launches(fn: Callable[[], Any]) -> int:
    import torch
    from torch.profiler import ProfilerActivity, profile

    fn()
    torch.cuda.synchronize()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the profiler warns that it clears events between cycles
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            fn()
            torch.cuda.synchronize()
        return sum(1 for event in prof.events() if event.device_type == torch.autograd.DeviceType.CUDA)


def graph_us(fn: Callable[[], Any], replays: int = 20) -> float:
    import torch

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(GRAPH_CALLS):
            fn()
    for _ in range(3):
        graph.replay()
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(replays):
        start.record()
        graph.replay()
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop) * 1e3 / GRAPH_CALLS)
    return statistics.median(samples)


def eager_us(fn: Callable[[], Any], reps: int) -> tuple[float, float]:
    import torch

    for _ in range(WARMUP):
        fn()
    torch.cuda.synchronize()
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(reps):
        start.record()
        fn()
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop) * 1e3)
    samples.sort()
    return samples[len(samples) // 2], samples[min(len(samples) - 1, int(len(samples) * 0.95))]


def measure(case: str, variant: str, fn: Callable[[], Any], error: float, reps: int, **extra: Any) -> Row:
    if error != error:  # NaN
        raise ValueError(f"{case}/{variant}: error check returned NaN")
    p50, p95 = eager_us(fn, reps)
    return Row(case, variant, count_launches(fn), graph_us(fn), p50, p95, error, extra)


def table(title: str, rows: list[Row], baselines: tuple[str, ...] = ("tilelang", "unfused")) -> str:
    """Markdown table; each `vs <baseline>` column is the graph-time saving of `fused` against that
    variant of the same case (`tilelang` is the chain DeepInfer runs today, `unfused` one launch per op)."""
    head = " | ".join(f"fused vs {name}" for name in baselines)
    lines = [f"### {title}", "",
             f"| case | variant | launches | graph µs/call | eager p50 µs | eager p95 µs | error | {head} |",
             "|---|---|---:|---:|---:|---:|---:|" + "---:|" * len(baselines)]
    by_case: dict[str, dict[str, Row]] = {}
    for row in rows:
        by_case.setdefault(row.case, {})[row.variant] = row
    for row in rows:
        cells = []
        for name in baselines:
            base = by_case[row.case].get(name)
            cells.append(f"{base.graph_us - row.graph_us:+.2f} µs ({(1 - row.graph_us / base.graph_us) * 100:+.0f}%), "
                         f"{base.launches - row.launches} fewer launches" if base is not None and row.variant == "fused" else "")
        lines.append(f"| {row.case} | {row.variant} | {row.launches} | {row.graph_us:.2f} | {row.eager_p50_us:.2f} | "
                     f"{row.eager_p95_us:.2f} | {row.error:.2e} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write(name: str, rows: list[Row], meta: dict[str, Any], out_dir: Path = OUT_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.json"
    path.write_text(json.dumps({"op": name, **meta, "device": device_info(), "graph_calls": GRAPH_CALLS,
                                "rows": [asdict(row) for row in rows]}, indent=1) + "\n")
    return path


def scaled_error(candidate: Any, reference: Any) -> float:
    """max |candidate - reference| / max |reference|, the numerics suite's metric."""
    reference = reference.float()
    return float((candidate.float() - reference).abs().max() / reference.abs().max().clamp(min=1e-30))


def dequant(q: Any, sf: Any, group: int) -> Any:
    rows, n = q.shape
    return (q.float().view(rows, n // group, group) * sf.float().unsqueeze(-1)).view(rows, n)


def deepinfer_ops() -> Any:
    """DeepInfer's own TileLang ops (the chain the SM90 path runs today), or None when TileLang or
    tile-kernels does not import. `PlatformGPU()` refuses SM89, so the SM90 profile is pinned as the
    numerics suite does; DeepInfer's `norm` issues PDL (`T.pdl_sync` / `T.pdl_trigger`), which SM89
    lacks, so both are no-ops here. On SM90 PDL lets a dependent launch start early, so the launch
    gap a fusion removes there is smaller than the one measured here."""
    import importlib.util
    import types

    if any(importlib.util.find_spec(name) is None for name in ("tilelang", "tile_kernels")):
        return None
    import tilelang.language as T
    import torch

    T.pdl_sync = lambda *args, **kwargs: None
    T.pdl_trigger = lambda *args, **kwargs: None
    import deepinfer
    from deepinfer.platform import PlatformGPU, build_profile

    platform = PlatformGPU.__new__(PlatformGPU)
    platform.fp8_sf_type = torch.int32
    platform.profile = build_profile("sm90")
    deepinfer.PLATFORM = platform
    import tile_kernels
    from tile_kernels.transform import apply_rotary

    from deepinfer.model_executor.layers.tilelang_ops import flash_mla_utils, fused_transform, norm

    return types.SimpleNamespace(
        norm=norm.norm, per_token_cast=tile_kernels.quant.per_token_cast, apply_rotary=apply_rotary,
        fused_transform=fused_transform.fused_norm_rope_hadamard_cast_store_kvcache,
        NormArgs=fused_transform.NormArgs, RopeArgs=fused_transform.RopeArgs, convert_kv_index=flash_mla_utils.convert_kv_index,
    )
