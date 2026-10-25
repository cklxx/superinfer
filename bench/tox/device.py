"""Run one synthetic decode step of a `model.Graph` on the local GPU and measure it per op.

Every op becomes a device program at its real shapes:

- `real`: the in-tree torch code itself (`torch_sparse_decode`, `torch_candidate_mqa_logits`,
  `non_mx_index_query`, the eager casts), loaded from the deepinfer source by name with `ast`, so no
  vendor package is imported and the file is not copied.
- `gemm`: one cuBLAS call at the op's (n, k, rows); FP8 through `torch._scaled_mm`. Grouped and batched
  GEMMs are one call over the stacked weights: same bytes, same single launch.
- `stream`: one Triton launch that reads and writes the op's bytes, for the TileLang/DeepGEMM/DeepEP
  kernels this box does not have. It reproduces a launch moving those bytes, not the kernel's math.
- `topk`: `torch.topk` over the live width, standing in for `deep_select.topk`.

The step runs in execution order. One profiled eager step gives each op's kernel count and kernel names
(kernels attributed through the launch's correlation id to the op's `record_function` range). Each
distinct program is then costed as decode pays it (`time_programs`): activation-sized ones replayed back
to back from a CUDA graph, weight- and KV-reading ones profiled after a read-only L2 flush plus their
launches at the measured graph floor. The whole step is also captured once; the sum of the per-op costs
against that captured step is the consistency check printed with every run.
"""

from __future__ import annotations

import ast
import subprocess
from collections import Counter, defaultdict
from collections.abc import Callable
from functools import cache
from typing import Any

import torch

from bench.tox.model import LAUNCH_US, REPO, Graph, Layer, Op

Program = Callable[[], object]
COLD_BYTES = 1 << 20  # a call moving more than this is timed with L2 flushed: weights and KV come from HBM


@cache
def source_functions(path: str, *names: str) -> dict[str, Callable[..., Any]]:
    """Top-level functions of a repo file, compiled alone: the module's imports are not executed."""
    tree = ast.parse((REPO / path).read_text(), filename=path)
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    missing = set(names) - {node.name for node in nodes}
    if missing:
        raise LookupError(f"{path}: no top-level function {sorted(missing)}")
    namespace: dict[str, Any] = {"torch": torch, "__name__": f"tox:{path}"}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(REPO / path), "exec"), namespace)  # noqa: S102
    return {name: namespace[name] for name in names}


def device_info() -> dict[str, Any]:
    props = torch.cuda.get_device_properties(0)
    try:
        driver = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader", "-i", "0"],
                                capture_output=True, text=True, timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        driver = None
    import triton

    return {
        "name": props.name, "capability": f"sm{props.major}{props.minor}", "sms": props.multi_processor_count,
        "memory_gb": round(props.total_memory / 2**30, 1), "l2_mb": props.L2_cache_size / 2**20, "driver": driver,
        "cuda": torch.version.cuda, "torch": torch.__version__, "triton": triton.__version__,
    }


# ------------------------------------------------------------------------------------------ programs


def _stream_kernel():
    import triton
    import triton.language as tl

    @triton.jit
    def stream(src, dst, n_read, n_write, BLOCK: tl.constexpr):  # noqa: ANN001, N803
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(src + offs, mask=offs < n_read, other=0)
        tl.store(dst + offs, x, mask=offs < n_write)

    return stream


class Programs:
    """Device programs per (op, layer), with buffers shared between layers of one kind unless `distinct`."""

    def __init__(self, graph: Graph, distinct: bool, seed: int = 0) -> None:
        self.graph, self.d, self.distinct = graph, graph.dims, distinct
        self.dev = torch.device("cuda")
        self.gen = torch.Generator(device=self.dev).manual_seed(seed)
        self._stream = _stream_kernel()
        self._cache: dict[tuple, Program] = {}
        self.cold: dict[int, bool] = {}  # id(program) -> time it with a cold L2
        self._one = torch.ones((), device=self.dev)
        backend = "deepinfer/model_executor/layers/attention_backend.py"
        index = "deepinfer/model_executor/models/v4_modules/index_attn.py"
        self.fn = {
            **source_functions(backend, "_sparse_attention_selected", "_selected_cache_tokens", "torch_sparse_decode"),
            **source_functions(index, "non_mx_index_query", "candidate_token_indices", "_torch_candidate_mqa_chunk",
                               "torch_candidate_mqa_logits"),
        }

    def get(self, op: Op, layer: Layer | None) -> Program:
        key = (op.key, layer.idx if self.distinct and layer is not None else self._shape_key(op, layer))
        if key not in self._cache:
            program = self._cache[key] = self._build(op, layer)
            self.cold[id(program)] = op.surrogate == "gemm" or op.torch_fallback or op.bytes(self.d, layer) > COLD_BYTES
        return self._cache[key]

    def _shape_key(self, op: Op, layer: Layer | None) -> tuple:
        if layer is None:
            return ()
        return (op.bytes(self.d, layer), layer.ratio, layer.sparse, layer.candidate_consumer, layer.candidate_source)

    # -- builders

    def _build(self, op: Op, layer: Layer | None) -> Program:
        if op.surrogate == "real":
            return getattr(self, "_real_" + op.key.replace(".", "_"))(layer)
        if op.surrogate == "gemm":
            gemm = self._gemm(*op.gemm(self.d, layer))
            if op.launches == 2:  # per_token_cast in front of the GEMM
                cast = self._stream_bytes(self.d.tokens * self.d.head_dim * 3)
                return lambda: (cast(), gemm())
            return gemm
        if op.surrogate == "topk":
            return self._topk(op, layer)
        return self._stream_bytes(op.bytes(self.d, layer))

    def _stream_bytes(self, nbytes: int) -> Program:
        n = max(1, nbytes // 8)  # half read, half written, as int32 words
        src = torch.zeros(n, dtype=torch.int32, device=self.dev)
        dst = torch.empty(n, dtype=torch.int32, device=self.dev)
        grid = ((n + 1023) // 1024,)
        return lambda: self._stream[grid](src, dst, n, n, BLOCK=1024)

    def _gemm(self, n: int, k: int, rows: int, dtype: str) -> Program:
        rows = (rows + 15) // 16 * 16
        if dtype == "fp8":
            a = torch.randn(rows, k, device=self.dev, generator=self.gen).to(torch.float8_e4m3fn)
            w = torch.randn(n, k, device=self.dev, generator=self.gen).to(torch.float8_e4m3fn)
            one = self._one
            return lambda: torch._scaled_mm(a, w.t(), one, one, out_dtype=torch.bfloat16)
        a = torch.randn(rows, k, device=self.dev, dtype=torch.bfloat16, generator=self.gen)
        w = torch.randn(n, k, device=self.dev, dtype=torch.bfloat16, generator=self.gen)
        return lambda: torch.mm(a, w.t())

    def _topk(self, op: Op, layer: Layer) -> Program:
        d = self.d
        if op.key == "index.block_topk":
            width, k, dtype = d.klen(layer.ratio) // d.candidate_block_size, d.candidate_blocks, torch.bfloat16
        else:
            from bench.tox.model import _topk_width

            width, k, dtype = _topk_width(d, layer), d.topk, torch.float32
        scores = torch.randn(d.tokens, width, device=self.dev, generator=self.gen).to(dtype)
        k = min(k, width)
        return lambda: torch.topk(scores, k, dim=-1, sorted=False)

    def _fp8_bytes(self, *shape: int) -> torch.Tensor:
        """uint8 storage holding finite E4M3 values (|x| < 2)."""
        return torch.randint(0, 0x40, shape, dtype=torch.uint8, device=self.dev, generator=self.gen)

    def _kv_cache(self, slots_per_page: int, pages: int) -> torch.Tensor:
        """V4.1 FP8 KV records [pages, page, 1, 528]: 512 E4M3 bytes + 16 UE8M0 exponents of 2^0."""
        cache = self._fp8_bytes(pages, slots_per_page, 1, 528)
        cache[..., 512:] = 127
        return cache

    def _slots(self, rows: int, width: int, total: int) -> torch.Tensor:
        return torch.randint(0, total, (rows, width), dtype=torch.int32, device=self.dev, generator=self.gen)

    # -- the in-tree torch code

    def _real_attn_torch_sparse_decode(self, layer: Layer) -> Program:
        d = self.d
        q = torch.randn(d.tokens, d.heads, d.head_dim, device=self.dev, dtype=torch.bfloat16, generator=self.gen)
        swa = self._kv_cache(d.window, d.batch)
        swa_idx = self._slots(d.tokens, d.window, d.batch * d.window)
        sink = torch.zeros(d.heads, device=self.dev)
        scale = d.head_dim**-0.5
        decode = self.fn["torch_sparse_decode"]
        if not layer.sparse:
            return lambda: decode(q, swa, swa_idx, scale, sink, None, None, None, None, d.head_dim)
        page = d.block_size // layer.ratio
        pages = d.batch * -(-d.context // d.block_size)
        ca = self._kv_cache(page, pages)
        ca_idx = self._slots(d.tokens, d.topk, pages * page)
        return lambda: decode(q, swa, swa_idx, scale, sink, None, ca, ca_idx, None, d.head_dim)

    def _index_inputs(self, layer: Layer) -> dict[str, torch.Tensor]:
        d = self.d
        page = d.block_size // layer.ratio
        live = -(-d.context // d.block_size)
        pages = d.batch * live + 1
        table = torch.zeros(d.tokens, d.max_blocks, dtype=torch.int32, device=self.dev)
        rows = torch.arange(d.tokens, device=self.dev) // (d.tokens // d.batch)
        table[:, :live] = (rows[:, None] * live + torch.arange(live, device=self.dev)[None, :] + 1).to(torch.int32)
        return {
            "q": self._fp8_bytes(d.tokens, d.index_heads, d.index_head_dim).view(torch.float8_e4m3fn),
            "cache": self._fp8_bytes(pages, page, d.index_head_dim).view(torch.float8_e4m3fn),
            "sf": torch.rand(pages, page, device=self.dev, generator=self.gen),
            "weights": torch.randn(d.tokens, d.index_heads, device=self.dev, generator=self.gen),
            "lengths": torch.full((d.tokens,), d.klen(layer.ratio), dtype=torch.int32, device=self.dev),
            "table": table,
        }

    def _real_index_torch_logits_dense(self, layer: Layer) -> Program:
        x = self._index_inputs(layer)
        logits = self.fn["torch_candidate_mqa_logits"]
        page, q, lengths, table = self.d.block_size // layer.ratio, x["q"], x["lengths"], x["table"]

        def run() -> torch.Tensor:  # index_attn.py `_compute_decode_p_sum`, the candidate_blocks=None branch
            blocks = torch.arange(table.shape[1], device=q.device)[None, :].expand(q.shape[0], -1)
            return logits(q, (x["cache"], x["sf"]), x["weights"], blocks, page, torch.zeros_like(lengths), lengths, block_table=table)

        return run

    def _real_index_torch_logits_candidate(self, layer: Layer) -> Program:
        d = self.d
        x = self._index_inputs(layer)
        logits = self.fn["torch_candidate_mqa_logits"]
        block = d.candidate_block_size // layer.ratio
        blocks = self._slots(d.tokens, d.candidate_blocks, max(1, d.klen(layer.ratio) // block))
        q, lengths, table = x["q"], x["lengths"], x["table"]
        return lambda: logits(q, (x["cache"], x["sf"]), x["weights"], blocks, block, torch.zeros_like(lengths), lengths,
                              block_table=table)

    def _real_index_non_mx_query(self, layer: Layer) -> Program:
        d = self.d
        q = self._fp8_bytes(d.tokens, d.index_heads, d.index_head_dim).view(torch.float8_e4m3fn)
        q_scale = torch.rand(d.tokens, d.index_heads, 1, device=self.dev, generator=self.gen)
        weights = torch.randn(d.tokens, d.index_heads, device=self.dev, dtype=torch.bfloat16, generator=self.gen)
        query = self.fn["non_mx_index_query"]
        return lambda: query(q, q_scale, weights)

    def _real_attn_index_weights_cast(self, layer: Layer) -> Program:
        d = self.d
        out = torch.randn(d.tokens, d.head_dim * 2 + d.index_heads + 8, device=self.dev, generator=self.gen)
        weights = out[:, -d.index_heads - 8 : -8]  # a split view of the FP32 projection output
        return lambda: weights.bfloat16()

    def _real_index_candidate_init(self, layer: Layer) -> Program:
        d = self.d
        return lambda: torch.full((d.tokens, d.candidate_blocks), -1, device=self.dev, dtype=torch.int32)

    def _real_index_psum_to_bf16(self, layer: Layer) -> Program:
        from bench.tox.model import _psum_width

        width = _psum_width(self.d, layer)
        p_sum = torch.randn(self.d.tokens, (width + 255) // 256 * 256, device=self.dev, generator=self.gen)[:, :width]
        return lambda: p_sum.to(torch.bfloat16)


# ---------------------------------------------------------------------------------------- measuring


Step = list[tuple[Op, Layer | None, Program]]


def build_step(graph: Graph, programs: Programs) -> Step:
    """Ops in execution order: step-scope ops before the layers, then every layer, then the tail."""
    head = [op for op in graph.ops if op.count is None and not op.key.startswith(("step.final", "step.output", "step.lm",
                                                                                     "step.candidate"))]
    tail = [op for op in graph.ops if op.count is None and op not in head]
    per_layer = [op for op in graph.ops if op.count is not None]
    step: Step = [(op, None, programs.get(op, None)) for op in head]
    for layer in graph.layers:
        for op in per_layer:
            for _ in range(op.count(layer)):
                step.append((op, layer, programs.get(op, layer)))
    step += [(op, None, programs.get(op, None)) for op in tail]
    return step


def capture_check(step: Step, stream: torch.cuda.Stream) -> dict[str, str]:
    """Capture each distinct program alone in a CUDA graph; the result is the op's graph-safety verdict.

    Every program has already run on `stream` (cuBLAS workspaces exist), as the engine's warmup does.
    """
    verdict: dict[str, str] = {}
    seen: set[int] = set()
    for op, _, program in step:
        if id(program) in seen:
            continue
        seen.add(id(program))
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph, stream=stream):
                program()
            graph.replay()
            torch.cuda.synchronize()
            verdict.setdefault(op.key, "ok")
        except Exception as exc:  # capture rejects host syncs, legacy-stream work, pageable copies
            torch.cuda.synchronize()
            verdict[op.key] = f"breaks: {type(exc).__name__}: {str(exc).splitlines()[0][:120]}"
    return verdict


def warmup(step: Step, stream: torch.cuda.Stream) -> None:
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _run(step)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()


def _run(step: Step) -> None:
    for _, _, program in step:
        program()


def _profile(entries: list[tuple[str, Program, Program | None]]) -> dict[str, dict[str, Any]]:
    """Kernels and summed device µs per label; each entry is (label, program, untimed preamble or None)."""
    import bisect

    from torch.profiler import ProfilerActivity, profile, record_function

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for label, program, preamble in entries:
            if preamble is not None:
                preamble()
            with record_function(f"tox|{label}"):
                program()
        torch.cuda.synchronize()
    cpu, cuda = torch.autograd.DeviceType.CPU, torch.autograd.DeviceType.CUDA
    events = list(prof.profiler.kineto_results.events())
    ranges = sorted((e.start_ns(), e.start_ns() + e.duration_ns(), e.name()[4:]) for e in events
                    if e.name().startswith("tox|") and e.device_type() == cpu)
    launch_at = {e.correlation_id(): e.start_ns() for e in events
                 if e.device_type() == cpu and any(api in e.name() for api in ("Launch", "Memset", "Memcpy"))}
    starts = [r[0] for r in ranges]
    out: dict[str, dict[str, Any]] = defaultdict(lambda: {"kernels": 0, "device_us": 0.0, "names": Counter()})
    unattributed = 0
    for e in events:
        if e.device_type() != cuda or e.name().startswith("tox|"):
            continue
        t = launch_at.get(e.correlation_id())
        i = bisect.bisect_right(starts, t) - 1 if t is not None else -1
        if i < 0 or t > ranges[i][1]:
            unattributed += 1  # the preamble's kernels land here too
            continue
        row = out[ranges[i][2]]
        row["kernels"] += 1
        row["device_us"] += e.duration_ns() / 1e3
        row["names"][e.name()[:90]] += 1
    if unattributed:
        out["(unattributed)"]["kernels"] = unattributed
    return dict(out)


def profile_step(step: Step) -> dict[str, dict[str, Any]]:
    """Kernels and summed device µs per op key for one eager step."""
    _run(step)
    torch.cuda.synchronize()
    return _profile([(op.key, program, None) for op, _, program in step])


def time_eager(step: Step, iters: int) -> float:
    _run(step)
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        _run(step)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def time_graph(step: Step, iters: int, stream: torch.cuda.Stream | None = None) -> float:
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        _run(step)
    graph.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        graph.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def _replay_ms(programs: list[Program], stream: torch.cuda.Stream, replays: int = 5, trials: int = 3) -> float:
    """Median over trials of the mean ms per replay of one graph holding `programs` in order."""
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for program in programs:
            program()
    graph.replay()
    torch.cuda.synchronize()
    times = []
    for _ in range(trials):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(replays):
            graph.replay()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) / replays)
    del graph
    return sorted(times)[len(times) // 2]


def time_programs(step: Step, programs: Programs, stream: torch.cuda.Stream, floor_us: float, hot_reps: int = 32,
                  cold_reps: int = 3) -> dict[int, float]:
    """µs per call of every distinct program as decode pays it.

    Hot programs (activation-sized inputs, which sit in L2 in decode too) repeat back to back in one CUDA
    graph. Cold ones (weights, KV) are profiled right after an L2 flush: the median summed kernel time over
    `cold_reps` calls, plus each launch at the graph floor measured on this device.
    """
    # A read-only flush: evicted lines are clean, so the timed op pays no write-back of the flush.
    flush_buf = torch.ones(int(torch.cuda.get_device_properties(0).L2_cache_size // 2), dtype=torch.int32, device="cuda")
    flush = lambda: flush_buf.sum()  # noqa: E731
    out: dict[int, float] = {}
    cold: list[Program] = []
    for _, _, program in step:
        if id(program) in out or any(program is c for c in cold):
            continue
        if programs.cold[id(program)]:
            cold.append(program)
        else:
            out[id(program)] = _replay_ms([program] * hot_reps, stream) / hot_reps * 1e3
    runs = [_profile([(str(i), program, flush) for i, program in enumerate(cold)]) for _ in range(cold_reps)]
    for i, program in enumerate(cold):
        samples = sorted(run[str(i)]["device_us"] for run in runs)
        out[id(program)] = samples[len(samples) // 2] + runs[0][str(i)]["kernels"] * floor_us
    return out


def launch_floor(iters: int = 2000) -> dict[str, float]:
    """µs per empty Triton launch, eager and replayed from a graph: what a zero-byte kernel costs here."""
    stream = _stream_kernel()
    buf = torch.zeros(1, dtype=torch.int32, device="cuda")
    one = lambda: stream[(1,)](buf, buf, 0, 0, BLOCK=1024)  # noqa: E731
    step: Step = [(None, None, one)] * iters  # type: ignore[list-item]
    return {"eager_us": time_eager(step, 3) * 1e3 / iters, "graph_us": time_graph(step, 3) * 1e3 / iters}


def measure(graph: Graph, distinct: bool, iters: int = 20) -> dict[str, Any]:
    programs = Programs(graph, distinct)
    step = build_step(graph, programs)
    stream = torch.cuda.Stream()
    warmup(step, stream)
    verdict = capture_check(step, stream)
    breakers = {key for key, v in verdict.items() if v != "ok"}
    captured = [entry for entry in step if entry[0].key not in breakers]
    per_op = profile_step(step)
    eager_ms = time_eager(step, iters)
    graph_ms = time_graph(captured, iters, stream)
    floor = launch_floor()
    call_us = time_programs(captured, programs, stream, floor["graph_us"])
    for op, _, program in captured:
        per_op[op.key]["graph_us"] = per_op[op.key].get("graph_us", 0.0) + call_us[id(program)]
    kernels = sum(row["kernels"] for key, row in per_op.items() if key != "(unattributed)")
    kernel_ms = sum(row["device_us"] for row in per_op.values()) / 1e3
    ops_ms = sum(row.get("graph_us", 0.0) for row in per_op.values()) / 1e3
    return {
        "device": device_info(), "launch_floor": floor, "verdict": verdict, "per_op": per_op,
        "step": {"eager_ms": eager_ms, "graph_ms": graph_ms, "sum_of_ops_graph_ms": ops_ms,
                 "profiled_kernel_ms": kernel_ms, "kernels": kernels, "ops": len(step), "iters": iters,
                 "programs": len({id(p) for _, _, p in step}), "distinct_buffers": distinct,
                 "graph_excludes": sorted(breakers)},
    }


def merge(rows: list[dict[str, Any]], graph: Graph, run: dict[str, Any]) -> list[dict[str, Any]]:
    """Fold a device run into the estimate rows: measured launches, ms per step, share, capture verdict, and the
    graph projection for the target: bytes at HBM peak plus launches at the empty-kernel graph floor measured here."""
    floor_us = run["launch_floor"]["graph_us"]
    total = 0.0
    for row in rows:
        got = run["per_op"].get(row["key"], {"kernels": 0, "device_us": 0.0, "names": Counter()})
        row["measured_launches"] = got["kernels"]
        row["measured_kernel_ms"] = got["device_us"] / 1e3  # eager, under the profiler
        row["measured_ms"] = got.get("graph_us", got["device_us"]) / 1e3  # replayed from a CUDA graph
        row["measured_names"] = dict(got["names"].most_common(3))
        verdict = run["verdict"].get(row["key"])
        if verdict is not None:
            row["graph"], row["graph_source"] = verdict, "measured"
        if row["torch_fallback"] and row["calls"]:
            row["launches"], row["launches_source"] = got["kernels"], "measured"
            row["launch_ms"] = row["launches"] * LAUNCH_US / 1e3
            row["est_ms"] = row["launch_ms"] + row["bw_ms"]
        row["proj_ms"] = row["bw_ms"] + row["launches"] * floor_us / 1e3
        total += row["measured_ms"]
    for row in rows:
        row["measured_share"] = row["measured_ms"] / total if total else 0.0
    est_total = sum(row["est_ms"] for row in rows)
    for row in rows:
        row["est_share"] = row["est_ms"] / est_total
    return rows
