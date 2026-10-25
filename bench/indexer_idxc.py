"""Microbench: `triton_candidate_mqa_logits` vs the engine's `torch_candidate_mqa_logits` fallback.

    .venv-gpu/bin/python bench/indexer_idxc.py [--reps 50] [--warmup 10]

Per shape: p50/p95 latency over `--reps` CUDA-event timed calls after `--warmup` calls, achieved
GB/s of KV traffic (valid candidate columns x (128 FP8 bytes + 4 scale bytes) per query, divided by
the graph p50), and the p50 speedup over the torch fallback (eager vs eager, graph vs graph), which
is loaded from index_attn.py by AST because that module imports deep_gemm. `fp8-mma` is the same
kernel with the FP8 x FP8 dot instead of the exact FP16 one.
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from superinfer.kernels.indexer.triton_mqa import triton_candidate_mqa_logits  # noqa: E402

# (name, queries, heads, candidate blocks, block size, page size or None)
SHAPES = [
    ("small", 3, 16, 4, 4, None),
    ("decode-1q", 1, 32, 2048, 8, None),
    ("prefill-chunk", 256, 32, 2048, 8, None),
    ("prefill-64h", 128, 64, 2048, 8, None),
    ("short-cands", 2048, 32, 64, 8, None),
    ("paged-long", 32, 32, 2048, 8, 64),
]


def make_inputs(torch, queries, heads, count, block, page, q_dtype, *, seed, dim=128, device="cuda"):
    """Engine-shaped inputs: FP8 Q (scales folded into the row-aligned weights) or BF16 Q, FP8 keys
    with one fp32 scale per token, -1 padded candidate blocks, unaligned prefill starts or a paged
    table. Returns (q, kv, weights, blocks, block_size, starts, ends, block_table)."""
    g = torch.Generator().manual_seed(20261025 + seed)
    q = torch.randn(queries, heads, dim, generator=g)
    if q_dtype == "fp8":
        q = (q / (q.abs().amax(-1, keepdim=True) / 448)).to(torch.float8_e4m3fn)
    else:
        q = q.to(torch.bfloat16)
    storage = torch.zeros(queries, (heads + 3) // 4 * 4)
    weights = storage[:, :heads]
    weights.copy_(torch.randn(queries, heads, generator=g) * heads**-0.5)
    span = count * block  # every row sees at least its candidates' worth of keys
    lengths = torch.tensor([span - 3 * (i % 64) for i in range(queries)], dtype=torch.int32).clamp(min=block)
    blocks = torch.stack([torch.randperm(count + 2, generator=g)[:count] for _ in range(queries)]).int()
    blocks[:, -2:] = -1
    if page is None:
        starts = torch.tensor([5 * i for i in range(queries)], dtype=torch.int32)
        tokens = int((starts + lengths).max()) + 7
        keys = (torch.randn(tokens, dim, generator=g) * 4).to(torch.float8_e4m3fn)
        sf = torch.rand(tokens, generator=g) + 0.5
        table = None
    else:
        width = (span + page - 1) // page
        pool = queries * width + 3
        starts = torch.zeros(queries, dtype=torch.int32)
        keys = (torch.randn(pool, page, dim, generator=g) * 4).to(torch.float8_e4m3fn)
        sf = (torch.rand(pool, page, 1, generator=g) + 0.5)
        table = torch.randperm(pool, generator=g)[: queries * width].reshape(queries, width).int()
    to = lambda t: None if t is None else t.to(device)  # noqa: E731
    return (to(q), (to(keys), to(sf)), to(weights), to(blocks), block, to(starts), to(starts + lengths), to(table))


def torch_fallback():
    path = ROOT / "deepinfer/model_executor/models/v4_modules/index_attn.py"
    names = {"candidate_token_indices", "torch_candidate_mqa_logits", "_torch_candidate_mqa_chunk"}
    tree = ast.parse(path.read_text())
    body = [node for node in tree.body if getattr(node, "name", None) in names]
    scope = {"torch": torch}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), scope)
    return scope["torch_candidate_mqa_logits"]


def timed(fn, reps, warmup, *, graph=False):
    """p50/p95 microseconds between CUDA events around one call. `graph` replays a captured CUDA graph
    of the call instead, so the number is device time without the Python launch path."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    if graph:
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured):
            fn()
        fn = captured.replay
        fn()
        torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1e3)  # us
    times.sort()
    return times[len(times) // 2], times[min(len(times) - 1, int(len(times) * 0.95))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    args = parser.parse_args()
    reference = torch_fallback()
    print(f"device: {torch.cuda.get_device_name()} sm{''.join(map(str, torch.cuda.get_device_capability()))}, "
          f"torch {torch.__version__}, reps {args.reps} after {args.warmup} warmup")
    print("| shape | Q x H x cols | triton graph p50 us | p95 us | GB/s | triton eager p50 us | fp8-mma graph p50 us "
          "| torch eager p50 us | p95 us | speedup eager | torch graph p50 us | speedup graph |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, queries, heads, count, block, page in SHAPES:
        q, kv, w, blocks, block, starts, ends, table = make_inputs(torch, queries, heads, count, block, page, "fp8", seed=7)
        call = dict(block_table=table)
        local = (blocks.long()[..., None] * block + torch.arange(block, device="cuda")).flatten(1)
        valid = int(((local >= 0) & (local < (ends - starts)[:, None])).sum())
        kv_bytes = valid * (q.shape[-1] + 4)
        def triton_call(**extra):
            return lambda: triton_candidate_mqa_logits(q, kv, w, blocks, block, starts, ends, **call, **extra)

        def torch_call():
            return reference(q, kv, w, blocks, block, starts, ends, **call)

        tri = timed(triton_call(), args.reps, args.warmup, graph=True)
        eager = timed(triton_call(), args.reps, args.warmup)
        fp8 = timed(triton_call(fp8_mma=True), args.reps, args.warmup, graph=True)
        ref_reps = max(5, args.reps // 5)
        ref = timed(torch_call, ref_reps, 2)
        ref_graph = timed(torch_call, ref_reps, 2, graph=True)
        print(f"| {name} | {queries}x{heads}x{blocks.shape[1] * block} | {tri[0]:.1f} | {tri[1]:.1f} | "
              f"{kv_bytes / tri[0] / 1e3:.0f} | {eager[0]:.1f} | {fp8[0]:.1f} | {ref[0]:.1f} | {ref[1]:.1f} | "
              f"{ref[0] / eager[0]:.1f}x | {ref_graph[0]:.1f} | {ref_graph[0] / tri[0]:.1f}x |")


if __name__ == "__main__":
    main()
