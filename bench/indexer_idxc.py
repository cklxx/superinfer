"""Microbench of the `candidate_index` candidates (`superinfer.kernels.indexer.CANDIDATE_INDEX_IMPLS`).

    .venv-gpu/bin/python bench/indexer_idxc.py [--impl triton,handwritten,dense_gather,torch] [--reps 50] [--warmup 10]
    python3 bench/indexer_idxc.py --print-shapes      # JSON shape list for the microbench harness, no device

Per shape and implementation: p50/p95 latency of a replayed CUDA graph of one call over `--reps`
CUDA-event timed replays after `--warmup` calls, and achieved GB/s of KV traffic (valid candidate
columns x (128 FP8 bytes + 4 scale bytes) per query, divided by the p50). `triton` is the shipped
kernel (vLLM's Triton MQA-logits kernel adapted, superinfer/kernels/upstream/vllm/), `triton-fp8mma`
the same kernel with upstream's FP8 x FP8 dot, `handwritten` the earlier in-tree kernel kept as a
reference, `torch` the engine fallback loaded from index_attn.py by AST, and `dense_gather` DeepGEMM's
dense SM90 logits plus a gather; it runs only where deep_gemm imports on SM90 with FP8 Q, flat keys
and 32 or 64 heads, and prints `n/a` otherwise. Each shape ends with `WINNER candidate_index <shape>
<impl> <delta of its p50 vs triton>%`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch = None  # imported in main, so --print-shapes runs without torch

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


def has_dense_gather(q, table) -> bool:
    import importlib.util

    return (importlib.util.find_spec("deep_gemm") is not None and torch.cuda.get_device_capability()[0] == 9
            and q.dtype == torch.float8_e4m3fn and table is None and q.shape[1] in (32, 64))


def main():
    global torch
    parser = argparse.ArgumentParser()
    parser.add_argument("--impl", default="triton,triton-fp8mma,handwritten,dense_gather,torch")
    parser.add_argument("--reps", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--print-shapes", action="store_true")
    args = parser.parse_args()
    if args.print_shapes:
        keys = ("name", "queries", "heads", "candidate_blocks", "block_size", "page_size")
        print(json.dumps({"role": "candidate_index", "q_dtype": "fp8", "head_dim": 128,
                          "shapes": [dict(zip(keys, shape, strict=True)) for shape in SHAPES]}, indent=1))
        return
    import torch as torch_module

    torch = torch_module
    from superinfer.kernels.indexer import candidate_mqa_logits

    impls = args.impl.split(",")
    print(f"device: {torch.cuda.get_device_name()} sm{''.join(map(str, torch.cuda.get_device_capability()))}, "
          f"torch {torch.__version__}, reps {args.reps} after {args.warmup} warmup, CUDA-graph replay")
    print("| shape | Q x H x cols | " + " | ".join(f"{impl} p50 us | p95 us | GB/s" for impl in impls) + " |")
    print("|---|---|" + "---:|---:|---:|" * len(impls))
    winners = []
    for name, queries, heads, count, block, page in SHAPES:
        q, kv, w, blocks, block, starts, ends, table = make_inputs(torch, queries, heads, count, block, page, "fp8", seed=7)
        local = (blocks.long()[..., None] * block + torch.arange(block, device="cuda")).flatten(1)
        valid = int(((local >= 0) & (local < (ends - starts)[:, None])).sum())
        kv_bytes = valid * (q.shape[-1] + 4)
        cells, p50 = [], {}
        for impl in impls:
            extra = {"block_table": table}
            if impl == "triton-fp8mma":
                extra["fp8_mma"] = True
            elif impl == "dense_gather":
                if not has_dense_gather(q, table):
                    cells.append("n/a | n/a | n/a")
                    continue
                extra = {"max_seqlen_k": int((ends - starts).max())}  # no device read inside the graph
            base = impl.removesuffix("-fp8mma")
            args_ = (q, kv, w, blocks, block, starts, ends)
            call = lambda args_=args_, base=base, extra=extra: candidate_mqa_logits(*args_, impl=base, **extra)  # noqa: E731
            reps = max(5, args.reps // 5) if impl == "torch" else args.reps
            t = timed(call, reps, min(args.warmup, 2) if impl == "torch" else args.warmup, graph=True)
            p50[impl] = t[0]
            cells.append(f"{t[0]:.1f} | {t[1]:.1f} | {kv_bytes / t[0] / 1e3:.0f}")
        print(f"| {name} | {queries}x{heads}x{blocks.shape[1] * block} | " + " | ".join(cells) + " |")
        best = min(p50, key=p50.get)
        delta = (p50["triton"] / p50[best] - 1) * 100 if "triton" in p50 else float("nan")
        winners.append(f"WINNER candidate_index {name} {best} {delta:+.1f}%")
    print("\n".join(winners))


if __name__ == "__main__":
    main()
