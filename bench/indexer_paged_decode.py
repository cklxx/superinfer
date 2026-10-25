"""Microbench: `triton_paged_mqa_logits` vs the engine's `torch_candidate_mqa_logits` (decode_index).

    .venv-gpu/bin/python bench/indexer_paged_decode.py [--reps 200] [--warmup 20] [--sweep]

Per shape: p50/p95 latency over `--reps` CUDA-event-timed CUDA-graph replays after `--warmup`, achieved GB/s of
KV traffic (valid keys x 132 B: 128 B FP8 data + 4 B FP32 scale, the bytes the math must read),
and speedup = torch p50 / triton p50. Candidates are laid out as the caller publishes them:
valid blocks ascending, then -1. `--sweep` times tile/warp/stage configs on the same shapes.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from superinfer.kernels.indexer import paged_decode  # noqa: E402
from superinfer.kernels.indexer.reference import engine_candidate_mqa_logits  # noqa: E402

KV_BYTES = 132

# name, rows, compressed length per row, heads, page size, candidates (blocks, block size) or dense
SHAPES = [
    ("cand bs1 L=64K p64", 1, 65536, 32, 64, (2048, 8)),
    ("cand bs32 L=64K p64", 32, 65536, 32, 64, (2048, 8)),
    ("cand bs32 L=64K p128", 32, 65536, 32, 128, (2048, 8)),
    ("cand bs128 L=256K p64", 128, 262144, 32, 64, (2048, 8)),
    ("cand bs64 L=4K p64", 64, 4096, 32, 64, (2048, 8)),
    ("dense bs1 L=512 p64", 1, 512, 32, 64, None),
    ("dense bs64 L=2K p128", 64, 2048, 32, 128, None),
    ("dense bs8 L=64K p128", 8, 65536, 32, 128, None),
    ("dense bs4 L=256K p64 h64", 4, 262144, 64, 64, None),
]


def make_inputs(rows, length, heads, page_size, candidates, seed=0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    pages_per_row = (length + page_size - 1) // page_size
    num_pages = rows * pages_per_row
    raw = torch.zeros((num_pages, page_size * 132), dtype=torch.uint8, device="cuda")
    data = raw[:, : page_size * 128].view(num_pages, page_size, 128).view(torch.float8_e4m3fn)
    sf = raw[:, page_size * 128 :].view(num_pages, page_size, 4).view(torch.float32)
    for start in range(0, num_pages, 4096):
        chunk = data[start : start + 4096]
        chunk.view(torch.uint8).copy_(torch.randn(chunk.shape, generator=gen, device="cuda").to(torch.float8_e4m3fn).view(torch.uint8))
    sf.copy_(torch.rand(sf.shape, generator=gen, device="cuda") * 0.02 + 0.005)
    table = torch.randperm(num_pages, generator=gen, device="cuda").int().view(rows, pages_per_row)
    lens = torch.full((rows,), length, dtype=torch.int32, device="cuda")
    q = torch.randn((rows, heads, 128), generator=gen, device="cuda").to(torch.float8_e4m3fn)
    weights = torch.randn((rows, heads), generator=gen, device="cuda")
    if candidates is None:
        block_size = page_size
        blocks = torch.arange(pages_per_row, device="cuda", dtype=torch.int32)[None, :].expand(rows, -1)
        valid = rows * length
    else:
        count, block_size = candidates
        usable = (length + block_size - 1) // block_size
        take = min(count, usable)
        blocks = torch.full((rows, count), -1, dtype=torch.int32, device="cuda")
        for row in range(rows):
            blocks[row, :take] = torch.randperm(usable, generator=gen, device="cuda")[:take].sort().values.int()
        valid = rows * min(take * block_size, length)
    return (q, (data, sf), weights, blocks, block_size, torch.zeros_like(lens), lens), table, valid


def timed(fn, reps, warmup):
    """p50/p95 of CUDA-graph replays: decode runs under graphs, so host launch cost is excluded."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    for _ in range(warmup):
        graph.replay()
    torch.cuda.synchronize()
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(reps)]
    for start, end in events:
        start.record()
        graph.replay()
        end.record()
    torch.cuda.synchronize()
    del graph
    samples = sorted(start.elapsed_time(end) * 1e3 for start, end in events)
    return samples[len(samples) // 2], samples[min(len(samples) - 1, int(len(samples) * 0.95))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--sweep", action="store_true")
    args = parser.parse_args()
    reference = engine_candidate_mqa_logits()
    print(f"device: {torch.cuda.get_device_name()} sm{''.join(map(str, torch.cuda.get_device_capability()))}, "
          f"torch {torch.__version__}, reps {args.reps} after {args.warmup} warmup")

    if args.sweep:
        configs = list(itertools.product((32, 64, 128), (4, 8), (1, 2, 3)))
        print("| shape | " + " | ".join(f"N{n} w{w} s{s}" for n, w, s in configs) + " |")
        for name, *shape in SHAPES:
            inputs, table, _ = make_inputs(*shape)
            row = []
            for n, w, s in configs:
                paged_decode.BLOCK_N, paged_decode.NUM_WARPS, paged_decode.NUM_STAGES = n, w, s
                row.append(f"{timed(lambda: paged_decode.triton_paged_mqa_logits(*inputs, block_table=table), 50, 5)[0]:.1f}")
            print(f"| {name} | " + " | ".join(row) + " |")
            del inputs, table
            torch.cuda.empty_cache()
        return

    print("| shape | valid keys | triton p50 us | triton p95 us | GB/s | torch p50 us | torch p95 us | speedup |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for name, *shape in SHAPES:
        inputs, table, valid = make_inputs(*shape)
        p50, p95 = timed(lambda: paged_decode.triton_paged_mqa_logits(*inputs, block_table=table), args.reps, args.warmup)
        torch_reps = max(5, args.reps // 10)
        t50, t95 = timed(lambda: reference(*inputs, block_table=table), torch_reps, max(2, args.warmup // 10))
        gbps = valid * KV_BYTES / (p50 * 1e-6) / 1e9
        print(f"| {name} | {valid} | {p50:.1f} | {p95:.1f} | {gbps:.0f} | {t50:.1f} | {t95:.1f} | {t50 / p50:.1f}x |")
        del inputs, table
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
