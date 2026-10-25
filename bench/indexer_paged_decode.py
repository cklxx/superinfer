"""Microbench: the two `triton_paged_mqa_logits` ports vs the engine's `torch_candidate_mqa_logits` (decode_index).

    python bench/indexer_paged_decode.py [--reps 200] [--warmup 20] [--variants vllm,sglang]
    python bench/indexer_paged_decode.py --shapes-json      # the shape list, for lab/microbench.py; no device

Per shape and port: p50/p95 latency over `--reps` CUDA-event-timed CUDA-graph replays after `--warmup`,
achieved GB/s of KV traffic (valid keys x 132 B: 128 B FP8 data + 4 B FP32 scale, the bytes the math must
read), kernels launched per call (torch profiler), max |err| and the minimum per-row top-512 overlap against
the engine's torch fallback, and speedup = torch p50 / port p50. Candidates are laid out as the caller
publishes them: valid blocks ascending, then -1. The last line is `WINNER decode_index <port> <delta>%`: the
port with the lower summed p50, and how much lower than the other port. When `deep_gemm` imports, dense page-64
shapes also time DeepGEMM's SM90 kernel as `index_attn.py` calls it (row `deepgemm`), which decides CR-KXDI-1.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

KV_BYTES = 132
TOPK = 512  # index_topk of the V4.1 checkpoint config
ROLE = "decode_index"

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


def deepgemm_call(inputs, table, page_size):
    """DeepGEMM's SM90 dense paged kernel as index_attn.py calls it (dense rows, page 64 only), or None."""
    try:
        import deep_gemm
    except ImportError:
        return None
    q, (data, _), weights, _, _, _, ends = inputs
    kv_cache = torch.empty(0, dtype=torch.uint8, device=q.device).set_(data.untyped_storage()).view(data.shape[0], page_size, 1, 132)
    klen = ends.unsqueeze(1)
    schedule = deep_gemm.get_paged_mqa_logits_metadata(klen, page_size, deep_gemm.get_num_sms())
    max_kv_len = table.shape[1] * page_size
    return lambda: deep_gemm.fp8_fp4_paged_mqa_logits((q.unsqueeze(1), None), kv_cache, weights, klen, table, schedule, max_kv_len)


def kernels_per_call(fn):
    fn()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    return sum(1 for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA)


def accuracy(out, ref):
    finite = torch.isfinite(ref)
    assert torch.equal(torch.isfinite(out), finite), "valid-column mask differs from the reference"
    err = (out[finite] - ref[finite]).abs().max().item() if finite.any() else 0.0
    overlap = 1.0
    for row in range(ref.shape[0]):
        k = min(TOPK, int(finite[row].sum()))
        if k:
            mine = set(out[row].topk(k).indices.tolist())
            overlap = min(overlap, len(mine & set(ref[row].topk(k).indices.tolist())) / k)
    return err, overlap


def shapes_json():
    return [
        {"role": ROLE, "name": name, "rows": rows, "context": length, "heads": heads, "page_size": page,
         "candidates": None if cand is None else {"blocks": cand[0], "block_size": cand[1]}, "head_dim": 128,
         "q_dtype": "float8_e4m3fn", "kv_bytes_per_token": KV_BYTES, "impls": ["vllm", "sglang", "torch"]}
        for name, rows, length, heads, page, cand in SHAPES
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reps", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--variants", default="vllm,sglang")
    parser.add_argument("--shapes-json", action="store_true", help="print the shape list as JSON lines and exit")
    args = parser.parse_args()
    if args.shapes_json:
        for record in shapes_json():
            print(json.dumps(record))
        return

    global torch
    import torch

    from superinfer.kernels.indexer import paged_decode
    from superinfer.kernels.indexer.reference import engine_candidate_mqa_logits

    variants = args.variants.split(",")
    reference = engine_candidate_mqa_logits()
    print(f"device: {torch.cuda.get_device_name()} sm{''.join(map(str, torch.cuda.get_device_capability()))}, "
          f"torch {torch.__version__}, reps {args.reps} after {args.warmup} warmup")
    print("| shape | valid keys | port | p50 us | p95 us | GB/s | max abs err | top-512 overlap | torch p50 us | speedup |")
    print("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    total = dict.fromkeys(variants, 0.0)
    for name, *shape in SHAPES:
        inputs, table, valid = make_inputs(*shape)
        torch_reps = max(5, args.reps // 10)
        t50, _ = timed(lambda: reference(*inputs, block_table=table), torch_reps, max(2, args.warmup // 10))
        ref = reference(*inputs, block_table=table)
        for variant in variants:
            def call():
                return paged_decode.triton_paged_mqa_logits(*inputs, block_table=table, variant=variant)

            err, overlap = accuracy(call(), ref)
            p50, p95 = timed(call, args.reps, args.warmup)
            total[variant] += p50
            gbps = valid * KV_BYTES / (p50 * 1e-6) / 1e9
            print(f"| {name} | {valid} | {variant} | {p50:.1f} | {p95:.1f} | {gbps:.0f} | {err:.2e} | "
                  f"{overlap:.4f} | {t50:.1f} | {t50 / p50:.1f}x |", flush=True)
        if shape[4] is None and shape[3] == 64:  # the fact set DeepGEMM covers on SM90 (CR-KXDI-1)
            try:
                call = deepgemm_call(inputs, table, shape[3])
                if call is not None:
                    dense = call()[:, : ref.shape[1]]
                    finite = torch.isfinite(ref)
                    err = (dense[finite] - ref[finite]).abs().max().item()
                    p50, p95 = timed(call, args.reps, args.warmup)
                    gbps = valid * KV_BYTES / (p50 * 1e-6) / 1e9
                    print(f"| {name} | {valid} | deepgemm | {p50:.1f} | {p95:.1f} | {gbps:.0f} | {err:.2e} | - | {t50:.1f} | "
                          f"{t50 / p50:.1f}x |", flush=True)
            except Exception as error:  # report and keep measuring the ports
                print(f"| {name} | {valid} | deepgemm | failed: {type(error).__name__}: {error} |", flush=True)
        del inputs, table, ref
        torch.cuda.empty_cache()
    # After all timing: an attached profiler (CUPTI) slows the launches timed after it.
    for name, *shape in SHAPES:
        inputs, table, _ = make_inputs(*shape)
        counts = {v: kernels_per_call(lambda: paged_decode.triton_paged_mqa_logits(*inputs, block_table=table, variant=v))
                  for v in variants}
        print(f"launches per call, {name}: " + ", ".join(f"{v} {n}" for v, n in counts.items()))
        del inputs, table
        torch.cuda.empty_cache()
    winner = min(total, key=total.get)
    others = [v for v in total if v != winner]
    delta = 100.0 * (1 - total[winner] / max(total[v] for v in others)) if others else 0.0
    print(f"summed p50 us: " + ", ".join(f"{v} {t:.1f}" for v, t in total.items()))
    print(f"WINNER {ROLE} {winner} {delta:.1f}%")


if __name__ == "__main__":
    main()
