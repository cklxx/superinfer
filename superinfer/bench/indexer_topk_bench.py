# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measurement only: the indexer layers' top-k selections on V4.1's decode
shapes, every top-k kernel available in the pinned image, against
``torch.topk``.

The index logits kernel has no alternative on SM90 (vLLM, SGLang and
TensorRT-LLM all run DeepGEMM's ``sm90_fp8_paged_mqa_logits``), but the top-k
does. Cases (6 rows, one token plus five drafts, ~156K context, fp32 logits):

- ratio-2 source layers (2, 8, 14): top 512 of 78K positions;
- candidate source (layer 20): top 512 of 156K positions;
- candidate consumers (24-36): top 512 of 156K positions of which only the
  16,384 candidate positions are finite (vLLM masks the rest to -inf);
- layer 20's candidate blocks: top 2048 of 19.5K block scores (vLLM runs
  ``torch.topk`` there).

Logits are indexer-like (a weighted sum of 32 ReLU'd head scores). Each
backend's selection must carry exactly ``torch.topk``'s values (ties may
pick other positions). Timing: a CUDA graph of 20 back-to-back calls on
warm logits (in serving the logits kernel has just written them), median
over replays, per call.

    python3 superinfer/bench/indexer_topk_bench.py [--ctx 156000]
"""

import argparse
import functools
import os
import sys

import torch

ROWS, HEADS = 6, 32


def indexer_logits(rows, width, finite, gen, device):
    """[rows, width] fp32: sum_h w_h relu(s_h), -inf past each row's end
    and outside ``finite`` (a bool [width] mask) when given; row r ends at
    width - (rows - 1 - r), as the drafts' causal ends."""
    out = torch.empty(rows, width, device=device)
    w = torch.rand(HEADS, device=device, generator=gen)
    for c in range(0, width, 16384):
        n = min(16384, width - c)
        s = torch.randn(rows, n, HEADS, device=device, generator=gen)
        out[:, c : c + n] = (s.relu() * w).sum(-1)
    ends = width - (rows - 1 - torch.arange(rows, device=device))
    cols = torch.arange(width, device=device)
    dead = cols[None] >= ends[:, None]
    if finite is not None:
        dead |= ~finite[None]
    out.masked_fill_(dead, float("-inf"))
    return out, ends.to(torch.int32)


def backends(k):
    """Name -> fn(logits, ends, out) writing int32 indices (-1 padded)."""
    import vllm._custom_ops as ops  # noqa: F401  (registers torch.ops._C)

    ws = torch.empty(1024 * 1024, dtype=torch.uint8, device="cuda")

    def coop(x, ends, out):
        torch.ops._C.cooperative_topk(x, ends, out, ws, k, x.shape[1])

    def persistent(x, ends, out):
        torch.ops._C.persistent_topk(x, ends, out, ws, k, x.shape[1])

    def per_row(x, ends, out):
        torch.ops._C.top_k_per_row_decode(
            x, 1, ends, out, x.shape[0], x.stride(0), x.stride(1), k
        )

    def flashinfer(algo):
        from flashinfer.topk import top_k_ragged_transform

        def run(x, ends, out):
            os.environ["FLASHINFER_TOPK_ALGO"] = algo
            zero = torch.zeros_like(ends)
            out.copy_(top_k_ragged_transform(x, zero, ends, k, dsa_graph_safe=True))

        return run

    def torch_topk(x, ends, out):
        out.copy_(x.topk(k, dim=-1).indices)

    return {
        "torch.topk": torch_topk,
        "vLLM cooperative_topk": coop,
        "vLLM persistent_topk": persistent,
        "vLLM top_k_per_row_decode": per_row,
        "FlashInfer ragged, radix": flashinfer("default"),
        "FlashInfer ragged, CUB": flashinfer("cub"),
    }


def check(x, out, k) -> bool:
    want = x.topk(k, dim=-1).values
    got = x.gather(1, out.clamp_min(0).long())
    got = got.masked_fill(out < 0, float("-inf")).sort(-1, descending=True).values
    return torch.equal(got, want)


def time_us(fn, n=20, reps=30) -> float:
    fn()
    torch.accelerator.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(n):
            fn()
    for _ in range(5):
        g.replay()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t = []
    for _ in range(reps):
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        t.append(a.elapsed_time(b) * 1e3 / n)
    return sorted(t)[len(t) // 2]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, default=156000)
    ap.add_argument("--candidates", type=int, default=16384)
    a = ap.parse_args()
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(20261030)
    L = a.ctx
    assert L % 8 == 0
    pick = torch.zeros(L // 8, 8, dtype=torch.bool, device=dev)
    pick[torch.randperm(L // 8, device=dev, generator=gen)[: a.candidates // 8]] = True
    pick = pick.view(-1)
    cases = [
        ("ratio-2 sources, top 512 of L/2", L // 2, None, 512),
        ("candidate source, top 512 of L", L, None, 512),
        ("candidate consumers, top 512 of 16K finite in L", L, pick, 512),
        ("layer 20 blocks, top 2048 of L/8", L // 8, None, 2048),
    ]
    name = torch.cuda.get_device_name()
    ok = True
    for label, width, finite, k in cases:
        x, ends = indexer_logits(ROWS, width, finite, gen, dev)
        out = torch.empty(ROWS, k, dtype=torch.int32, device=dev)
        print(f"=== {label}: {ROWS} rows x {width}, k {k}")
        for bname, fn in backends(k).items():
            try:
                out.fill_(-1)
                fn(x, ends, out)
                torch.accelerator.synchronize()
                good = check(x, out, k)
                us = time_us(functools.partial(fn, x, ends, out))
            except Exception as e:  # unsupported shape or arch
                print(f"  {bname:40s} n/a ({type(e).__name__}: {str(e)[:80]})")
                continue
            ok &= good
            print(
                f"  {bname:40s} MEASURED {us:8.2f} us/call ({name}) "
                f"values match torch.topk: {good}"
            )
    print(f"INDEXER-TOPK-BENCH {'DONE' if ok else 'MISMATCH'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
