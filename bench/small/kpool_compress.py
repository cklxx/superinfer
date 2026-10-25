"""GLM-5.3 indexer kpool compress: 4 tokens -> 1 FP8 index-K entry written into the paged index cache.

Per pool: softmax(slot_score + ape) over the 4 slots, weighted sum of slot_k -> bf16 -> Hadamard-128
-> bf16 -> FP8 with a power-of-two per-vector scale, written at `loc` into the indexer cache
[pages, 64, 128 + 4] uint8 (64 x 128 fp8 K, then 64 fp32 scales per page). tokens 1 is one decode step
closing one pool; tokens 32 is a prefill chunk of 8 pools.

The Triton impl is vLLM `vllm/models/glm5next/nvidia/ops/kpool_compress.py`
(`_kpool_softmax_rotate_write_cache_kernel`, Apache-2.0) reduced to the plain fp32-scale cache write.
"""

from __future__ import annotations

import math
import sys

import torch
import triton
import triton.language as tl

from _runner import BF16_OUT, FP8_MAX, FP8_OUT, Op, main

POOL, HEAD, PAGE, PAGES = 4, 128, 64, 8
PAGE_BYTES = PAGE * (HEAD + 4)


@triton.jit
def _hadamard128_stage(x, GROUPS: tl.constexpr, STRIDE: tl.constexpr):
    x3 = tl.reshape(x, (GROUPS, 2, STRIDE))
    x3 = tl.trans(x3, 0, 2, 1)
    a, b = tl.split(x3)
    x3 = tl.join(a + b, a - b)
    x3 = tl.trans(x3, 0, 2, 1)
    return tl.reshape(x3, (128,))


@triton.jit
def _hadamard128(x):
    x = _hadamard128_stage(x, 64, 1)
    x = _hadamard128_stage(x, 32, 2)
    x = _hadamard128_stage(x, 16, 4)
    x = _hadamard128_stage(x, 8, 8)
    x = _hadamard128_stage(x, 4, 16)
    x = _hadamard128_stage(x, 2, 32)
    x = _hadamard128_stage(x, 1, 64)
    return x * 0.08838834764831845  # 1/sqrt(128)


@triton.jit
def _kpool_kernel(k_ptr, score_ptr, ape_ptr, loc_ptr, buf_fp8_ptr, buf_fp32_ptr,
                  POOL: tl.constexpr, HEAD: tl.constexpr, PAGE: tl.constexpr, PAGE_BYTES: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, HEAD)
    max_score = tl.full((HEAD,), -float("inf"), tl.float32)
    for slot in tl.static_range(POOL):
        s = tl.load(score_ptr + (row * POOL + slot) * HEAD + offs).to(tl.float32)
        max_score = tl.maximum(max_score, s + tl.load(ape_ptr + slot * HEAD + offs))
    acc = tl.zeros((HEAD,), tl.float32)
    denom = tl.zeros((HEAD,), tl.float32)
    for slot in tl.static_range(POOL):
        s = tl.load(score_ptr + (row * POOL + slot) * HEAD + offs).to(tl.float32)
        p = tl.exp(s + tl.load(ape_ptr + slot * HEAD + offs) - max_score)
        denom += p
        acc += p * tl.load(k_ptr + (row * POOL + slot) * HEAD + offs).to(tl.float32)
    x = (acc / denom).to(tl.bfloat16).to(tl.float32)
    x = _hadamard128(x).to(tl.bfloat16).to(tl.float32)
    scale = tl.exp2(tl.ceil(tl.log2(tl.maximum(tl.max(tl.abs(x), axis=0), 1e-4) / 448.0)))
    q = tl.minimum(tl.maximum(x / scale, -448.0), 448.0)
    loc = tl.load(loc_ptr + row)
    page, slot_in_page = loc // PAGE, loc % PAGE
    tl.store(buf_fp8_ptr + page * PAGE_BYTES + slot_in_page * HEAD + offs, q.to(tl.float8e4nv))
    tl.store(buf_fp32_ptr + page * (PAGE_BYTES // 4) + (PAGE * HEAD) // 4 + slot_in_page, scale)


def kpool_triton(slot_k, slot_score, ape, loc, cache, hadamard):
    _kpool_kernel[(slot_k.shape[0],)](slot_k, slot_score, ape, loc, cache.view(torch.float8_e4m3fn),
                                      cache.view(torch.float32), POOL=POOL, HEAD=HEAD, PAGE=PAGE,
                                      PAGE_BYTES=PAGE_BYTES, num_warps=1)
    return cache


def _cache_views(cache):
    flat = cache.view(cache.shape[0], -1)
    k = flat[:, : PAGE * HEAD].view(-1, PAGE, HEAD).view(torch.float8_e4m3fn)
    return k, flat[:, PAGE * HEAD:].view(torch.float32)


def kpool_torch(slot_k, slot_score, ape, loc, cache, hadamard):
    prob = torch.softmax(slot_score.float() + ape, dim=1)
    x = (prob * slot_k.float()).sum(dim=1).to(torch.bfloat16)
    x = (x.float() @ hadamard).to(torch.bfloat16).float()
    scale = torch.exp2(torch.ceil(torch.log2(x.abs().amax(dim=-1).clamp_min(1e-4) / FP8_MAX)))
    q = (x / scale[:, None]).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    k_view, s_view = _cache_views(cache)
    page, slot = loc // PAGE, loc % PAGE
    k_view[page, slot] = q
    s_view[page, slot] = scale
    return cache


def make(s, dev):
    pools = max(1, s["tokens"] // POOL)
    h = torch.ones(1, 1)
    for _ in range(int(math.log2(HEAD))):
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return {"slot_k": torch.randn(pools, POOL, HEAD, device=dev, dtype=torch.bfloat16),
            "slot_score": torch.randn(pools, POOL, HEAD, device=dev, dtype=torch.bfloat16),
            "ape": 0.1 * torch.randn(POOL, HEAD, device=dev),
            "loc": torch.randperm(PAGES * PAGE, device=dev)[:pools],
            "cache": torch.zeros(PAGES, PAGE, HEAD + 4, device=dev, dtype=torch.uint8),
            "hadamard": (h / math.sqrt(HEAD)).to(dev)}


def reference(slot_k, slot_score, ape, loc, cache, hadamard):
    prob = torch.softmax(slot_score.float() + ape, dim=1)
    return (prob * slot_k.float()).sum(dim=1) @ hadamard


def error(out, ref, inputs):  # dequantize the entries written at loc
    k_view, s_view = _cache_views(out)
    page, slot = inputs["loc"] // PAGE, inputs["loc"] % PAGE
    deq = k_view[page, slot].float() * s_view[page, slot][:, None]
    return (deq - ref).abs().max().item() / ref.abs().max().item()


OP = Op(
    name="kpool_compress",
    shapes=[{"tokens": t} for t in (1, 32)],
    make=make,
    reference=reference,
    impls={"torch": kpool_torch, "triton": kpool_triton},
    tol=FP8_OUT + BF16_OUT,  # two bf16 materializations before the fp8 cast
    # read k + score (bf16) + ape; write fp8 K + fp32 scale per pool
    bytes=lambda s: max(1, s["tokens"] // POOL) * (POOL * HEAD * 2 * 2 + HEAD + 4) + POOL * HEAD * 4,
    error=error,
)

if __name__ == "__main__":
    sys.exit(main(OP))
