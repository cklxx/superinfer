"""MLA KV insert: concat latent(512) + unrotated rope(64), scatter into the paged bf16 cache.

`kimi_k3.mla_kv_insert` (vLLM fused_kimi_k3_mla_key_concat_kv_cache): Kimi-K3 MLA is NoPE, so the 64
rope dims are stored as produced. Cache is [pages, 64 slots, 576] bf16; the tokens land on distinct
random slots spread over `pages` pages.
"""

from __future__ import annotations

import sys

import torch
import triton
import triton.language as tl

from _runner import Op, main

LATENT, ROPE, PAGE = 512, 64, 64
ENTRY = LATENT + ROPE


@triton.jit
def _kv_insert_kernel(lat_ptr, rope_ptr, slot_ptr, cache_ptr, LATENT: tl.constexpr, ROPE: tl.constexpr):
    tok = tl.program_id(0)
    slot = tl.load(slot_ptr + tok)
    dst = cache_ptr + slot * (LATENT + ROPE)
    lo = tl.arange(0, LATENT)
    tl.store(dst + lo, tl.load(lat_ptr + tok * LATENT + lo))
    ro = tl.arange(0, ROPE)
    tl.store(dst + LATENT + ro, tl.load(rope_ptr + tok * ROPE + ro))


def insert_triton(latent, rope, slots, cache):
    _kv_insert_kernel[(latent.shape[0],)](latent, rope, slots, cache, LATENT=LATENT, ROPE=ROPE, num_warps=2)
    return cache


def insert_torch(latent, rope, slots, cache):
    cache.view(-1, ENTRY)[slots] = torch.cat([latent, rope], dim=-1)
    return cache


def make(s, dev):
    t, pages = s["tokens"], s["pages"]
    bf = dict(device=dev, dtype=torch.bfloat16)
    return {"latent": torch.randn(t, LATENT, **bf), "rope": torch.randn(t, ROPE, **bf),
            "slots": torch.randperm(pages * PAGE, device=dev)[:t],
            "cache": torch.zeros(pages, PAGE, ENTRY, **bf)}


def reference(latent, rope, slots, cache):
    out = cache.float().view(-1, ENTRY)
    out[slots] = torch.cat([latent.float(), rope.float()], dim=-1)
    return out.view_as(cache)


OP = Op(
    name="kv_insert",
    shapes=[{"pages": p, "tokens": t} for p in (1, 8) for t in (1, 32)],
    make=make,
    reference=reference,
    impls={"torch": insert_torch, "triton": insert_triton},
    tol=0.0,
    bytes=lambda s: s["tokens"] * (ENTRY * 2 * 2 + 8),
)

if __name__ == "__main__":
    sys.exit(main(OP))
