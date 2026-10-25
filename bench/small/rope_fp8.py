"""RoPE apply + cast to FP8 E4M3.

x is [tokens, 32 heads, head_dim] bf16. RoPE (neox rotate-half) covers the trailing 64 dims, the
DeepSeek/GLM split: head_dim 64 is all rope, 128 is the indexer head (64 nope + 64 rope), 192 is the
MLA query head (128 nope + 64 rope). The rotated row is materialized in bf16, as the unfused path does,
then cast to FP8 with one fp32 scale per (token, head): scale = max(amax, 1e-4) / 448.
"""

from __future__ import annotations

import sys

import torch
import triton
import triton.language as tl

from _runner import FP8_MAX, FP8_OUT, Op, main

HEADS = 32
ROPE = 64
MAX_POS = 4096


@triton.jit
def _rope_fp8_kernel(x_ptr, pos_ptr, cs_ptr, q_ptr, s_ptr, HEADS: tl.constexpr, D: tl.constexpr,
                     ROPE: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)  # token * HEADS + head
    NOPE: tl.constexpr = D - ROPE
    HALF: tl.constexpr = ROPE // 2
    offs = tl.arange(0, BLOCK)
    mask = offs < D
    x = tl.load(x_ptr + row * D + offs, mask=mask, other=0.0).to(tl.float32)
    j = offs - NOPE
    in_rope = (j >= 0) & mask
    jr = tl.where(in_rope, j, 0)
    partner = tl.load(x_ptr + row * D + NOPE + (jr + HALF) % ROPE, mask=in_rope, other=0.0).to(tl.float32)
    pos = tl.load(pos_ptr + row // HEADS)
    cos = tl.load(cs_ptr + pos * ROPE + jr % HALF, mask=in_rope, other=1.0)
    sin = tl.load(cs_ptr + pos * ROPE + HALF + jr % HALF, mask=in_rope, other=0.0)
    rot = tl.where(jr < HALF, x * cos - partner * sin, x * cos + partner * sin)
    y = tl.where(in_rope, rot, x).to(tl.bfloat16).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(y), axis=0), 1e-4) / 448.0
    q = tl.minimum(tl.maximum(y / scale, -448.0), 448.0)
    tl.store(q_ptr + row * D + offs, q.to(tl.float8e4nv), mask=mask)
    tl.store(s_ptr + row, scale)


def rope_fp8_triton(x, positions, cos_sin):
    t, h, d = x.shape
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    s = torch.empty(t, h, device=x.device, dtype=torch.float32)
    _rope_fp8_kernel[(t * h,)](x, positions, cos_sin, q, s, HEADS=h, D=d, ROPE=ROPE,
                               BLOCK=triton.next_power_of_2(d), num_warps=1)
    return q, s


def rope_fp8_torch(x, positions, cos_sin):
    nope, rope = x[..., : x.shape[-1] - ROPE], x[..., -ROPE:]
    cs = cos_sin[positions].unsqueeze(1)
    cos, sin = cs[..., : ROPE // 2].repeat(1, 1, 2), cs[..., ROPE // 2:].repeat(1, 1, 2)
    x1, x2 = rope.chunk(2, dim=-1)
    rotated = (rope.float() * cos + torch.cat([-x2, x1], dim=-1).float() * sin).to(x.dtype)
    y = torch.cat([nope, rotated], dim=-1).float()
    scale = y.abs().amax(dim=-1, keepdim=True).clamp_min(1e-4) / FP8_MAX
    return (y / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn), scale.squeeze(-1)


def make(s, dev):
    inv = 1.0 / (10000 ** (torch.arange(0, ROPE, 2, device=dev, dtype=torch.float32) / ROPE))
    freqs = torch.arange(MAX_POS, device=dev, dtype=torch.float32)[:, None] * inv[None, :]
    return {"x": torch.randn(s["tokens"], HEADS, s["head_dim"], device=dev, dtype=torch.bfloat16),
            "positions": torch.randint(0, MAX_POS, (s["tokens"],), device=dev),
            "cos_sin": torch.cat([freqs.cos(), freqs.sin()], dim=-1).contiguous()}


def reference(x, positions, cos_sin):
    xf = x.float()
    nope, rope = xf[..., : x.shape[-1] - ROPE], xf[..., -ROPE:]
    cs = cos_sin[positions].unsqueeze(1)
    cos, sin = cs[..., : ROPE // 2], cs[..., ROPE // 2:]
    x1, x2 = rope.chunk(2, dim=-1)
    return torch.cat([nope, x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def error(out, ref, inputs):  # dequantized fp8 vs the unquantized fp32 rotation
    q, s = out
    return ((q.float() * s.unsqueeze(-1)) - ref).abs().max().item() / ref.abs().max().item()


OP = Op(
    name="rope_fp8",
    shapes=[{"head_dim": d, "tokens": t} for d in (64, 128, 192) for t in (1, 32)],
    make=make,
    reference=reference,
    impls={"torch": rope_fp8_torch, "triton": rope_fp8_triton},
    tol=FP8_OUT,
    # read bf16 x + cos/sin row; write fp8 x + fp32 scale per head
    bytes=lambda s: s["tokens"] * (HEADS * s["head_dim"] * 3 + HEADS * 4 + ROPE * 4),
    error=error,
)

if __name__ == "__main__":
    sys.exit(main(OP))
