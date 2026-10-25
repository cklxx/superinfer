"""FP8 per-token-group quant: x [tokens, hidden] bf16 -> e4m3 [tokens, hidden] + fp32 scale per 128-group.

scale = max(amax, 1e-10) / 448, the activation quant in front of every FP8 block-scaled GEMM
(`fp8.per_token_group_quant`). hidden 7168 is the DeepSeek/Kimi model width, 4096 a GLM-size one.
"""

from __future__ import annotations

import sys

import torch
import triton
import triton.language as tl

from _runner import FP8_MAX, FP8_OUT, Op, main


@triton.jit
def _group_quant_kernel(x_ptr, q_ptr, s_ptr, n_groups, GROUP: tl.constexpr, BLOCK_G: tl.constexpr):
    groups = tl.program_id(0) * BLOCK_G + tl.arange(0, BLOCK_G)
    offs = tl.arange(0, GROUP)
    mask = groups[:, None] < n_groups
    ptrs = groups[:, None] * GROUP + offs[None, :]
    x = tl.load(x_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-10) / 448.0
    q = tl.minimum(tl.maximum(x / scale[:, None], -448.0), 448.0)
    tl.store(q_ptr + ptrs, q.to(tl.float8e4nv), mask=mask)
    tl.store(s_ptr + groups, scale, mask=groups < n_groups)


def quant_triton(x, group):
    t, h = x.shape
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    s = torch.empty(t, h // group, device=x.device, dtype=torch.float32)
    n_groups, block_g = t * h // group, 4
    _group_quant_kernel[(triton.cdiv(n_groups, block_g),)](x, q, s, n_groups, GROUP=group, BLOCK_G=block_g,
                                                           num_warps=4)
    return q, s


def quant_torch(x, group):
    xg = x.view(x.shape[0], -1, group).float()
    scale = xg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-10) / FP8_MAX
    q = (xg / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q.view_as(x), scale.squeeze(-1)


def error(out, ref, inputs):
    q, s = out
    deq = q.float().view(*s.shape, -1) * s.unsqueeze(-1)
    return (deq.view_as(ref) - ref).abs().max().item() / ref.abs().max().item()


OP = Op(
    name="group_quant",
    shapes=[{"hidden": h, "group": 128, "tokens": t} for h in (7168, 4096) for t in (1, 8, 32)],
    make=lambda s, dev: {"x": torch.randn(s["tokens"], s["hidden"], device=dev, dtype=torch.bfloat16),
                         "group": s["group"]},
    reference=lambda x, group: x.float(),
    impls={"torch": quant_torch, "triton": quant_triton},
    tol=FP8_OUT,
    bytes=lambda s: s["tokens"] * s["hidden"] * 3 + s["tokens"] * s["hidden"] // s["group"] * 4,
    error=error,
)

if __name__ == "__main__":
    sys.exit(main(OP))
