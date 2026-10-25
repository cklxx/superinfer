"""Decode causal_conv1d update, W = 4, with SiLU and state carry (vLLM `causal_conv1d_update`).

x [batch, 4096] bf16 is one new token per sequence (tokens = batch), conv_state [batch, 4096, 3] bf16
holds the previous three inputs, weight [4096, 4], bias [4096]:
    out   = silu(sum_i window[..., i] * weight[:, i] + bias),  window = state || x
    state = window[..., 1:]
Returns (out, new state).
"""

from __future__ import annotations

import sys

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from _runner import BF16_OUT, Op, main

WIDTH = 4


@triton.jit
def _conv_update_kernel(x_ptr, state_ptr, w_ptr, b_ptr, out_ptr, D, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    d = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = d < D
    st = state_ptr + (b * D + d) * 3
    s0 = tl.load(st, mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(st + 1, mask=mask, other=0.0).to(tl.float32)
    s2 = tl.load(st + 2, mask=mask, other=0.0).to(tl.float32)
    xb = tl.load(x_ptr + b * D + d, mask=mask, other=0.0)
    x = xb.to(tl.float32)
    w = w_ptr + d * 4
    acc = tl.load(b_ptr + d, mask=mask, other=0.0).to(tl.float32)
    acc += s0 * tl.load(w, mask=mask, other=0.0).to(tl.float32)
    acc += s1 * tl.load(w + 1, mask=mask, other=0.0).to(tl.float32)
    acc += s2 * tl.load(w + 2, mask=mask, other=0.0).to(tl.float32)
    acc += x * tl.load(w + 3, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + b * D + d, (acc * tl.sigmoid(acc)).to(tl.bfloat16), mask=mask)
    tl.store(st, s1.to(tl.bfloat16), mask=mask)
    tl.store(st + 1, s2.to(tl.bfloat16), mask=mask)
    tl.store(st + 2, xb, mask=mask)


def conv_triton(x, state, weight, bias):
    bsz, d = x.shape
    out = torch.empty_like(x)
    block = 512
    _conv_update_kernel[(bsz, triton.cdiv(d, block))](x, state, weight, bias, out, d, BLOCK=block, num_warps=4)
    return out, state


def conv_torch(x, state, weight, bias):
    window = torch.cat([state, x.unsqueeze(-1)], dim=-1)
    out = F.silu((window * weight).sum(-1) + bias)
    state.copy_(window[..., 1:])
    return out, state


def make(s, dev):
    b, d = s["tokens"], s["hidden"]
    bf = dict(device=dev, dtype=torch.bfloat16)
    return {"x": torch.randn(b, d, **bf), "state": torch.randn(b, d, WIDTH - 1, **bf),
            "weight": 0.5 * torch.randn(d, WIDTH, **bf), "bias": 0.1 * torch.randn(d, **bf)}


def reference(x, state, weight, bias):
    window = torch.cat([state.float(), x.float().unsqueeze(-1)], dim=-1)
    return F.silu((window * weight.float()).sum(-1) + bias.float()), window[..., 1:]


OP = Op(
    name="causal_conv1d",
    shapes=[{"hidden": 4096, "tokens": t} for t in (1, 32)],
    make=make,
    reference=reference,
    impls={"torch": conv_torch, "triton": conv_triton},
    tol=2 * BF16_OUT,  # the torch impl rounds the products and their sum to bf16
    # read x, state, weight, bias; write out, state (bf16)
    bytes=lambda s: 2 * (s["tokens"] * s["hidden"] * (1 + 3 + 1 + 3) + s["hidden"] * (WIDTH + 1)),
)

if __name__ == "__main__":
    sys.exit(main(OP))
