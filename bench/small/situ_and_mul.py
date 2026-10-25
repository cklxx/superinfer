"""SiTU-GLU over concatenated gate || up (Kimi-K3 `act.situ_and_mul`), x [tokens, 2d] -> [tokens, d].

vLLM csrc/activation_kernels.cu:
    gate_out = beta * tanh(gate / beta) * sigmoid(gate)          beta 4
    up_out   = linear_beta * tanh(up / linear_beta)              linear_beta 25
    out      = gate_out * up_out
bf16 in/out, fp32 math. d 2304 / 2048 are expert-intermediate widths.
"""

from __future__ import annotations

import sys

import torch
import triton
import triton.language as tl

from _runner import BF16_OUT, Op, main

BETA, LINEAR_BETA = 4.0, 25.0


@triton.jit
def _tanh(x):
    return 2.0 * tl.sigmoid(2.0 * x) - 1.0


@triton.jit
def _situ_kernel(x_ptr, out_ptr, D, BETA: tl.constexpr, LB: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < D
    g = tl.load(x_ptr + row * 2 * D + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(x_ptr + row * 2 * D + D + offs, mask=mask, other=0.0).to(tl.float32)
    y = BETA * _tanh(g / BETA) * tl.sigmoid(g) * (LB * _tanh(u / LB))
    tl.store(out_ptr + row * D + offs, y.to(tl.bfloat16), mask=mask)


def situ_triton(x):
    t, d2 = x.shape
    d = d2 // 2
    out = torch.empty(t, d, device=x.device, dtype=x.dtype)
    block = 1024
    _situ_kernel[(t, triton.cdiv(d, block))](x, out, d, BETA=BETA, LB=LINEAR_BETA, BLOCK=block, num_warps=4)
    return out


def situ_torch(x):
    g, u = x.chunk(2, dim=-1)
    return BETA * torch.tanh(g / BETA) * torch.sigmoid(g) * (LINEAR_BETA * torch.tanh(u / LINEAR_BETA))


def reference(x):
    g, u = x.float().chunk(2, dim=-1)
    return BETA * torch.tanh(g / BETA) * torch.sigmoid(g) * (LINEAR_BETA * torch.tanh(u / LINEAR_BETA))


OP = Op(
    name="situ_and_mul",
    shapes=[{"hidden": d, "tokens": t} for d in (2304, 2048) for t in (1, 32)],
    make=lambda s, dev: {"x": 2 * torch.randn(s["tokens"], 2 * s["hidden"], device=dev, dtype=torch.bfloat16)},
    reference=reference,
    impls={"torch": situ_torch, "triton": situ_triton},
    # the torch impl rounds each of its 8 intermediates to bf16
    tol=4 * BF16_OUT,
    bytes=lambda s: s["tokens"] * s["hidden"] * 2 * 3,
)

if __name__ == "__main__":
    sys.exit(main(OP))
