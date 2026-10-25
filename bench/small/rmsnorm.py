"""RMSNorm, two decode variants.

add     residual add + RMSNorm over the hidden row (DropoutAddRMSNorm, the per-layer pre-norm);
        returns (out, new residual). The torch impl is `norm_ref` in tilelang_ops/norm.py.
gated   RMSNorm over each 128-wide head times sigmoid(gate) (FLA FusedRMSNormGated with the
        sigmoid activation of Kimi's KDA output norm); the hidden row is heads x 128.
"""

from __future__ import annotations

import sys

import torch
import triton
import triton.language as tl

from _runner import BF16_OUT, Op, main

EPS = 1e-6
HEAD = 128


@triton.jit
def _add_rmsnorm_kernel(x_ptr, r_ptr, w_ptr, out_ptr, res_ptr, H, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < H
    x = tl.load(x_ptr + row * H + offs, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(r_ptr + row * H + offs, mask=mask, other=0.0).to(tl.float32)
    s = (x + r).to(tl.bfloat16)
    tl.store(res_ptr + row * H + offs, s, mask=mask)
    s = s.to(tl.float32)
    rstd = tl.rsqrt(tl.sum(s * s, axis=0) / H + eps)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    y = (s * rstd).to(tl.bfloat16).to(tl.float32) * w
    tl.store(out_ptr + row * H + offs, y.to(tl.bfloat16), mask=mask)


@triton.jit
def _gated_rmsnorm_kernel(x_ptr, g_ptr, w_ptr, out_ptr, n_rows, eps, D: tl.constexpr, BLOCK_R: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    offs = tl.arange(0, D)
    mask = rows[:, None] < n_rows
    ptrs = rows[:, None] * D + offs[None, :]
    x = tl.load(x_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + ptrs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=1) / D + eps)
    y = x * rstd[:, None] * w[None, :] * tl.sigmoid(g)
    tl.store(out_ptr + ptrs, y.to(tl.bfloat16), mask=mask)


def add_triton(x, residual, weight, gate):
    out, res = torch.empty_like(x), torch.empty_like(x)
    H = x.shape[1]
    _add_rmsnorm_kernel[(x.shape[0],)](x, residual, weight, out, res, H, EPS,
                                       BLOCK=triton.next_power_of_2(H), num_warps=8)
    return out, res


def gated_triton(x, residual, weight, gate):
    out = torch.empty_like(x)
    n_rows = x.numel() // HEAD
    block_r = 16
    _gated_rmsnorm_kernel[(triton.cdiv(n_rows, block_r),)](x, gate, weight, out, n_rows, EPS,
                                                           D=HEAD, BLOCK_R=block_r, num_warps=4)
    return out


def add_torch(x, residual, weight, gate):  # norm_ref with a residual
    s = x + residual
    xf = s.to(torch.float32)
    xf = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + EPS)
    return xf.to(x.dtype) * weight, s


def gated_torch(x, residual, weight, gate):
    xh = x.view(-1, HEAD).float()
    y = xh * torch.rsqrt(xh.pow(2).mean(dim=-1, keepdim=True) + EPS) * weight.float()
    return (y * torch.sigmoid(gate.view(-1, HEAD).float())).to(x.dtype).view_as(x)


def make(s, dev):
    t, h = s["tokens"], s["hidden"]
    bf = dict(device=dev, dtype=torch.bfloat16)
    return {"x": torch.randn(t, h, **bf), "residual": torch.randn(t, h, **bf),
            "weight": (1 + 0.1 * torch.randn(h if s["gated"] == 0 else HEAD, **bf)),
            "gate": torch.randn(t, h, **bf) if s["gated"] else None}


def reference(x, residual, weight, gate):
    if gate is None:
        s = x.float() + residual.float()
        return s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + EPS) * weight.float(), s
    xh = x.float().view(-1, HEAD)
    y = xh * torch.rsqrt(xh.pow(2).mean(-1, keepdim=True) + EPS) * weight.float()
    return (y * torch.sigmoid(gate.float().view(-1, HEAD))).view_as(x)


def nbytes(s):  # bf16 in/out; add: read x, r, write out, res; gated: read x, g, write out
    return s["tokens"] * s["hidden"] * 2 * 4 if not s["gated"] else s["tokens"] * s["hidden"] * 2 * 3


OP = Op(
    name="rmsnorm",
    shapes=[{"gated": g, "hidden": h, "tokens": t} for g in (0, 1) for h in (5120, 4096) for t in (1, 8, 32)],
    make=make,
    reference=reference,
    impls={"torch": lambda gate, **kw: (gated_torch if gate is not None else add_torch)(gate=gate, **kw),
           "triton": lambda gate, **kw: (gated_triton if gate is not None else add_triton)(gate=gate, **kw)},
    tol=BF16_OUT,
    bytes=nbytes,
)

if __name__ == "__main__":
    sys.exit(main(OP))
