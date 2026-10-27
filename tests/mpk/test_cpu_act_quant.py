"""The CPU runtime's act_quant (SI_CPU_ACT_QUANT=1) against the release reference's formula, stated independently:
kernel.py act_quant_kernel with inplace=True and round_scale (scale_fmt "ue8m0"), blocks of 32 along K."""

import math

import torch

from superinfer.mpk.adapters.cpu.runtime import _act_quant


def _reference(row: torch.Tensor) -> torch.Tensor:
    out = []
    for b in range(0, len(row), 32):
        blk = [float(v) for v in row[b:b + 32]]
        amax = max(max(abs(v) for v in blk), 1e-4)
        t = float(torch.tensor(amax, dtype=torch.float32) * torch.tensor(1 / 448, dtype=torch.float32))
        m, e = math.frexp(t)  # t = m * 2^e, m in [0.5, 1): the power of two at or above t
        s = 2.0 ** (e - 1) if m == 0.5 else 2.0 ** e
        out += [float(torch.tensor(max(-448.0, min(448.0, v / s))).to(torch.float8_e4m3fn).float()) * s for v in blk]
    return torch.tensor(out).to(torch.bfloat16)


def test_act_quant_matches_reference_formula() -> None:
    torch.manual_seed(0)
    x = (torch.randn(8, 256) * torch.logspace(-6, 4, 256)).to(torch.bfloat16)
    x[0, :32] = 0
    x[1, :32] = 448 * 4
    x[2, 5] = 1e-30
    assert torch.equal(_act_quant(x), torch.stack([_reference(r) for r in x]))
