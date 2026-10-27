"""ACT-QUANT-CHECK: the CPU runtime's activation quant (SI_CPU_ACT_QUANT=1) against the release reference's formula.

    python -m superinfer.mpk.adapters.cpu.act_quant_check [--seed 0]

The reference (inference/model.py linear(), kernel.py act_quant_kernel at 1bae0e1, inplace with round_scale, scale_fmt
"ue8m0") quantizes the activation before every FP8/FP4 GEMM, per 32 along K: amax = max(|x|, 1e-4),
s = 2^ceil(log2(amax * fp32(1/448))), bf16(fp32(e4m3(clamp(x / s, +-448))) * s). `_act_quant` against that formula
stated value by value, on rows spanning 2^-20..2^13 with an all-zero block, a block whose amax is 448 * 4 and a
value below the clamp. Last line `ACT-QUANT-CHECK: PASS|FAIL`. No GPU.
"""

from __future__ import annotations

import argparse
import math

import torch

from superinfer.mpk.adapters.cpu.runtime import _act_quant


def reference(row: torch.Tensor) -> torch.Tensor:
    out = []
    for b in range(0, len(row), 32):
        blk = [float(v) for v in row[b:b + 32]]
        amax = max(max(abs(v) for v in blk), 1e-4)
        t = float(torch.tensor(amax, dtype=torch.float32) * torch.tensor(1 / 448, dtype=torch.float32))
        m, e = math.frexp(t)  # t = m * 2^e, m in [0.5, 1): the power of two at or above t
        s = 2.0 ** (e - 1) if m == 0.5 else 2.0 ** e
        out += [float(torch.tensor(max(-448.0, min(448.0, v / s))).to(torch.float8_e4m3fn).float()) * s for v in blk]
    return torch.tensor(out).to(torch.bfloat16)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    g = torch.Generator().manual_seed(a.seed)
    x = (torch.randn(8, 256, generator=g) * torch.logspace(-6, 4, 256)).to(torch.bfloat16)
    x[0, :32] = 0
    x[1, :32] = 448 * 4
    x[2, 5] = 1e-30
    bad = int((_act_quant(x) != torch.stack([reference(r) for r in x])).sum())
    print(f"ACT-QUANT-CHECK: {'PASS' if bad == 0 else 'FAIL'} {bad} of {x.numel()} values differ from the release "
          "reference's act_quant (E4M3 per 32, UE8M0)")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
