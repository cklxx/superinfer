"""KV-FP4-CHECK: the CPU runtime's compressed-KV FP4 (SI_CPU_KV_FP4=1) against the release reference's formula.

    python -m superinfer.mpk.adapters.cpu.kv_fp4_check [--seed 0]

The reference (inference/model.py:761 fp4_act_quant(latent, 16, True, scale_dtype=float8_e4m3fn), kernel.py
fp4_quant_kernel at 1bae0e1) stores each compressed KV row dequantized, per 16 lanes: amax = max(|x|, 6 * 2^-9),
s = fp32(e4m3(amax / 6)), bf16(fp32(e2m1(clamp(x / s, +-6))) * s), E2M1 round to nearest even. `_kv_fp4` against that
formula stated value by value, on rows spanning 2^-20..2^13 with an all-zero block, a block of every E2M1 tie, one
whose scale is an E4M3 tie (rounded down, so x / s passes 6), one below the amax clamp and one where x / s and
x * (1 / s) give different codes. Last line `KV-FP4-CHECK: PASS|FAIL`. No GPU.
"""

from __future__ import annotations

import argparse
import math

import torch

from superinfer.mpk.adapters.cpu.runtime import _kv_fp4

E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def e2m1(v: float) -> float:
    """The nearest E2M1 magnitude to |v| (at most 6), a tie to the one with the even code; v's sign."""
    a = abs(v)
    best = min(range(len(E2M1)), key=lambda i: (abs(E2M1[i] - a), i % 2))
    return math.copysign(E2M1[best], v)


def reference(row: torch.Tensor) -> torch.Tensor:
    out = []
    for b in range(0, len(row), 16):
        blk = row[b:b + 16].float()
        amax = max(float(blk.abs().max()), 6 * 2.0 ** -9)
        s = torch.tensor(amax, dtype=torch.float32) / torch.tensor(6.0, dtype=torch.float32)
        s = s.to(torch.float8_e4m3fn).float()
        out += [e2m1(max(-6.0, min(6.0, float(v / s)))) * float(s) for v in blk]
    return torch.tensor(out).to(torch.bfloat16)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    g = torch.Generator().manual_seed(a.seed)
    x = (torch.randn(8, 512, generator=g) * torch.logspace(-6, 4, 512)).to(torch.bfloat16)
    x[0, :16] = 0
    # amax 3: s = 0.5 exactly, so x / s lands on every E2M1 midpoint 0.25, 0.75, ... 5, both signs
    x[1, :16] = torch.tensor([3.0, 0.125, 0.375, 0.625, 0.875, 1.25, 1.75, 2.5,
                              -0.125, -0.375, -0.625, -0.875, -1.25, -1.75, -2.5, 0.0625])
    x[2, :16] = 3.1875  # amax / 6 = 0.53125, an E4M3 tie: s = 0.5, x / s = 6.375 clamps to 6
    x[3, :16] = 1e-5  # below the clamp: s = 2^-9
    # s = 0.9375: x / s is a midpoint 1.25, 2.5, 5 exactly, which x * fp32(1 / s) passes by an ulp
    x[4, :4] = torch.tensor([5.625, 1.171875, 2.34375, -4.6875])
    bad = int((_kv_fp4(x) != torch.stack([reference(r) for r in x])).sum())
    print(f"KV-FP4-CHECK: {'PASS' if bad == 0 else 'FAIL'} {bad} of {x.numel()} values differ from the release "
          "reference's compressed-KV FP4 (E2M1 per 16, E4M3 scale)")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
