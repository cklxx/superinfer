"""INDEX-FP4-CHECK: the CPU runtime's FP4 indexer against the release reference's formulas, stated independently.

    python -m superinfer.mpk.adapters.cpu.index_fp4_check [--seed 0]

The reference (inference/model.py Indexer.forward, kernel.py fp4_quant_kernel at 1bae0e1) casts the index q and k to
FP4 in place: per 32 elements amax = max(|x|, 6 * 2^-126), s = 2^ceil(log2(amax * fp32(1/6))), each x / s to the
nearest E2M1 value (ties to the even code, saturating at 6) times s. Its scores are bf16: the einsum (exact here: the
products of FP4 values sum without rounding) rounded once, relu, times the head weight rounded once, each rank's 8
heads summed and rounded, then the 4 ranks' sum (MP = 4). The cases:
  cast    `_pack_fp4` bytes decode to the reference's values, value by value, on rows spanning 2^-4..2^3 with every
          rounding tie and an all-zero block (its E8M0 byte must be 1: scale 2^-126); bytes past the exponents are 0
  scores  `_fp4_scores` on 32 heads x 50 keys equals the reference's expression in float64 with its bf16 roundings
Last line `INDEX-FP4-CHECK: PASS|FAIL`. No GPU.
"""

from __future__ import annotations

import argparse
import math

import torch

from superinfer.mpk.adapters.cpu.runtime import _fp4_scores, _pack_fp4, _unpack_fp4

GRID = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def fp4_values(x: torch.Tensor) -> torch.Tensor:
    """The reference's in-place fp4_act_quant(x, 32) of [rows, n], value by value."""
    out = torch.empty(x.shape)
    for r in range(x.shape[0]):
        for b in range(0, x.shape[1], 32):
            blk = [float(v) for v in x[r, b:b + 32]]
            amax = max(max(abs(v) for v in blk), 6 * 2.0 ** -126)
            t = float(torch.tensor(amax, dtype=torch.float32) * torch.tensor(1 / 6, dtype=torch.float32))
            m, e = math.frexp(t)
            s = 2.0 ** (e - 1) if m == 0.5 else 2.0 ** e
            for i, v in enumerate(blk):
                a = min(abs(v / s), 6.0)
                best = min(range(8), key=lambda c: (abs(GRID[c] - a), c % 2))  # nearest, ties to the even code
                out[r, b + i] = math.copysign(GRID[best] * s, v)
    return out


def decoded(b: torch.Tensor, n: int) -> torch.Tensor:
    val, exp = _unpack_fp4(b, n)
    return val.double() / 2 * torch.pow(2.0, exp.double()).repeat_interleave(32, dim=-1)


def check_cast(g: torch.Generator) -> bool:
    x = (torch.randn(6, 128, generator=g) * torch.logspace(-4, 3, 128)).to(torch.bfloat16).float()
    x[0, :32] = 0
    x[1, 32:64] = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0] * 4)  # every tie, amax 6: scale 1
    packed = _pack_fp4(x, 128)
    bad = int((decoded(packed, 128).float() != fp4_values(x)).sum())
    zero_exp, tail = int(packed[0, 64]), int((packed[:, 68:] != 0).sum())
    ok = bad == 0 and zero_exp == 1 and tail == 0
    print(f"INDEX-FP4-CHECK cast: {'ok' if ok else 'FAIL'} {bad} of {x.numel()} values differ, all-zero block's "
          f"exponent byte {zero_exp}, {tail} nonzero bytes past the exponents")
    return ok


def check_scores(g: torch.Generator) -> bool:
    heads, n = 32, 50
    q = _pack_fp4(torch.randn(heads, 128, generator=g).to(torch.bfloat16).float(), 128)
    k = _pack_fp4(torch.randn(n, 128, generator=g).to(torch.bfloat16).float(), 128)
    w = (torch.randn(heads, generator=g) * 2.0 ** -6).to(torch.bfloat16).float()
    score = (decoded(q, 128) @ decoded(k, 128).T).float().bfloat16().float().relu()  # [heads, n]
    m = (score * w[:, None]).bfloat16().float()
    ranks = m.reshape(4, heads // 4, n).double().sum(1).float().bfloat16().float()
    want = ranks.double().sum(0).float().bfloat16().float()
    bad = int((_fp4_scores(q, w, k) != want).sum())
    print(f"INDEX-FP4-CHECK scores: {'ok' if bad == 0 else 'FAIL'} {bad} of {n} differ")
    return bad == 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    g = torch.Generator().manual_seed(a.seed)
    ok = check_cast(g) & check_scores(g)
    print(f"INDEX-FP4-CHECK: {'PASS' if ok else 'FAIL'} the FP4 cast and the bf16 scores equal the release "
          "reference's, bit for bit")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
