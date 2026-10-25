"""A plan weight kept packed in memory, dequantised a tile at a time in the GEMM operand path (torch).

`PackedWeight` holds the checkpoint's codes and F8_E8M0 scales exactly as stored (`packed.FP8` / `packed.FP4`), fused
along dim 0 as `weights.fuse_weights` fuses BF16 parts. It never materialises the BF16 matrix: `rows(a, b)` returns
the BF16 operand tile for rows [a, b) of one matrix (one routed expert, or the whole weight), and the caller drops it
after the GEMM. Each tile is bit-identical to the same rows of a load-time widening, because every packed value is
exact in BF16.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from superinfer.mpk.builders import packed

_E2M1 = torch.from_numpy(packed.E2M1)


@dataclass
class PackedWeight:
    fmt: str
    codes: torch.Tensor  # uint8: [N, K] (FP8) or [N, K/2] (FP4); a leading expert dim for routed experts
    scale: torch.Tensor  # uint8 exponents: [ceil(N/32), K/32] (FP8) or [N, K/32] (FP4); same leading expert dim
    shape: tuple[int, ...]  # logical plan shape: [N, K] or [local experts, N, K]
    expert_start: int = 0  # global id of local expert 0

    @classmethod
    def fuse(cls, records: list[packed.PackedTensor], codes: list[Any], scales: list[Any], shape: tuple[int, ...],
             *, expert_start: int = 0, label: str = "") -> PackedWeight:
        """Concatenate packed parts along dim 0 (codes and scale grids alike), refusing what does not fit `shape`.
        For routed experts `shape` is [local experts, N, K] and the parts run expert by expert."""
        fmt = records[0].fmt
        flat = [c.reshape(-1, c.shape[-1]).view(torch.uint8) for c in codes]
        grids = [s.reshape(-1, s.shape[-1]).view(torch.uint8) for s in scales]
        code = flat[0] if len(flat) == 1 else torch.cat(flat)
        grid = grids[0] if len(grids) == 1 else torch.cat(grids)
        k = shape[-1]
        lead = shape[:-2]
        rows = shape[-2]
        width = k if fmt == packed.FP8 else k // 2
        experts = int(np.prod(lead)) if lead else 1
        if tuple(code.shape) != (experts * rows, width):
            raise packed.PackedLayoutError(f"{label}: packed codes {list(code.shape)} do not fuse into plan shape "
                                           f"{list(shape)} ({fmt})")
        srows = -(-rows // packed.BLOCK) if fmt == packed.FP8 else rows
        if tuple(grid.shape) != (experts * srows, k // packed.BLOCK):
            raise packed.PackedLayoutError(f"{label}: packed scales {list(grid.shape)} do not fuse into plan shape "
                                           f"{list(shape)} ({fmt})")
        if (grid == 255).any():
            raise packed.PackedLayoutError(f"{label}: a scale byte 255 is NaN in F8_E8M0 ({records[0].name} ...)")
        if fmt == packed.FP8 and ((code & 0x7F) == 0x7F).any():
            raise packed.PackedLayoutError(f"{label}: an E4M3 code 0x7F/0xFF is NaN ({records[0].name} ...)")
        return cls(fmt, code.reshape(*lead, rows, width).contiguous(), grid.reshape(*lead, srows, -1).contiguous(),
                   tuple(shape), expert_start)

    @property
    def nbytes(self) -> int:
        return self.codes.numel() + self.scale.numel()

    def experts(self) -> range:
        return range(self.expert_start, self.expert_start + (self.shape[0] if len(self.shape) == 3 else 0))

    def rows(self, start: int, stop: int, expert: int | None = None) -> torch.Tensor:
        """BF16 operand tile [stop - start, K] of one matrix: the weight, or global routed expert `expert`."""
        codes, scale = self.codes, self.scale
        if expert is not None:
            if expert not in self.experts():
                raise KeyError(f"routed expert {expert} is not held here (local {self.experts().start}.."
                               f"{self.experts().stop - 1})")
            codes, scale = codes[expert - self.expert_start], scale[expert - self.expert_start]
        tile = codes[start:stop]
        if self.fmt == packed.FP8:
            values = tile.view(torch.float8_e4m3fn).float()
            grid = scale[torch.arange(start, stop) // packed.BLOCK]  # one scale row per 32 weight rows
        else:
            nib = torch.stack((tile & 15, tile >> 4), dim=-1).flatten(-2).long()
            values = _E2M1[nib & 7] * torch.where(nib >= 8, -1.0, 1.0)
            grid = scale[start:stop]
        exponent = grid.to(torch.int32) - 127
        factor = torch.ldexp(torch.ones(exponent.shape, dtype=torch.float32), exponent)
        return (values * factor.repeat_interleave(packed.BLOCK, dim=-1)).to(torch.bfloat16)
