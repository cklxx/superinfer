"""A plan weight kept packed in memory, dequantised a tile at a time in the GEMM operand path (torch).

`PackedWeight` holds the checkpoint's codes and F8_E8M0 scales exactly as stored, fused
along dim 0 as `weights.fuse_weights` fuses BF16 parts. It never materialises the BF16 matrix: `rows(a, b)` returns
the BF16 operand tile for rows [a, b) of one matrix (one routed expert, or the whole weight), and the caller drops it
after the GEMM. Engram's FP8 row-scale table supports indexed row selection. Each
decoded tile is bit-identical to the same rows of a load-time widening.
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
    scale: torch.Tensor  # uint8 exponents: [ceil(N/32), K/32] (FP8) or [N, K/32] (FP8_ROW/FP4)
    shape: tuple[int, ...]  # logical plan shape: [N, K] or [experts, N, K]

    @classmethod
    def fuse(cls, records: list[packed.PackedTensor], codes: list[Any], scales: list[Any], shape: tuple[int, ...],
             *, label: str = "") -> PackedWeight:
        """Concatenate packed parts along dim 0 (codes and scale grids alike), refusing what does not fit `shape`.
        For routed experts `shape` is [experts, N, K] and the parts run expert by expert."""
        fmt = records[0].fmt
        flat = [c.reshape(-1, c.shape[-1]).view(torch.uint8) for c in codes]
        grids = [s.reshape(-1, s.shape[-1]).view(torch.uint8) for s in scales]
        code = flat[0] if len(flat) == 1 else torch.cat(flat)
        grid = grids[0] if len(grids) == 1 else torch.cat(grids)
        width = shape[-1] // 2 if fmt == packed.FP4 else shape[-1]
        srows = -(-shape[-2] // packed.BLOCK) if fmt == packed.FP8 else shape[-2]
        if code.shape[-1] != width:
            raise packed.PackedLayoutError(f"{label}: packed codes {list(code.shape)} do not fuse into plan shape "
                                           f"{list(shape)} ({fmt})")
        weight = cls.from_fused(fmt, code, grid, shape, label=label)
        if grid.shape[-1] != shape[-1] // packed.BLOCK or grid.shape[0] % srows:
            raise packed.PackedLayoutError(f"{label}: packed scales {list(grid.shape)} do not fuse into plan shape "
                                           f"{list(shape)} ({fmt})")
        if (grid == 255).any():
            raise packed.PackedLayoutError(f"{label}: a scale byte 255 is NaN in F8_E8M0 ({records[0].name} ...)")
        if fmt in (packed.FP8, packed.FP8_ROW) and ((code & 0x7F) == 0x7F).any():
            raise packed.PackedLayoutError(f"{label}: an E4M3 code 0x7F/0xFF is NaN ({records[0].name} ...)")
        return weight

    @classmethod
    def from_fused(cls, fmt: str, code: torch.Tensor, grid: torch.Tensor, shape: tuple[int, ...], *,
                   label: str = "") -> PackedWeight:
        """Views of already fused codes and scale grids (any shape, uint8, contiguous) as the weight of plan `shape`,
        refusing what does not fit it. No copy: a device runtime loads the parts straight into these buffers
        (`weights.fused_layout`), checking NaN codes and scales on the host as each part arrives."""
        k = shape[-1]
        lead = shape[:-2]
        rows = shape[-2]
        width = k // 2 if fmt == packed.FP4 else k
        experts = int(np.prod(lead)) if lead else 1
        if code.numel() != experts * rows * width:
            raise packed.PackedLayoutError(f"{label}: packed codes {list(code.shape)} do not fuse into plan shape "
                                           f"{list(shape)} ({fmt})")
        srows = -(-rows // packed.BLOCK) if fmt == packed.FP8 else rows
        if grid.numel() != experts * srows * (k // packed.BLOCK):
            raise packed.PackedLayoutError(f"{label}: packed scales {list(grid.shape)} do not fuse into plan shape "
                                           f"{list(shape)} ({fmt})")
        return cls(fmt, code.reshape(*lead, rows, width), grid.reshape(*lead, srows, k // packed.BLOCK), tuple(shape))

    @property
    def nbytes(self) -> int:
        return self.codes.numel() + self.scale.numel()

    def row_scales(self) -> torch.Tensor:
        """uint8 [..., N, K/32]: one scale byte per row and 32-value group, the device tasks' scale operand
        (v41_packed_linear_hopper.cuh). FP8's 32x32 grid is copied to each of its block's rows, a lossless
        expansion costing K/32 bytes per row (1/32 of the codes); FP4 is already per row."""
        if self.fmt in (packed.FP4, packed.FP8_ROW):
            return self.scale
        rows = self.shape[-2]
        return self.scale.repeat_interleave(packed.BLOCK, dim=-2)[..., :rows, :].contiguous()

    def rows(self, start: int, stop: int, expert: int | None = None) -> torch.Tensor:
        """BF16 operand tile [stop - start, K] of one matrix: the weight, or routed expert `expert`."""
        codes, scale = self.codes, self.scale
        if expert is not None:
            codes, scale = codes[expert], scale[expert]
        tile = codes[start:stop]
        if self.fmt in (packed.FP8, packed.FP8_ROW):
            values = tile.view(torch.float8_e4m3fn).float()
            grid = scale[torch.arange(start, stop) // packed.BLOCK] if self.fmt == packed.FP8 else scale[start:stop]
        else:
            nib = torch.stack((tile & 15, tile >> 4), dim=-1).flatten(-2).long()
            values = _E2M1[nib & 7] * torch.where(nib >= 8, -1.0, 1.0)
            grid = scale[start:stop]
        exponent = grid.to(torch.int32) - 127
        factor = torch.ldexp(torch.ones(exponent.shape, dtype=torch.float32), exponent)
        return (values * factor.repeat_interleave(packed.BLOCK, dim=-1)).to(torch.bfloat16)

    def gather_rows(self, indices: torch.Tensor) -> torch.Tensor:
        """BF16 selected Engram rows; codes and per-row scales stay packed otherwise.

        The caller validates ownership and replaces image sentinels before this
        selection. Repeated row IDs remain repeated, with no whole-table widening.
        """
        if self.fmt != packed.FP8_ROW or len(self.shape) != 2:
            raise packed.PackedLayoutError("Engram gather needs an fp8_row32 matrix")
        codes = torch.index_select(self.codes, 0, indices)
        scales = torch.index_select(self.scale, 0, indices)
        exponent = scales.to(torch.int32) - 127
        factor = torch.ldexp(torch.ones(exponent.shape, dtype=torch.float32), exponent)
        return (codes.view(torch.float8_e4m3fn).float() * factor.repeat_interleave(packed.BLOCK, dim=-1)).bfloat16()
