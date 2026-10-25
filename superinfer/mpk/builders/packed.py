"""The release checkpoint's packed weight formats, kept packed from disk to the kernel operand (torch-free).

DeepSeek-V4.1 stores its matrices narrow (`docs/checkpoint-v41.md`):

    fp8_block32   F8_E4M3 codes [N, K] + F8_E8M0 `.scale` [ceil(N/32), ceil(K/32)]: one scale per 32x32 block
                  (attention projections, shared experts, mtp main_proj)
    fp4_row32     I8 bytes [N, K/2], two E2M1 codes per byte, low nibble first + F8_E8M0 `.scale` [N, K/32]: one scale
                  per 32 values of a row (routed experts)

A value is code_value * 2 ** (scale_byte - 127), the convention of `deepinfer/hugging_face/weights.py`
`dequantize_checkpoint_weight`. Both products are exact in BF16, so dequantising a tile in the operand path gives the
same BF16 operand a load-time widening would have stored, without ever holding the widened matrix.

This module classifies a checkpoint tensor (`classify`), refuses by name one that cannot stay packed
(`PackedLayoutError`), splits routed experts across ranks (`expert_range`), counts resident bytes, and quantises with
numpy for the synthetic writer. The torch operand path is `superinfer.mpk.builders.packed_weight`.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from superinfer.mpk.builders.v41_attention import _E4M3, fp8_encode

BLOCK = 32
FP8 = "fp8_block32"
FP4 = "fp4_row32"
# safetensors dtype of the codes -> format; the scale sibling is always F8_E8M0
CODE_DTYPES = {"F8_E4M3": FP8, "I8": FP4, "U8": FP4}
SCALE_DTYPE = "F8_E8M0"
E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
_EXPERT = re.compile(r"\.experts\.(\d+)\.")

# Plan ops whose weight is read only as a GEMM operand: the ones whose kernel can dequantise a tile as it loads it.
# Anything else (a gather, a norm, a bias) must be stored at the plan dtype or wider.
OPERAND_KERNELS = {"linear_swapAB_hopper", "linear_swapAB_with_residual_hopper", "moe_w13_linear_sm90",
                   "moe_w2_linear_sm90"}


class PackedLayoutError(RuntimeError):
    """One line naming the checkpoint tensor (and plan op) that cannot stay packed, and why."""


@dataclass(frozen=True, slots=True)
class PackedTensor:
    """One narrow checkpoint tensor and its scale sibling, as `map_parameters(packed=True)` records it."""

    name: str
    scale: str
    fmt: str  # FP8 | FP4
    shape: tuple[int, ...]  # logical [N, K]: FP4 K is twice the stored byte width


def scale_name(name: str) -> str:
    """`layers.0.attn.wq_a.weight` -> `layers.0.attn.wq_a.scale`, the release's sibling naming."""
    return name[: -len(".weight")] + ".scale" if name.endswith(".weight") else name + ".scale"


def classify(name: str, dtype: str, shape: tuple[int, ...], scale: tuple[str, tuple[int, ...]] | None,
             where: str) -> PackedTensor:
    """The packed record of a narrow tensor, or PackedLayoutError naming it. `scale`: (dtype, shape) of the sibling."""
    fmt = CODE_DTYPES.get(dtype)
    if fmt is None:
        raise PackedLayoutError(f"{where}: checkpoint tensor {name} is {dtype}; packed formats are F8_E4M3 "
                                f"(32x32 blocks) and I8 (E2M1 pairs), so it cannot stay packed")
    if scale is None:
        raise PackedLayoutError(f"{where}: checkpoint tensor {name} is {dtype} with no {scale_name(name)} sibling; "
                                "a packed tensor without its scales cannot be dequantised")
    if len(shape) != 2:
        raise PackedLayoutError(f"{where}: checkpoint tensor {name} has shape {list(shape)}; packed tensors are "
                                "matrices")
    sdtype, sshape = scale
    rows, cols = shape[0], shape[1] * (2 if fmt == FP4 else 1)
    want = (-(-rows // BLOCK), -(-cols // BLOCK)) if fmt == FP8 else (rows, -(-cols // BLOCK))
    if sdtype != SCALE_DTYPE or tuple(sshape) != want:
        raise PackedLayoutError(f"{where}: {scale_name(name)} is {sdtype} {list(sshape)}, {fmt} needs "
                                f"{SCALE_DTYPE} {list(want)} for {name} {list(shape)}")
    if cols % BLOCK:
        raise PackedLayoutError(f"{where}: checkpoint tensor {name} has {cols} columns, not a multiple of {BLOCK}; "
                                "its last scale block would straddle the row")
    return PackedTensor(name, scale_name(name), fmt, (rows, cols))


def check_fusable(parts: list[PackedTensor | None], where: str) -> None:
    """The tensors fused into one plan weight (concatenated along dim 0) must share one format, and every FP8 part
    but the last must end on a 32-row block boundary, so the fused scale grid is the parts' grids stacked."""
    fmts = {p.fmt if p is not None else "plan dtype" for p in parts}
    if len(fmts) > 1:
        names = ", ".join(p.name for p in parts if p is not None)
        raise PackedLayoutError(f"{where}: fuses {' and '.join(sorted(fmts))} tensors ({names}); one plan weight "
                                "takes one operand format")
    for part in parts[:-1]:
        if part is not None and part.fmt == FP8 and part.shape[0] % BLOCK:
            raise PackedLayoutError(f"{where}: {part.name} has {part.shape[0]} rows, not a multiple of {BLOCK}; its "
                                    "last scale block would straddle the next fused tensor")


def expert_of(name: str) -> int | None:
    match = _EXPERT.search(name)
    return int(match[1]) if match else None


def expert_range(experts: int, rank: int, world_size: int) -> tuple[int, int]:
    """The contiguous routed experts [start, stop) rank `rank` of `world_size` holds (expert parallel)."""
    if not 0 <= rank < world_size:
        raise ValueError(f"rank {rank} outside world size {world_size}")
    if experts % world_size:
        raise PackedLayoutError(f"{experts} routed experts do not split evenly over {world_size} ranks")
    per = experts // world_size
    return rank * per, (rank + 1) * per


def stored_bytes(fmt: str, rows: int, cols: int) -> int:
    """Codes plus scales of one packed [rows, cols] matrix."""
    if fmt == FP8:
        return rows * cols + -(-rows // BLOCK) * -(-cols // BLOCK)
    return rows * cols // 2 + rows * (cols // BLOCK)


# -- numpy codecs (the synthetic writer, tests) ---------------------------------------------------------------------

def _exponents(amax: np.ndarray, top: float) -> np.ndarray:
    """Power-of-two scale exponents so amax / 2**e <= top; 0 for an all-zero block."""
    e = np.ceil(np.log2(np.maximum(amax, np.finfo(np.float32).tiny) / top))
    return np.clip(np.where(amax > 0, e, 0), -127, 127).astype(np.int32)


def quantize_fp8_block(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """float [N, K] (N, K multiples of 32) -> (E4M3 codes uint8 [N, K], UE8M0 scales uint8 [N/32, K/32])."""
    n, k = w.shape
    tiles = np.asarray(w, dtype=np.float32).reshape(n // BLOCK, BLOCK, k // BLOCK, BLOCK)
    e = _exponents(np.abs(tiles).max(axis=(1, 3)), 448.0)
    codes = fp8_encode(tiles / np.ldexp(1.0, e)[:, None, :, None])
    return codes.reshape(n, k), (e + 127).astype(np.uint8)


def quantize_fp4_row(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """float [N, K] (K a multiple of 32) -> (E2M1 pairs uint8 [N, K/2], low nibble first; UE8M0 uint8 [N, K/32])."""
    n, k = w.shape
    groups = np.asarray(w, dtype=np.float32).reshape(n, k // BLOCK, BLOCK)
    e = _exponents(np.abs(groups).max(axis=-1), 6.0)
    x = (groups / np.ldexp(1.0, e)[..., None]).reshape(n, k)
    mag = np.abs(x)
    nearest = np.abs(mag[..., None] - E2M1).argmin(axis=-1)  # ties to the lower code
    codes = (nearest | np.where((x < 0) & (nearest > 0), 8, 0)).astype(np.uint8)
    return (codes[:, 0::2] | (codes[:, 1::2] << 4)).astype(np.uint8), (e + 127).astype(np.uint8)


def check_payload(fmt: str, codes: np.ndarray, scale: np.ndarray, name: str) -> None:
    """Refuse, naming the tensor, what decodes to a non-finite value: a UE8M0 scale byte 255 (NaN) or an E4M3 code
    0x7F / 0xFF (NaN); deepinfer's `decode_weight_scales` and `dequantize_checkpoint_weight` refuse the same. E2M1
    has no non-finite code."""
    scale = np.asarray(scale).astype(np.uint8, copy=False)
    if (scale == 255).any():
        raise PackedLayoutError(f"checkpoint tensor {name}: scale byte 255 is NaN in F8_E8M0; re-export finite scales")
    if fmt == FP8 and ((np.asarray(codes).astype(np.uint8, copy=False) & 0x7F) == 0x7F).any():
        raise PackedLayoutError(f"checkpoint tensor {name}: E4M3 code 0x7F/0xFF is NaN; re-export finite weights")


def dequantize(fmt: str, codes: np.ndarray, scale: np.ndarray, name: str = "packed tensor") -> np.ndarray:
    """The exact float32 values a packed matrix holds (every one representable in BF16)."""
    codes, scale = np.asarray(codes).astype(np.uint8, copy=False), np.asarray(scale).astype(np.uint8, copy=False)
    check_payload(fmt, codes, scale, name)
    s = np.ldexp(1.0, scale.astype(np.int32) - 127).astype(np.float32)
    if fmt == FP8:
        value = _E4M3[codes]
        return value * np.repeat(np.repeat(s, BLOCK, 0), BLOCK, 1)[: value.shape[0], : value.shape[1]]
    nib = np.stack([codes & 15, codes >> 4], axis=-1).reshape(codes.shape[0], -1)
    value = E2M1[nib & 7] * np.where(nib & 8, -1.0, 1.0).astype(np.float32)
    return value * np.repeat(s, BLOCK, 1)


def release_format(name: str) -> str | None:
    """The format the release stores a tensor in (`docs/checkpoint-v41.md` dtype table), None for BF16/F32."""
    if not name.endswith(".weight"):
        return None
    if expert_of(name) is not None and ".ffn.experts." in name:
        return FP4
    if re.search(r"\.attn\.(wq_a|wq_b|wkv|wo_a|wo_b)\.weight$|\.ffn\.shared_experts\.w[123]\.weight$"
                 r"|\.main_proj\.weight$", name):
        return FP8
    return None
