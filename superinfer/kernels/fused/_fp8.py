"""Exact fp32 -> float8_e4m3fn round-to-nearest-even inside Triton kernels.

Triton 3.6 on SM89 lowers `fp32.to(tl.float8e4nv)` through bf16, so a value such as -6.2533 becomes
-6.25 and then ties to -6.0, where torch's cast gives -6.5. A detour through fp16 fails the same way
for 50.0126 (fp16 50.0, then a tie to 48). `e4m3_rne` rounds onto the e4m3 grid in fp32 first: the
grid spacing is a power of two (2^(e-3) for normals, 2^-9 for subnormals), so scale, `rint` and
unscale are exact, and the following downcast has nothing left to round.

Imports without Triton; `e4m3_rne` exists only when Triton imports.
"""

from __future__ import annotations

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
except ImportError:
    triton = None

if triton is not None:

    @triton.jit
    def e4m3_rne(v):
        """fp32 already clamped to [-448, 448] -> float8e4nv, rounded to nearest even."""
        exponent = ((v.to(tl.int32, bitcast=True) >> 23) & 0xFF) - 127
        shift = tl.maximum(exponent - 3, -9)  # log2 of the e4m3 spacing at |v|
        down = ((127 - shift) << 23).to(tl.float32, bitcast=True)
        up = ((127 + shift) << 23).to(tl.float32, bitcast=True)
        return (libdevice.rint(v * down) * up).to(tl.float16).to(tl.float8e4nv)
