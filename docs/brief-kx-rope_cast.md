# Brief — rope_cast on triton_rope_cast (worker KX-rope_cast)

Goal: the V4.1 role `rope_cast` must resolve to `triton_rope_cast` on SM90 instead of its current fallback, and the kernel must be
ours, testable without a device.

Write the fused rotary-embedding plus per-token FP8 cast kernel: y = cast(rope(x, cos, sin)); one launch, cos/sin
precomputed, per-token scale returned alongside the data so the downstream GEMM can use it.

Tolerance: max_abs_err <= 1e-3 in bf16 before the cast; the returned scales within 1e-3 relative. Reference: numpy, in the same file, named `_reference_rope_cast`.

Capability: declare `triton_fused_small` through the existing detection map contract in `deepinfer/platform.py` — but you do not edit
that file; write the exact three-line change (capability name, module, symbols) into docs/CHANGE-REQUESTS.md.

Common rules for every KX worker:
- You own ONLY: superinfer/kernels/<role>.py (new), tests/mpk/test_kx_<role>.py (new, black box, at most 3 tests).
- Do not edit deepinfer/**. If the kernel table must change, append an exact entry to docs/CHANGE-REQUESTS.md naming file:line.
- The kernel must import triton lazily inside the function, so importing the module works on a machine without triton.
- Ship a plain-numpy reference next to it and a test that compares the kernel to the reference on small shapes with a stated tolerance. The test skips (not fails) when triton is absent, reason "needs triton".
- Branch kx-<role>. Small commits, each naming what it decides. Do not push, do not merge.
- Report: the file you added, the tolerance, the test count, and whether the resolver picks your kernel once the capability is present.
