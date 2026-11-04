# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device side of the diagnostic stamps (``stamps``) shared by the stamped
kernel variants: the timers and the per-launch record write."""

from cutlass import Int32, Int64
from cutlass._mlir.dialects import nvvm
from cutlass.cute.arch import inline_ptx
from cutlass.cutlass_dsl import T, dsl_user_op


@dsl_user_op
def globaltimer(*, loc=None, ip=None) -> Int64:
    return Int64(nvvm.read_ptx_sreg_globaltimer(T.i64(), loc=loc, ip=ip))


@dsl_user_op
def clock64(*, loc=None, ip=None) -> Int64:
    return Int64(nvvm.read_ptx_sreg_clock64(T.i64(), loc=loc, ip=ip))


def atom_add_u32(addr: Int64, v: Int32) -> Int32:
    return inline_ptx(
        "atom.global.add.u32 {$w0}, [{$r0}], {$r1};",
        write_only_types=[Int32],
        read_only_args=[addr, v],
    )


def st_global_u64x2(addr: Int64, a: Int64, b: Int64):
    inline_ptx(
        "st.global.v2.u64 [{$r0}], { {$r1}, {$r2} };",
        read_only_args=[addr, a, b],
    )


def begin(stamps: Int64, slot: Int32) -> Int64:
    """One thread at kernel entry: claim the launch's record of ring slot
    ``slot`` (its count, kept in ``ts[0]``). The atomic is issued early so
    its latency overlaps the kernel."""
    return Int64(atom_add_u32(stamps + Int64(slot) * 8, Int32(1)))


def record(stamps: Int64, max_ctas: Int32, slot: Int32, ts) -> None:
    """The ``begin`` thread at exit: write ``ts[0:8]`` as the claimed record."""
    rec = (
        stamps
        + Int64(max_ctas) * 8
        + ((ts[0] % Int64(64)) * Int64(max_ctas) + Int64(slot)) * 64
    )
    for i in range(4):  # traced, not a DSL loop
        st_global_u64x2(rec + i * 16, ts[2 * i], ts[2 * i + 1])
