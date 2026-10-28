"""MOE-DEVICE-CHECK: the SM90 packed operand tasks on a CUDA device, against the CPU runtime's ops, at R = 1, 4 and 8.

    python -m superinfer.mpk.adapters.mirage.moe_device_check [--threads 128] [--baseline REF] [--iters 20] [--inter 576]
        [--act-quant] [--mma fp8]

Builds moe_device_harness.cu (runtime/tasks/hopper/v41_packed_linear_hopper.cuh: v41_moe_packed on the release's
FP4 experts, W13 [2 * 2304, 5120] and W2 [5120, 2304], 384 routed, top-6, this rank holding experts 40..47; and
v41_linear_packed on an FP8 [4096, 5120] matrix, with and without residual; one block per task on wire.py's grids)
for the local card with nvcc. Each case runs seeded inputs and random packed codes against adapters/cpu/runtime.py
on the same inputs (`_experts_linear`, whose slot of an expert held elsewhere stays zero; `_matmul`).

Rows: a case runs a plan of R rows with num_tokens of them live. A live row matches the CPU within one BF16 ulp of the
largest |output| of its (token, slot) row (2^-7 max |want|; a zero row exactly). A row t >= num_tokens stays
untouched, and an expert that only such rows route to is never read.

SwiGLU (patch 0027): the same W13 cases with the clamped silu_mul fused into the epilogue (experts_w13 + act on whole
experts, a task's gate rows from its column task; the FP8 linear + act on rows interleaved per task [gate | up], as
the shared expert), against the CPU's w13 then experts_act / shared_act (both clamp by swiglu_limit 10). Each case
counts the gate/up values past the limit and also runs the kernel unclamped (limit 0): that run must miss.

Combine (patch 0031): the routed W2, the shared W2 (FP8 [5120, 576], a world-4 rank's shard) and the combine as one
task per 40 output columns, against the CPU's experts_w2, shared_w2 (stored bf16) and moe_combine (float64, this
rank's experts only): the rank partial within one BF16 ulp of each row's largest |output|, dead rows untouched.

Timing (informational): W13 with every token routed to the same 6 local experts, at R = 1 and R = 8: the step reads
each expert's weights once, so R = 8 costs about what R = 1 does. `--baseline REF` builds the same harness against
REF's header (`git show REF:...`; the same task API, E3 or later), runs every case on it with the same inputs and
times it too: the outputs must be bit-identical to REF's (a change that keeps the arithmetic, e.g. a decode).

`--inter 576`: every case on experts of a world-4 TP-in-expert rank's slice (MPK_MOE_LAYOUT=tp: rank r holds
intermediate columns [576 r, 576 r + 576) of every expert), W13 [2 * 576, 5120] and W2 [5120, 576]. The combine's K is
then 4.5 mma chunks, its scale rows 18 bytes: the tail chunk and the byte-read scales.

`--act-quant`: the harness built with the routed W13 + SwiGLU and W2 + combine quantizing their activations as the
release's linear() does (patch 0045, MPK_ACT_QUANT=1; E4M3 per 32 along K, UE8M0 scale), against the CPU on
`_act_quant` of the same inputs (SI_CPU_ACT_QUANT=1's values) for those two; the shared expert's linears stay bf16 on
both. The same one-ulp bound, and each case's device output at least 2x farther (mean |d|) from the unquantized CPU
result than from the quantized one (the flag changes the values).

`--mma fp8` (patch 0047, MPK_MOE_MMA=fp8; implies --act-quant's comparison): the SwiGLU W13 and the W2 + combine on
m16n8k32 E4M3, their x and act handed over as FP8 rows (`fp8_rows`: _act_quant's E4M3 codes in the mma's B order and UE8M0 scales, as the producer
writes them). The rows are checked against _act_quant first: their decoded values must equal it bit for bit. The bound
is two BF16 ulps, not one: the E4M3 MMA's accumulator keeps fewer bits than fp32 (on sm_89, |c - exact| up to 2^-10
of the largest of a group's 32 products, 2^-13.3 on average; each group is one MMA from zero, then fp32), which costs
the SwiGLU W13 up to ~1.1 ulp where the bf16 mma stays near 0.3. The SwiGLU W13 runs twice: with a bf16 act out (the
header's FP8 1, checked as above), then with its actq epilogue (FP8 2), whose codes and scales must be that act's
fp8_rows byte for byte (zero for another rank's slot). Its tasks take whole 32-groups, so R 5 runs at 192 columns.

Prints one line per case, the timing lines, and `MOE-DEVICE-CHECK: PASS|FAIL`, or `MOE-DEVICE-CHECK: SKIP <why>`
without nvcc or a device. The tasks are SIMT only, so an SM89 card runs them.
"""

from __future__ import annotations

import argparse
import ctypes
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import torch

from superinfer.mpk.adapters.cpu.runtime import _act_quant, _experts_linear, _matmul, _moe_combine, _silu_mul
from superinfer.mpk.adapters.mirage.hc_device_check import (TASKS, device_arch, fp8_decode, fp8_row_bytes, fp8_rows,
                                                       nvcc)
from superinfer.mpk.builders import packed
from superinfer.mpk.builders.packed_weight import PackedWeight

HERE = Path(__file__).resolve().parent
HARNESS = HERE / "moe_device_harness.cu"
HEADER = "superinfer/mpk/adapters/mirage/runtime/tasks/hopper/v41_packed_linear_hopper.cuh"
HIDDEN, INTER, EXPERTS, TOPK = 5120, 2304, 384, 6  # the release (tests/.../deepseek_v4_1/config.json)
LO, LOCAL = 40, 8  # this rank's experts [40, 48)
LIN_K, LIN_N = 5120, 4096
SHARED_INTER = 576  # the shared expert's intermediate on one of 4 ranks (2304 / 4)
REMOTE = (3, 100, 383)  # routed experts another rank holds
AQ = False  # --act-quant
FP8 = False  # --mma fp8
BOUND = 1.0  # BF16 ulps a case may be off: 2 under --mma fp8
AQ_MISS: list[float] = []  # --act-quant: each routed case's miss() of the unquantized CPU result
OUTPUTS: list[torch.Tensor] = []  # every device output of a run, in order: --baseline compares two runs bitwise
SENTINEL = 1234.0  # a dead row's output before the task: it must stay
LIMIT = 10.0  # the release's swiglu_limit
ACT_ROWS = 32  # moe_device_harness.cu: output columns a SwiGLU task writes


@dataclass(frozen=True)
class Case:
    name: str
    kind: str  # "moe" or "linear"
    rows: int  # R, the plan's rows (the task's BATCH)
    live: int  # num_tokens this step
    residual: bool = False
    cols: int = 32  # act: the MoE SwiGLU task's output columns (wire's width at R; the linear's stays ACT_ROWS)


CASES = (
    Case("R 1", "moe", 1, 1),
    Case("R 4", "moe", 4, 4),
    Case("R 8", "moe", 8, 8),
    Case("R 8, 3 live, the dead rows' experts unread", "moe", 8, 3),
    Case("R 8, 1 live (a decode step)", "moe", 8, 1),
    Case("R 1", "linear", 1, 1),
    Case("R 4, residual", "linear", 4, 4, True),
    Case("R 8", "linear", 8, 8),
    Case("R 8, 3 live, residual", "linear", 8, 3, True),
    Case("R 8, 1 live (a decode step), residual", "linear", 8, 1, True),
    Case("R 5", "linear", 5, 5),
    Case("R 6, 4 live, residual", "linear", 6, 4, True),
    Case("R 1", "act", 1, 1),
    Case("R 4", "act", 4, 4),
    Case("R 8", "act", 8, 8),
    Case("R 8, 3 live", "act", 8, 3),
    Case("R 5, 144-column tasks", "act", 5, 5, cols=144),
    Case("R 6, 192-column tasks, 4 live", "act", 6, 4, cols=192),
    Case("R 1", "combine", 1, 1),
    Case("R 4", "combine", 4, 4),
    Case("R 8", "combine", 8, 8),
    Case("R 8, 3 live", "combine", 8, 3),
    Case("R 5", "combine", 5, 5),
    Case("R 6, 4 live", "combine", 6, 4),
)


def ulps(got: torch.Tensor, want: torch.Tensor) -> float:
    """max |got - want| over one BF16 ulp of the row's largest |want| (2^-7 max |want|); a zero row must match exactly.
    A NaN is infinitely off (Python's max over the rows would skip it)."""
    d = float((got.double() - want.double()).abs().max())
    if d != d:
        return float("inf")
    return d / max(float(want.abs().max()) * 2**-7, 2**-133)


FP8_FILL = 0xA5  # a dead actq row's bytes before the task: they must stay


def miss(got: torch.Tensor, want: torch.Tensor, plain: torch.Tensor) -> float:
    """mean |got - plain| over mean |got - want|: how much farther the device is from the unquantized CPU result than
    from the quantized one (act_quant's error is noise across a row, so a row's max can stay within one ulp)."""
    return float((got - plain).abs().mean()) / max(float((got - want).abs().mean()), 2**-133)


def build(compiler: str, arch: str, out: Path, tasks: Path = TASKS, split: bool = True) -> ctypes.CDLL:
    """The harness on `tasks`' header; split: with the MPK_MOE_SPLIT=active entry points (headers from patch 0049)."""
    cmd = [compiler, "-O2", "-std=c++17", "-shared", "-Xcompiler", "-fPIC",
           f"-gencode=arch=compute_{arch},code=sm_{arch}", f"-I{tasks / 'hopper'}", f"-I{tasks / 'common'}",
           f"-I{TASKS.parent / 'include/mirage/persistent_kernel'}", f"-DMOE_HIDDEN={HIDDEN}", f"-DMOE_INTER={INTER}",
           f"-DMOE_EXPERTS={EXPERTS}", f"-DMOE_TOPK={TOPK}", f"-DMOE_LO={LO}", f"-DMOE_LOCAL={LOCAL}",
           f"-DLIN_K={LIN_K}", f"-DLIN_N={LIN_N}", f"-DMOE_SHARED_INTER={SHARED_INTER}", f"-DMOE_AQ={int(AQ)}", f"-DMOE_FP8={int(FP8)}",
           f"-DMOE_SPLIT={int(split)}", str(HARNESS),
           "-o", str(out)]
    host = shutil.which("g++-14")  # nvcc 12.8 rejects gcc 15
    if host:
        cmd[1:1] = ["-ccbin", host]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    lib = ctypes.CDLL(str(out))
    lib.moe_run.argtypes = [ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 6 + [ctypes.c_int] * 3 \
        + [ctypes.POINTER(ctypes.c_float)]
    lib.linear_run.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3 \
        + [ctypes.POINTER(ctypes.c_float)]
    lib.moe_act_run.argtypes = [ctypes.c_int] * 2 + [ctypes.c_void_p] * 6 + [ctypes.c_int] * 2 + [ctypes.c_float]
    if FP8:
        lib.moe_act_ref_run.argtypes = lib.moe_act_run.argtypes
    lib.linear_act_run.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2 + [ctypes.c_float]
    lib.combine_run.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 9 + [ctypes.c_int] * 2
    if split:
        lib.moe_act_split_run.argtypes = lib.moe_act_run.argtypes
        lib.moe_split_cover.argtypes = [ctypes.c_int] * 3 + [ctypes.c_void_p]
    lib.split = split
    return lib


def split_cover(lib: ctypes.CDLL) -> tuple[bool, str]:
    """MPK_MOE_SPLIT=active's mapping (v41_moe_split_chunk, the header's code): for every n of 1 .. 48 useful experts,
    T of 108 / 480 tasks (world-4 TP, EP R 5) and G of 18 / 72 32-column groups (I 576 / 2304), each (expert, group)
    is taken by exactly one task, the tail chunks and the idle tasks past n c included; and for each static split of Y
    column tasks a W13 grid could have (Y | G, Y | T), no chunk is wider than G / Y when n <= T / Y, so the task's
    ROWS (the static width) bounds it."""
    bad, bounds = [], 0
    for tasks in (108, 480):
        for groups in (18, 72):
            for n in range(1, 49):
                count = torch.zeros(n * groups, dtype=torch.int32)
                most = lib.moe_split_cover(tasks, groups, n, _p(count))
                if not bool((count == 1).all()):
                    bad.append(f"T {tasks} G {groups} n {n}: {int((count == 0).sum())} unwritten, "
                               f"{int((count > 1).sum())} written twice")
                for y in (y for y in range(1, groups + 1) if groups % y == 0 and tasks % y == 0):
                    if n <= tasks // y:
                        bounds += 1
                        if most > groups // y:
                            bad.append(f"T {tasks} G {groups} n {n}: a {most}-group chunk past Y {y}'s {groups // y}")
    return not bad, (f"every (expert, group) one task for n 1..48, T 108 / 480, G 18 / 72; chunks within the static "
                     f"width in {bounds} (T, G, Y, n)" if not bad else "; ".join(bad[:4]))


def _p(t: torch.Tensor | None) -> ctypes.c_void_p:
    return ctypes.c_void_p(None if t is None else t.data_ptr())


def experts(g: torch.Generator, w13: bool) -> PackedWeight:
    """Random FP4 codes (every nibble is a value) and scales 2^-7..2^-4 for this rank's experts."""
    n, k = (2 * INTER, HIDDEN) if w13 else (HIDDEN, INTER)
    codes = torch.randint(0, 256, (LOCAL, n, k // 2), generator=g, dtype=torch.uint8)
    scale = torch.randint(120, 124, (LOCAL, n, k // 32), generator=g, dtype=torch.uint8)
    return PackedWeight(packed.FP4, codes, scale, (LOCAL, n, k))


def dense_codes(g: torch.Generator, n: int, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Random E4M3 codes (0x7F / 0xFF, NaN, cleared) on a 32x32 scale grid."""
    codes = torch.randint(0, 256, (n, k), generator=g, dtype=torch.uint8)
    codes[(codes & 0x7F) == 0x7F] = 0
    return codes, torch.randint(118, 122, (n // 32, k // 32), generator=g, dtype=torch.uint8)


def dense(g: torch.Generator) -> PackedWeight:
    return PackedWeight(packed.FP8, *dense_codes(g, LIN_N, LIN_K), (LIN_N, LIN_K))


def routing(g: torch.Generator, rows: int, live: int, shared: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """(routing_indices [E, R], moe_mask [E + 1]) as router_topk builds them over all R rows: live rows pick 6 of the
    local experts and REMOTE; dead rows pick experts no live row picks (local ones among them), so a task that read a
    dead row would read an expert nothing live needs."""
    pool = list(range(LO, LO + LOCAL)) + list(REMOTE)
    picks = []
    for t in range(rows):
        if shared:
            picks.append(list(range(LO, LO + TOPK)))
        elif t < live:
            order = torch.randperm(len(pool), generator=g)[:TOPK]
            picks.append([pool[i] for i in order])
        else:
            unused = sorted({e for e in range(LO - 2, LO + LOCAL + 4)} - {e for p in picks[:live] for e in p})
            order = torch.randperm(len(unused), generator=g)[:TOPK]
            picks.append([unused[i] for i in order])
    table = torch.zeros(EXPERTS, rows, dtype=torch.int32)
    for t, p in enumerate(picks):
        for j, e in enumerate(p):
            table[e, t] = j + 1
    active = torch.unique(torch.tensor(picks).flatten())
    mask = torch.zeros(EXPERTS + 1, dtype=torch.int32)
    mask[: active.numel()] = active.to(torch.int32)
    mask[-1] = active.numel()
    return table, mask


def cpu_moe(weight: PackedWeight, x: torch.Tensor, table: torch.Tensor, mask: torch.Tensor, w13: bool) -> torch.Tensor:
    """adapters/cpu/runtime.py's experts_w13 / experts_w2 on this rank's experts."""
    key = "experts.w13" if w13 else "experts.w2"
    tiles: dict[int, torch.Tensor] = {}  # each expert dequantised once

    def expert_linear(op: object, e: int, xe: torch.Tensor) -> torch.Tensor:
        if e not in tiles:
            tiles[e] = weight.rows(0, weight.shape[-2], e)
        return torch.nn.functional.linear(xe[None].bfloat16(), tiles[e]).float()[0]

    rt = SimpleNamespace(cfg={"num_experts_per_tok": TOPK}, experts=(LO, LO + LOCAL), expert_linear=expert_linear)
    op = SimpleNamespace(name=key, inputs=("x", "routing_indices", "moe_mask"), outputs=("out",),
                         weights={key: (LOCAL, weight.shape[-2])})
    return _experts_linear(rt, op, {"x": x, "routing_indices": table, "moe_mask": mask}, 0, 0)["out"]


def check_moe(lib: ctypes.CDLL, case: Case, weights: dict, threads: int, g: torch.Generator) -> list[tuple]:
    rows = []
    table, mask = routing(g, case.rows, case.live)
    for w13 in (True, False):
        weight = weights[w13]
        k, n = weight.shape[-1], weight.shape[-2]
        x = torch.randn((case.rows, k) if w13 else (case.rows, TOPK, k), generator=g).bfloat16()
        out = torch.full((case.rows, TOPK, n), SENTINEL, dtype=torch.bfloat16)
        ms = ctypes.c_float(0.0)
        rc = lib.moe_run(case.rows, int(w13), _p(x), _p(weight.codes), _p(weight.scale), _p(table), _p(mask),
                         _p(out), case.live, threads, 0, ctypes.byref(ms))
        if rc != 0:
            raise RuntimeError(f"moe_run: CUDA error {rc}")
        OUTPUTS.append(out.clone())
        want = cpu_moe(weight, x[: case.live], table[:, : case.live].contiguous(), mask, w13)
        got = out[: case.live].float()
        ratio = max(ulps(got[t, j], want[t, j]) for t in range(case.live) for j in range(TOPK))
        dead = bool((out[case.live:] == SENTINEL).all())
        rows.append((f"experts_{'w13' if w13 else 'w2'}", float((got - want).abs().max()), ratio, dead))
    return rows


def check_linear(lib: ctypes.CDLL, case: Case, weight: PackedWeight, threads: int, g: torch.Generator) -> list[tuple]:
    x = torch.randn(case.rows, LIN_K, generator=g).bfloat16()
    res = torch.randn(case.rows, LIN_N, generator=g).bfloat16() if case.residual else None
    out = torch.full((case.rows, LIN_N), SENTINEL, dtype=torch.bfloat16)
    scale = weight.row_scales()  # held: _p takes the address only
    ms = ctypes.c_float(0.0)
    rc = lib.linear_run(case.rows, _p(x), _p(weight.codes), _p(scale), _p(res), _p(out), case.live, threads, 0,
                        ctypes.byref(ms))
    if rc != 0:
        raise RuntimeError(f"linear_run: CUDA error {rc}")
    OUTPUTS.append(out.clone())
    op = SimpleNamespace(weights={"w": (LIN_N, LIN_K)}, repeat=1)
    want = _matmul(SimpleNamespace(weight=lambda op: weight), op, x[: case.live])
    if res is not None:  # bf16(bf16(acc) + residual), as the task and linear_swapAB_hopper round
        want = (want.bfloat16() + res[: case.live]).float()
    got = out[: case.live].float()
    ratio = max(ulps(got[t], want[t]) for t in range(case.live))
    return [("linear_packed", float((got - want).abs().max()), ratio, bool((out[case.live:] == SENTINEL).all()))]


def interleave(t: torch.Tensor, cols: int) -> torch.Tensor:
    """Rows [gate | up] -> per task [gate cols | up cols] (wire's shuffle of a gate/up weight, one group a task)."""
    half = t.shape[0] // 2
    g, u = t[:half].reshape(-1, cols, *t.shape[1:]), t[half:].reshape(-1, cols, *t.shape[1:])
    return torch.cat([g, u], dim=1).reshape(t.shape).contiguous()


def check_act(lib: ctypes.CDLL, case: Case, weights: dict, linear: PackedWeight, threads: int,
              g: torch.Generator) -> list[tuple]:
    """(task, max |d|, ulps, dead untouched, values past the limit, ulps of the unclamped kernel)."""
    rows = []
    table, mask = routing(g, case.rows, case.live)
    weight = weights[True]
    x = torch.randn(case.rows, HIDDEN, generator=g).bfloat16()
    gate_up = cpu_moe(weight, _act_quant(x[: case.live]) if AQ else x[: case.live], table[:, : case.live].contiguous(),
                      mask, True)
    want = _silu_mul(gate_up, LIMIT)
    plain = _silu_mul(cpu_moe(weight, x[: case.live], table[:, : case.live].contiguous(), mask, True), LIMIT) \
        if AQ else None
    past = int((gate_up[..., :INTER] > LIMIT).sum() + (gate_up[..., INTER:].abs() > LIMIT).sum())
    res = []
    xd = x
    if FP8:
        xd = fp8_rows(x)
        if not torch.equal(fp8_decode(xd, HIDDEN).view(torch.int16), _act_quant(x).view(torch.int16)):
            raise RuntimeError("fp8_rows does not decode to _act_quant's values")
    cols = 192 if FP8 and case.cols % 32 else case.cols  # actq: whole 32-groups a task (the harness's R 5)
    local = torch.zeros(case.rows, TOPK, dtype=torch.bool)  # (token, slot) routed to an expert this rank holds
    for e, t in table[LO:LO + LOCAL].nonzero().tolist():
        local[t, int(table[LO + e, t]) - 1] = True
    actq = [0, True]  # bytes off fp8_rows(the bf16 act), dead rows untouched
    split = [0, True]  # SPLIT: bytes off the static split's on held live slots, the other slots untouched
    held = local & (torch.arange(case.rows) < case.live)[:, None]
    for limit in (LIMIT, 0.0):
        out = torch.full((case.rows, TOPK, INTER), SENTINEL, dtype=torch.bfloat16)
        # FP8: the FP8 mma with a bf16 act out (the header's FP8 1), then its actq epilogue against that act
        run = lib.moe_act_ref_run if FP8 else lib.moe_act_run
        rc = run(case.rows, cols, _p(xd), _p(weight.codes), _p(weight.scale), _p(table), _p(mask), _p(out),
                 case.live, threads, limit)
        if rc != 0:
            raise RuntimeError(f"moe_act_run: CUDA error {rc}")
        OUTPUTS.append(out.clone())
        got = out[: case.live].float()
        res.append((float((got - want).abs().max()),
                    max(ulps(got[t, j], want[t, j]) for t in range(case.live) for j in range(TOPK)),
                    bool((out[case.live:] == SENTINEL).all())))
        if plain is not None and limit:
            AQ_MISS.append(miss(got, want, plain))
        if FP8:
            aq = torch.full((case.rows, TOPK, fp8_row_bytes(INTER)), FP8_FILL, dtype=torch.uint8)
            rc = lib.moe_act_run(case.rows, cols, _p(xd), _p(weight.codes), _p(weight.scale), _p(table), _p(mask),
                                 _p(aq), case.live, threads, limit)
            if rc != 0:
                raise RuntimeError(f"moe_act_run: CUDA error {rc}")
            OUTPUTS.append(aq.clone())
            ref = fp8_rows(out[: case.live]) * local[: case.live, :, None]  # another rank's slot: zero codes, scales
            n = INTER + INTER // 32  # the codes and scales (the padding past them is no one's)
            actq[0] += int((aq[: case.live, :, :n] != ref[..., :n]).sum())
            actq[1] &= bool((aq[case.live:] == FP8_FILL).all())
        if lib.split:  # MPK_MOE_SPLIT=active (patch 0049): the same bits, whatever the cut
            ref = aq if FP8 else out
            fill = FP8_FILL if FP8 else SENTINEL
            n = INTER + INTER // 32 if FP8 else INTER  # actq: the codes and scales
            bits = (lambda t: t[..., :n]) if FP8 else (lambda t: t.view(torch.int16))
            # the case's width (chunks of a group or two here), then one column task a slot (chunks of many)
            for width in (192 if case.cols % 32 else case.cols, INTER):
                sp = torch.full_like(ref, fill)
                rc = lib.moe_act_split_run(case.rows, width, _p(xd), _p(weight.codes), _p(weight.scale), _p(table),
                                           _p(mask), _p(sp), case.live, threads, limit)
                if rc != 0:
                    raise RuntimeError(f"moe_act_split_run: CUDA error {rc}")
                split[0] += int((bits(sp)[held] != bits(ref)[held]).sum())
                split[1] &= bool((sp[~held] == fill).all())
    rows.append(("experts_w13+act", res[0][0], res[0][1], res[0][2], past, res[1][1]))
    if FP8:
        rows.append(("experts_w13+act actq", actq[0], 0.0, actq[1], 0, 0.0))
    if lib.split:
        rows.append(("experts_w13+act split", split[0], 0.0, split[1], 0, 0.0))
    xl = torch.randn(case.rows, LIN_K, generator=g).bfloat16()
    gate_up = _matmul(SimpleNamespace(weight=lambda op: linear), SimpleNamespace(weights={"w": (LIN_N, LIN_K)},
                                                                                  repeat=1), xl[: case.live])
    want = _silu_mul(gate_up.bfloat16().float(), LIMIT)
    past = int((gate_up[:, : LIN_N // 2] > LIMIT).sum() + (gate_up[:, LIN_N // 2:].abs() > LIMIT).sum())
    codes, scale = interleave(linear.codes, ACT_ROWS), interleave(linear.row_scales(), ACT_ROWS)
    res = []
    for limit in (LIMIT, 0.0):
        out = torch.full((case.rows, LIN_N // 2), SENTINEL, dtype=torch.bfloat16)
        rc = lib.linear_act_run(case.rows, _p(xl), _p(codes), _p(scale), _p(out), case.live, threads, limit)
        if rc != 0:
            raise RuntimeError(f"linear_act_run: CUDA error {rc}")
        OUTPUTS.append(out.clone())
        got = out[: case.live].float()
        res.append((float((got - want).abs().max()), max(ulps(got[t], want[t]) for t in range(case.live)),
                    bool((out[case.live:] == SENTINEL).all())))
    rows.append(("linear_packed+act", res[0][0], res[0][1], res[0][2], past, res[1][1]))
    return rows


def check_combine(lib: ctypes.CDLL, case: Case, weights: dict, threads: int, g: torch.Generator) -> list[tuple]:
    table, mask = routing(g, case.rows, case.live)
    weight = weights[False]
    act = torch.randn(case.rows, TOPK, INTER, generator=g).bfloat16()
    topk = torch.rand(case.rows, TOPK, generator=g)
    sx = torch.randn(case.rows, SHARED_INTER, generator=g).bfloat16()
    shared = PackedWeight(packed.FP8, *dense_codes(g, HIDDEN, SHARED_INTER), (HIDDEN, SHARED_INTER))
    live = slice(0, case.live)
    expert_out = cpu_moe(weight, _act_quant(act[live]) if AQ else act[live], table[:, live].contiguous(), mask,
                         False).bfloat16()
    x_shared = _matmul(SimpleNamespace(weight=lambda op: shared), SimpleNamespace(weights={"w": shared.shape},
                                                                                   repeat=1), sx[live]).bfloat16()
    rt = SimpleNamespace(cfg={"num_experts_per_tok": TOPK}, experts=(LO, LO + LOCAL))
    want = _moe_combine(rt, SimpleNamespace(outputs=("x",)), {
        "expert_out": expert_out, "topk_weight": topk[live], "x_shared": x_shared,
        "routing_indices": table[:, live].contiguous(), "moe_mask": mask}, 0, 0)["x"]
    out = torch.full((case.rows, HIDDEN), SENTINEL, dtype=torch.bfloat16)
    s_scale = shared.row_scales()
    actd = fp8_rows(act) if FP8 else act
    rc = lib.combine_run(case.rows, _p(actd), _p(weight.codes), _p(weight.scale), _p(table), _p(topk), _p(sx),
                         _p(shared.codes), _p(s_scale), _p(out), case.live, threads)
    if rc != 0:
        raise RuntimeError(f"combine_run: CUDA error {rc}")
    OUTPUTS.append(out.clone())
    got = out[live].float()
    if AQ:
        plain = _moe_combine(rt, SimpleNamespace(outputs=("x",)), {
            "expert_out": cpu_moe(weight, act[live], table[:, live].contiguous(), mask, False).bfloat16(),
            "topk_weight": topk[live], "x_shared": x_shared, "routing_indices": table[:, live].contiguous(),
            "moe_mask": mask}, 0, 0)["x"]
        AQ_MISS.append(miss(got, want, plain))
    return [("experts_w2+shared_w2+combine", float((got - want).abs().max()),
             max(ulps(got[t], want[t]) for t in range(case.live)), bool((out[case.live:] == SENTINEL).all()))]


def timing(lib: ctypes.CDLL, weight: PackedWeight, linear: PackedWeight, threads: int, iters: int,
           g: torch.Generator, label: str) -> list[str]:
    ms, lin = {}, {}
    for r, live in ((1, 1), (8, 8), (8, 1)):  # (8, 1): a decode step through an 8-row plan
        table, mask = routing(g, r, r, shared=True)
        x = torch.randn(r, HIDDEN, generator=g).bfloat16()
        out = torch.empty(r, TOPK, 2 * INTER, dtype=torch.bfloat16)
        t = ctypes.c_float(0.0)
        rc = lib.moe_run(r, 1, _p(x), _p(weight.codes), _p(weight.scale), _p(table), _p(mask), _p(out), live,
                         threads, iters, ctypes.byref(t))
        if rc != 0:
            raise RuntimeError(f"moe_run: CUDA error {rc}")
        ms[r, live] = t.value
        x = torch.randn(r, LIN_K, generator=g).bfloat16()
        out = torch.empty(r, LIN_N, dtype=torch.bfloat16)
        scale = linear.row_scales()
        rc = lib.linear_run(r, _p(x), _p(linear.codes), _p(scale), None, _p(out), live, threads, iters,
                            ctypes.byref(t))
        if rc != 0:
            raise RuntimeError(f"linear_run: CUDA error {rc}")
        lin[r, live] = t.value

    def line(what: str, mb: float, t: dict) -> str:
        return (f"MOE-DEVICE-CHECK time {label}: {what} ({mb:.1f} MB): R 1 {1e3 * t[1, 1]:.0f} us, R 8 "
                f"{1e3 * t[8, 8]:.0f} us ({t[8, 8] / t[1, 1]:.2f}x), R 8 with 1 live {1e3 * t[8, 1]:.0f} us "
                f"({t[8, 1] / t[1, 1]:.2f}x)")

    return [line("experts_w13, 6 shared experts", TOPK * 2 * INTER * (HIDDEN // 2 + HIDDEN // 32) / 1e6, ms),
            line("linear_packed FP8", LIN_N * LIN_K * 33 / 32 / 1e6, lin)]


def cases(lib: ctypes.CDLL, arch: str, a: argparse.Namespace, g: torch.Generator, weights: dict,
          linear: PackedWeight, show: bool) -> bool:
    """Every case on `lib`; True when all pass. `show`: print each case's line."""
    ok = True
    show and print(f"MOE-DEVICE-CHECK: sm_{arch}, {a.threads} threads, experts {LO}..{LO + LOCAL - 1} of {EXPERTS} "
          f"held (FP4), top-{TOPK}; linear FP8 [{LIN_N}, {LIN_K}]")
    for case in CASES:
        if case.kind == "act":
            for task, diff, ratio, dead, past, unclamped in check_act(lib, case, weights, linear, a.threads,
                                                                      g):
                if task.endswith(("actq", "split")):  # diff: bytes off
                    good = diff == 0 and dead
                    ok &= good
                    show and print(f"MOE-DEVICE-CHECK {task} {case.name}: {'ok' if good else 'FAIL'} {diff} "
                          + ("bytes off fp8_rows(the FP8 mma's bf16 act), clamped and not; dead rows "
                             f"{'untouched' if dead else 'WRITTEN'}" if task.endswith("actq") else
                             f"values off the static split's (MPK_MOE_SPLIT=active, the case's width and one task "
                             f"a slot) on the live slots this rank holds, clamped and not; the other slots {'untouched' if dead else 'WRITTEN'}"))
                    continue
                good = ratio <= BOUND and dead and (past == 0 or unclamped > 1)
                ok &= good
                show and print(f"MOE-DEVICE-CHECK {task} {case.name}: {'ok' if good else 'FAIL'} max |d| {diff:.3e}, "
                      f"{ratio:.2f} of one BF16 ulp; dead rows {'untouched' if dead else 'WRITTEN'}; "
                      f"{past} gate/up values past {LIMIT:g}, the unclamped kernel {unclamped:.1f} ulp off")
            continue
        rows = check_moe(lib, case, weights, a.threads, g) if case.kind == "moe" else \
            check_combine(lib, case, weights, a.threads, g) if case.kind == "combine" else \
            check_linear(lib, case, linear, a.threads, g)
        for task, diff, ratio, dead in rows:
            good = ratio <= BOUND and dead
            ok &= good
            show and print(f"MOE-DEVICE-CHECK {task} {case.name}: {'ok' if good else 'FAIL'} max |d| {diff:.3e}, "
                  f"{ratio:.2f} of one BF16 ulp; dead rows {'untouched' if dead else 'WRITTEN'}")
    return ok


def split_emission(lib: ctypes.CDLL, threads: int, g: torch.Generator, cold: bool) -> bool:
    """0058: exact TP R6 grid, corrected/old active split versus plain unsplit."""
    lib.moe_split_emission_run.argtypes = (
        [ctypes.c_int] * 2 + [ctypes.c_void_p] * 6 + [ctypes.c_int] * 2 + [ctypes.c_float, ctypes.POINTER(ctypes.c_float)]
    )
    weight = experts(g, True)
    x = torch.randn(6, HIDDEN, generator=g).bfloat16()
    reference_gate = torch.nn.functional.linear(x[:1], weight.rows(0, 2 * INTER, 0)).float()
    variants = ((576, 1), (192, 1), (192, 0))
    ok = True
    for distinct in (6, 22, 36):
        picks = [[(6 * b + j) % distinct for j in range(6)] for b in range(6)]
        table = torch.zeros(EXPERTS, 6, dtype=torch.int32)
        for b, row in enumerate(picks):
            for j, expert in enumerate(row):
                table[expert, b] = j + 1
        mask = torch.zeros(EXPERTS + 1, dtype=torch.int32)
        mask[:distinct] = torch.arange(distinct)
        mask[-1] = distinct
        print(f"MOE-SPLIT-EMISSION routes U={distinct}: {picks}")
        for live in (6, 4, 1):
            for limit in (LIMIT, 0.0):
                outputs, canaries = [], True
                for cols, split in variants:
                    out = torch.full((6, TOPK, INTER), SENTINEL, dtype=torch.bfloat16)
                    rc = lib.moe_split_emission_run(
                        cols, split, _p(x), _p(weight.codes), _p(weight.scale), _p(table), _p(mask), _p(out), live, threads, limit, None
                    )
                    if rc != 0:
                        raise RuntimeError(f"moe_split_emission_run ROWS{cols}/SPLIT{split}: CUDA error {rc}")
                    good = bool(torch.isfinite(out[:live]).all()) and bool((out[:live] != SENTINEL).all())
                    good &= bool((out[live:] == SENTINEL).all())
                    canaries &= good  # the launcher also checks device-side guard bytes
                    ok &= good
                    outputs.append(out.clone())
                same = all(torch.equal(outputs[0].view(torch.int16), out.view(torch.int16)) for out in outputs[1:])
                reference = _silu_mul(reference_gate, limit)[0]
                ratio = ulps(outputs[0][0, 0].float(), reference)
                ok &= same and ratio <= BOUND
                print(
                    f"MOE-SPLIT-EMISSION U={distinct} live={live} limit={limit:g}: "
                    f"{'ok' if same and canaries and ratio <= BOUND else 'FAIL'} ROWS/SPLIT=576/1,192/1,192/0 grid36x3 "
                    f"bit-identical={same} canaries={canaries} CPU-row0-slot0={ratio:.3f} ulp"
                )
        if cold and distinct == 22:
            for repeat, (cols, split) in enumerate((*variants, *reversed(variants))):
                samples = (ctypes.c_float * 120)()
                out = torch.full((6, TOPK, INTER), SENTINEL, dtype=torch.bfloat16)
                rc = lib.moe_split_emission_run(
                    cols, split, _p(x), _p(weight.codes), _p(weight.scale), _p(table), _p(mask), _p(out), 6, threads, LIMIT, samples
                )
                if rc != 0:
                    raise RuntimeError(f"moe_split_emission cold ROWS{cols}/SPLIT{split}: CUDA error {rc}")
                for i, us in enumerate(samples):
                    print(f"MOE-SPLIT-COLD repeat={repeat} rows={cols} split={split} sample={i} grid_us={us:.6f}")
                print(
                    f"MOE-SPLIT-COLD rows={cols} split={split}: median={torch.tensor(list(samples)).median().item():.6f} us "
                    "R6 U22 grid36x3 smem98304, 96MiB flush/sample, standalone CUDA events"
                )
    print(f"MOE-SPLIT-EMISSION: {'PASS' if ok else 'FAIL'} TP384 R6, 18 cases, ROWS/SPLIT=576/1,192/1,192/0 grid36x3, {threads} threads")
    return ok


def main(argv: list[str] | None = None) -> int:
    global INTER, AQ, FP8, BOUND, LO, LOCAL
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--split-emission",
        action="store_true",
        help="0058: TP384 R6 corrected/old split vs unsplit; same 108-task grid, bit identity and canaries",
    )
    p.add_argument(
        "--split-cold",
        action="store_true",
        help="with --split-emission: 120 cold grid samples per variant, forward/reverse at U22",
    )
    p.add_argument("--threads", type=int, default=128, help="block size: wire.BLOCK")
    p.add_argument("--baseline", help="also run every case and time the task body at this git ref: outputs bit-identical")
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--inter", type=int, default=INTER,
                   help="an expert's intermediate size: 2304 whole (EP), 576 a world-4 TP-in-expert slice")
    p.add_argument("--act-quant", action="store_true",
                   help="the routed W13 + SwiGLU and W2 + combine with act_quant (patch 0045), against _act_quant")
    p.add_argument("--mma", choices=("bf16", "fp8"), default="bf16",
                   help="fp8: the SwiGLU W13 on E4M3 mma from FP8 x rows (patch 0047); implies --act-quant")
    a = p.parse_args(argv)
    if a.split_cold and not a.split_emission:
        p.error("--split-cold requires --split-emission")
    if a.split_emission and (a.inter != 576 or a.threads != 128 or a.act_quant or a.mma != "bf16" or a.baseline):
        p.error("--split-emission requires --inter 576 --threads 128, BF16, no act-quant/baseline")
    if a.split_emission:
        LO, LOCAL = 0, EXPERTS
    a.act_quant |= a.mma == "fp8"
    if a.act_quant and a.baseline:
        p.error("--act-quant builds a template flag older headers lack: no --baseline")
    INTER, AQ, FP8 = a.inter, a.act_quant, a.mma == "fp8"
    BOUND = 2.0 if FP8 else 1.0
    compiler, arch = nvcc(), device_arch()
    if compiler is None or arch is None:
        print(f"MOE-DEVICE-CHECK: SKIP {'no nvcc' if compiler is None else 'no CUDA device'}")
        return 0
    try:
        with tempfile.TemporaryDirectory(prefix="moe-device-check.") as tmp:
            lib = build(compiler, arch, Path(tmp) / "harness.so")
            g = torch.Generator().manual_seed(a.seed)
            if a.split_emission:
                return 0 if split_emission(lib, a.threads, g, a.split_cold) else 1
            weights = {True: experts(g, True), False: experts(g, False)}
            linear = dense(g)
            ok = cases(lib, arch, a, g, weights, linear, True)
            covered, detail = split_cover(lib)
            ok &= covered
            print(f"MOE-DEVICE-CHECK split mapping: {'ok' if covered else 'FAIL'} {detail}")
            if AQ:
                missed = min(AQ_MISS)
                ok &= missed >= 2
                print(f"MOE-DEVICE-CHECK act_quant: {'ok' if missed >= 2 else 'FAIL'} {len(AQ_MISS)} routed cases at "
                      f"least {missed:.1f}x farther (mean |d|) from the unquantized CPU result than from _act_quant's")
            print("\n".join(timing(lib, weights[True], linear, a.threads, a.iters, g, "this tree")))
            if a.baseline:
                base = Path(tmp) / "base"
                shutil.copytree(TASKS / "common", base / "common")
                (base / "hopper").mkdir()
                (base / "hopper" / Path(HEADER).name).write_bytes(subprocess.run(
                    ["git", "show", f"{a.baseline}:{HEADER}"], check=True, capture_output=True,
                    cwd=HERE.parents[3]).stdout)
                old = build(compiler, arch, Path(tmp) / "base.so", tasks=base, split=False)
                ours = OUTPUTS[:]
                OUTPUTS.clear()
                g = torch.Generator().manual_seed(a.seed)
                weights = {True: experts(g, True), False: experts(g, False)}
                cases(old, arch, a, g, weights, dense(g), False)
                same = sum(bool((x.view(torch.int16) == y.view(torch.int16)).all()) for x, y in zip(ours, OUTPUTS))
                exact = same == len(ours) == len(OUTPUTS)
                ok &= exact
                print(f"MOE-DEVICE-CHECK bit-exact vs {a.baseline}: {same} of {len(ours)} case outputs identical "
                      f"({'ok' if exact else 'FAIL'})")
                print("\n".join(timing(old, weights[True], linear, a.threads, a.iters, g, f"baseline {a.baseline}")))
    except (subprocess.CalledProcessError, RuntimeError, OSError) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        print(f"MOE-DEVICE-CHECK: FAIL {type(exc).__name__}: {' '.join(str(detail).split())[:400]}")
        return 1
    print(f"MOE-DEVICE-CHECK: {'PASS' if ok else 'FAIL'} {len(CASES)} cases at R 1, 4, 5, 6, 8: v41_moe_packed (W13, W2, "
          f"W13 + SwiGLU, W2 + shared W2 + combine) and v41_linear_packed (+ SwiGLU) within {BOUND:g} BF16 ulp of the CPU runtime, dead rows untouched, "
          f"the swiglu clamp exercised; expert intermediate {INTER}{'; routed act_quant' if AQ else ''}"
          f"{'; W13 on FP8 mma' if FP8 else ''}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
