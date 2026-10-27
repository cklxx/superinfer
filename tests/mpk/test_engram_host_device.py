"""The host-resident Engram tasks on a CUDA device, against the CPU path (docs/reports/engram-host-resident.md).

tests/mpk/_engram_harness.cu runs the three impls of superinfer/mpk/adapters/mirage/runtime/tasks/hopper/
v41_engram_hopper.cuh, one block each. The hash must equal NgramHashMapping.hash_ids exactly; the gather, reading
its table from pinned host memory through the host address, must equal the stored rows widened to BF16 exactly; the
gate must equal adapters/cpu/runtime.py engram_gate within one BF16 ulp (its reductions run in another order).
UNTESTED: never run; no device was used for this branch. SIMT only, so it runs on SM89+.

    SUPERINFER_RUN_GPU=1 pytest tests/mpk/test_engram_host_device.py
"""

from __future__ import annotations

import ctypes
import shutil
import subprocess

import numpy as np
import pytest

from superinfer.mpk.builders.engram import NgramHashMapping, build_engram_host_plan
from tests.mpk.test_engram_host_resident import tiny
from tests.mpk.test_engram_packed_cpu import WINDOWS, payload
from tests.mpk.test_glue6_device import ROOT, TASKS, THREADS, _nvcc

pytestmark = pytest.mark.gpu

HARNESS = ROOT / "tests/mpk/_engram_harness.cu"
EPS = 1e-6  # the harness's EPS_BITS and CLAMP_BITS


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    import torch

    nvcc = _nvcc()
    if nvcc is None:
        pytest.skip("needs a device toolchain: nvcc not found (CUDA_HOME, PATH, ~/.cache/superinfer/cuda-12.8)")
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}" + ("a" if major == 9 else "")
    out = tmp_path_factory.mktemp("engram") / "harness.so"
    cmd = [nvcc, "-O2", "-std=c++17", "-shared", "-Xcompiler", "-fPIC", f"-gencode=arch=compute_{arch},code=sm_{arch}",
           f"-I{TASKS / 'hopper'}", f"-I{TASKS / 'common'}",
           f"-I{ROOT / 'superinfer/mpk/adapters/mirage/runtime/include/mirage/persistent_kernel'}", str(HARNESS), "-o",
           str(out)]
    if shutil.which("g++-14"):  # nvcc 12.8 rejects gcc 15
        cmd[1:1] = ["-ccbin", "g++-14"]
    subprocess.run(cmd, check=True, capture_output=True)
    return ctypes.CDLL(str(out))


def _p(t):
    return ctypes.c_void_p(t.data_ptr())


@pytest.mark.parametrize("threads", THREADS)
def test_hash_on_the_device_equals_the_host_hash(lib, threads):
    import torch

    cfg = tiny()
    op = next(op for op in build_engram_host_plan(cfg).ops if op.name == "engram_hash" and op.layer == 1)
    constants = torch.tensor([*op.attrs["multipliers"], *op.attrs["primes"], *op.attrs["offsets"]],
                             dtype=torch.int64, device="cuda")
    windows = torch.tensor(WINDOWS, dtype=torch.int64, device="cuda")
    ids = torch.full((3, 6), -7, dtype=torch.int32, device="cuda")
    assert lib.launch_hash(_p(windows), _p(constants), _p(ids), threads) == 0
    want = NgramHashMapping.from_config(cfg).hash_ids(np.array(WINDOWS))[1]
    assert np.array_equal(ids.cpu().numpy(), want)


@pytest.mark.parametrize("packed", [True, False])
@pytest.mark.parametrize("threads", THREADS)
def test_gather_reads_pinned_host_rows_zero_copy(lib, packed, threads):
    import torch

    codes, scales, widened = payload(204, 64, row_scales=True)
    if packed:
        table, scale = codes.view(torch.uint8).pin_memory(), scales.view(torch.uint8).pin_memory()
    else:
        table, scale = widened.pin_memory(), None
    ids = torch.tensor([[3, 6, 13, 29, 51, 67], [1, -1, 22, 35, 38, 66], [203, 0, 13, 23, 36, 66]],
                       dtype=torch.int32, device="cuda")
    rows = torch.full((3, 6, 64), float("nan"), dtype=torch.bfloat16, device="cuda")
    assert lib.launch_gather(int(packed), _p(ids), _p(table), _p(scale) if packed else None, _p(rows), threads) == 0
    want = widened[ids.cpu().clamp_min(0).long()]
    want[1, 1] = 0
    assert torch.equal(rows.cpu(), want)


@pytest.mark.parametrize("threads", THREADS)
def test_gate_equals_the_cpu_gate(lib, threads):
    import torch

    from superinfer.mpk.adapters.cpu.runtime import engram_gate

    g = torch.Generator().manual_seed(3)
    hidden, kv = torch.randn(3, 4, 64, generator=g).bfloat16(), torch.randn(3, 5, 64, generator=g).bfloat16()
    q, k = torch.randn(4, 64, generator=g).bfloat16(), torch.randn(4, 64, generator=g).bfloat16()
    want = engram_gate(hidden, kv, q, k, eps=EPS, clamp_value=EPS)
    dev = [t.cuda().contiguous() for t in (hidden, kv, q, k)]
    out = torch.empty(3, 4 * 64, dtype=torch.bfloat16, device="cuda")
    assert lib.launch_gate(*(_p(t) for t in dev), _p(out), threads) == 0
    got = out.cpu().reshape(3, 4, 64).float()
    ulp = (want.float().abs() * 2**-7).clamp_min(2**-133)
    assert ((got - want.float()).abs() <= ulp).all()
