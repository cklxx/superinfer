"""The slotted argmax of the (8, 8, 8) cut on a CUDA device (tasks/hopper/v41_argmax_slots_hopper.cuh, patch 0006).

Each of 8 ranks packs its argmax_partial candidates (bf16 value, rank-local int64 index) as 8 byte lanes in its slot,
+0 elsewhere; the slots are summed in bf16, as the NVLS tile allreduce sums them; unpack must return every rank's
candidates exactly -- values bit for bit, indices offset to the whole vocab -- and argmax_reduce's pick over them is
the argmax of the whole bf16 logits row, ties to the lowest index. tests/mpk/_argmax_slots_harness.cu runs the task
impls, one block each; SIMT, so any SM80+ card.

    SUPERINFER_RUN_GPU=1 pytest tests/mpk/test_argmax_slots_device.py
"""

from __future__ import annotations

import ctypes
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.mpk.test_glue6_device import ROOT, TASKS, _nvcc

pytestmark = pytest.mark.gpu

HARNESS = Path(__file__).with_name("_argmax_slots_harness.cu")
WORLD, TASKS_PER_RANK, BATCH, VOCAB = 8, 2, 2, 16160  # _argmax_slots_harness.cu


@pytest.fixture(scope="module")
def lib(tmp_path_factory):
    import torch

    nvcc = _nvcc()
    if nvcc is None:
        pytest.skip("needs a device toolchain: nvcc not found (CUDA_HOME, PATH, ~/.cache/superinfer/cuda-12.8)")
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}" + ("a" if major == 9 else "")
    out = tmp_path_factory.mktemp("slots") / "harness.so"
    cmd = [nvcc, "-O2", "-std=c++17", "-shared", "-Xcompiler", "-fPIC", f"-gencode=arch=compute_{arch},code=sm_{arch}",
           f"-I{TASKS / 'hopper'}", f"-I{TASKS / 'common'}",
           f"-I{ROOT / 'superinfer/mpk/adapters/mirage/runtime/include/mirage/persistent_kernel'}", str(HARNESS), "-o",
           str(out)]
    if shutil.which("g++-14"):  # nvcc 12.8 rejects gcc 15
        cmd[1:1] = ["-ccbin", "g++-14"]
    subprocess.run(cmd, check=True, capture_output=True)
    return ctypes.CDLL(str(out))


def _p(t) -> ctypes.c_void_p:
    return ctypes.c_void_p(t.data_ptr())


@pytest.mark.parametrize("threads", [32, 128])
def test_eight_ranks_candidates_survive_a_bf16_sum_exactly(lib, threads):
    import torch

    gen = torch.Generator().manual_seed(7)
    logits = torch.randn((BATCH, WORLD * VOCAB), generator=gen).bfloat16()
    logits[1, 3 * VOCAB + 5] = logits[1, 6 * VOCAB + 9] = logits[1].max() + 1  # a tie across ranks 3 and 6
    logits[0, 2 * VOCAB] = -0.0  # a signed zero among the candidates
    chunk = VOCAB // TASKS_PER_RANK
    slots_total = torch.zeros((BATCH, WORLD * TASKS_PER_RANK * 8), dtype=torch.bfloat16).cuda()
    want_value, want_index = [], []
    for r in range(WORLD):  # argmax_partial on rank r: per task, the max over its chunk of the rank's rows
        part = logits[:, r * VOCAB:(r + 1) * VOCAB].reshape(BATCH, TASKS_PER_RANK, chunk).float()
        value, local = part.max(dim=-1)
        local = local + torch.arange(TASKS_PER_RANK) * chunk  # rank-local index, as argmax_partial_sm100 writes it
        value = value.bfloat16()
        slots = torch.full_like(slots_total, float("nan"))  # pack writes every lane
        assert lib.launch_pack(r, _p(value.cuda()), _p(local.cuda()), _p(slots), threads) == 0
        assert not slots.isnan().any()
        slots_total = slots_total + slots  # bf16 + bf16, the NVLS sum's arithmetic
        want_value.append(value)
        want_index.append(local + r * VOCAB)
    value = torch.empty((BATCH, WORLD * TASKS_PER_RANK), dtype=torch.bfloat16).cuda()
    index = torch.empty((BATCH, WORLD * TASKS_PER_RANK), dtype=torch.int64).cuda()
    assert lib.launch_unpack(_p(slots_total), _p(value), _p(index), threads) == 0
    want_value, want_index = torch.cat(want_value, dim=1), torch.cat(want_index, dim=1)
    assert torch.equal(value.cpu().view(torch.int16), want_value.view(torch.int16))  # bit for bit, -0 included
    assert torch.equal(index.cpu(), want_index)
    # argmax_reduce: the first maximal candidate, so the lowest rank, then the lowest index
    best = index.cpu().gather(1, value.cpu().float().argmax(dim=1, keepdim=True))[:, 0]
    assert best.tolist() == logits.float().argmax(dim=1).tolist()
    assert best[1] == 3 * VOCAB + 5
