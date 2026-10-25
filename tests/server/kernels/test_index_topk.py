"""`index_topk` (`triton_topk_remap`): the shipped entry point against the numpy reference, exact ids on every row.

Device only: runs with SUPERINFER_RUN_GPU=1 and CUDA; the command is in docs/kernel-matrix-v41.md.
"""

from __future__ import annotations

import os

import pytest

from superinfer.kernels.fused.reference import topk_remap_np


def _device_present() -> bool:
    if os.environ.get("SUPERINFER_RUN_GPU") != "1":
        return False
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(not _device_present(), reason="needs a device: set SUPERINFER_RUN_GPU=1 with CUDA")]

PAGE = 64
K = 512  # V4.1 index_topk
# (rows, width, ends): register (<= 8192, <= 16384), streaming and cluster (> 32768) row lengths; 33 rows pass the
# 30 persistent clusters of SM90, so the plan routes rows; a wide row of short ends is the deepinfer p_sum layout.
CASES = [
    (4, 2048, [2048, 1536, K, 0]),
    (8, 8192, [8192, 8191, 6000, K + 1, K - 1, 1, 0, 4096]),
    (3, 16384, [16384, 12000, 9000]),
    (33, 65536, [65536 - 37 * i for i in range(33)]),
    (2, 131072, [131072, 100000]),
    (5, 262144, [8192, 300, 20000, 262144, 0]),
]


@pytest.mark.parametrize("impl,remap", [("sglang_v2", True), ("sglang_v2", False), ("sglang_v1", True)])
def test_index_topk_matches_numpy_reference(impl, remap):
    import numpy as np
    import torch

    from superinfer.kernels.fused.topk import topk_remap

    gen = torch.Generator(device="cpu").manual_seed(0)
    for rows, width, ends in CASES:
        n = rows * width
        scores = ((torch.randperm(n, generator=gen).float() - n / 2) / n).view(rows, width)  # distinct, both signs
        blocks = width // PAGE
        tables = torch.stack([torch.randperm(4 * blocks, generator=gen)[:blocks] for _ in range(rows)]).int()
        ends_t = torch.tensor(ends, dtype=torch.int32)
        out = topk_remap(scores.cuda(), K, ends_t.cuda(), tables.cuda() if remap else None, PAGE if remap else 0, impl=impl)
        ref = topk_remap_np(scores.numpy(), K, ends_t.numpy(), tables.numpy() if remap else None, PAGE)
        got = np.sort(out.cpu().numpy(), axis=1)
        bad = [row for row in range(rows) if not np.array_equal(got[row], np.sort(ref[row]))]
        assert not bad, f"{impl} remap={remap} rows={rows} width={width}: rows {bad} differ"
