# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""``select_candidate_blocks`` with cooperative_topk picks blocks of the same
scores as torch.topk. Indices may differ among equal scores."""

import pytest
import torch

from vllm.model_executor.kernels.attention.dsa import candidate_blocks
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.has_device_capability(90)
    or current_platform.is_device_capability_family(120),
    reason="cooperative_topk requires SM90+ (not SM12x)",
)

BLOCK_SIZE = 8


def _block_scores(logits, ends):
    rows, width = logits.shape
    nblocks = -(-width // BLOCK_SIZE)
    cols = torch.arange(width, device=logits.device)
    masked = logits.masked_fill(cols[None] >= ends[:, None], -float("inf"))
    padded = torch.full(
        (rows, nblocks * BLOCK_SIZE), -float("inf"), device=logits.device
    )
    padded[:, :width] = masked
    scores = padded.view(rows, nblocks, BLOCK_SIZE).amax(-1)
    newest = ((ends - 1) // BLOCK_SIZE).long()
    scores[torch.arange(rows), newest] = float("inf")
    return scores


def _select(logits, ends, topk, cooperative, monkeypatch):
    monkeypatch.setattr(candidate_blocks, "_COOPERATIVE", cooperative)
    assert candidate_blocks._cooperative_rows(logits.shape[0], topk) == cooperative
    out = torch.empty((logits.shape[0], topk), dtype=torch.int32, device="cuda")
    candidate_blocks.select_candidate_blocks(logits, None, ends, topk, BLOCK_SIZE, out)
    return out


@pytest.mark.parametrize("topk", [512, 2048])
@pytest.mark.parametrize("ties", [False, True])
def test_cooperative_matches_torch_topk(topk, ties, monkeypatch, workspace_init):
    torch.manual_seed(0)
    # 6 decode rows; 19,501 blocks keeps the score stride off a multiple of 4.
    width = 19_501 * BLOCK_SIZE - 3
    logits = torch.randn(6, width, device="cuda")
    if ties:
        logits = logits.mul(4).round()
    ends = torch.tensor(
        [width, width - 100, 155_000, 4_001, 1_000, 9], device="cuda"
    ).int()

    ref = _select(logits, ends, topk, False, monkeypatch)
    got = _select(logits, ends, topk, True, monkeypatch)

    scores = _block_scores(logits, ends)
    for row in range(logits.shape[0]):
        r = ref[row][ref[row] >= 0].long()
        g = got[row][got[row] >= 0].long()
        assert g.max() < scores.shape[1] and g.unique().numel() == g.numel()
        torch.testing.assert_close(
            scores[row, g].sort().values,
            scores[row, r].sort().values,
            rtol=0,
            atol=0,
        )
