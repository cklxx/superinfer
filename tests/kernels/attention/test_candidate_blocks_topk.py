# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode ``select_candidate_blocks`` with top_k_per_row_decode picks blocks
of the same scores as torch.topk on the block scores. Indices may differ
among equal scores."""

import pytest
import torch

from vllm.model_executor.kernels.attention.dsa import candidate_blocks
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA op")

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


def _check(logits, ends, topk, monkeypatch):
    monkeypatch.setattr(candidate_blocks, "_DECODE_TOPK", True)
    got = torch.full((logits.shape[0], topk), -2, dtype=torch.int32, device="cuda")
    candidate_blocks.select_candidate_blocks(logits, None, ends, topk, BLOCK_SIZE, got)
    scores = _block_scores(logits, ends)
    ref = scores.topk(min(topk, scores.shape[1]), dim=-1).values
    for row in range(logits.shape[0]):
        g = got[row][got[row] != -1].long()
        assert ((g >= 0) & (g < scores.shape[1])).all()
        assert g.unique().numel() == g.numel()
        r = ref[row][ref[row] != -float("inf")]
        torch.testing.assert_close(
            scores[row, g].sort().values, r.sort().values, rtol=0, atol=0
        )


@pytest.mark.parametrize("topk", [512, 2048])
@pytest.mark.parametrize("ties", [False, True])
def test_decode_topk_matches_torch_topk(topk, ties, monkeypatch):
    torch.manual_seed(0)
    # 6 decode rows of 19,501 blocks, short rows padded with -1.
    width = 19_501 * BLOCK_SIZE - 3
    logits = torch.randn(6, width, device="cuda")
    if ties:
        logits = logits.mul(4).round()
    ends = torch.tensor(
        [width, width - 100, 155_000, 4_001, 1_000, 9], device="cuda"
    ).int()
    _check(logits, ends, topk, monkeypatch)


def test_decode_topk_serving_width_heavy_ties(monkeypatch):
    """Serving shape: logits as wide as max_model_len (131,072 blocks) with
    16K valid blocks per row, all of equal score. cooperative_topk left
    output slots unwritten here (over 1024 ties per CTA)."""
    width = 131_072 * BLOCK_SIZE
    logits = torch.zeros(6, width, device="cuda")
    ends = torch.tensor([131_072, 128_566, 131_072, 70_000, 16_400, 9], device="cuda")
    _check(logits, ends.int(), 2048, monkeypatch)
