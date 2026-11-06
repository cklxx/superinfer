# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark's Markov bias ``markov_embed @ head.T`` as a memset-free GEMV.

The fused Markov sampler runs the bias of each draft position as a cuBLAS
GEMM (``[rows, r]`` by the ``[vocab, r]`` head, 66 MB of BF16 for
DeepSeek-V4.1). The GEMM itself streams at the HBM rate, but the cuBLASLt
kernel chosen on SM90 needs a zeroed workspace semaphore, so CUDA graph
capture records a memset node before every call, and that node costs about
3 us of idle on each side of it.

Here each program owns ``BLOCK_V`` head rows: it loads them once (``BLOCK_V
* r * 2`` bytes), multiplies them with the zero-padded ``[16, r]`` embedding on
the tensor cores and stores the BF16 bias. The grid splits the vocabulary
into thousands of programs, several resident per SM, so many weight bytes
are in flight. Accumulation is FP32, but its order is not cuBLAS's, so a bias
element can differ from the GEMM's in its last BF16 bit.
"""

import torch

from vllm.triton_utils import tl, triton

MAX_ROWS = 16


@triton.jit
def _markov_bias_gemv_kernel(
    embed_ptr,
    embed_stride,
    head_ptr,
    out_ptr,
    out_stride,
    rows,
    vocab,
    RANK: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    v = tl.program_id(0) * BLOCK_V + tl.arange(0, BLOCK_V)
    r = tl.arange(0, RANK)
    b = tl.arange(0, BLOCK_B)
    head = tl.load(
        head_ptr + v[:, None] * RANK + r[None, :],
        mask=v[:, None] < vocab,
        other=0.0,
        eviction_policy="evict_first",
    )
    embed = tl.load(
        embed_ptr + b[:, None] * embed_stride + r[None, :],
        mask=b[:, None] < rows,
        other=0.0,
    )
    acc = tl.dot(embed, tl.trans(head))
    tl.store(
        out_ptr + b[:, None] * out_stride + v[None, :],
        acc.to(out_ptr.dtype.element_ty),
        mask=(b[:, None] < rows) & (v[None, :] < vocab),
    )


def markov_bias_gemv(
    embed: torch.Tensor,
    head: torch.Tensor,
    block_v: int = 64,
    num_warps: int = 4,
) -> torch.Tensor:
    """``embed @ head.T``: BF16 ``[rows, r]`` by a contiguous ``[vocab, r]``
    head (``rows`` <= ``MAX_ROWS``, ``r`` a power of two) -> ``[rows, vocab]``."""
    rows, rank = embed.shape
    vocab = head.shape[0]
    assert rows <= MAX_ROWS and head.shape[1] == rank and head.is_contiguous()
    assert embed.stride(1) == 1 and rank == triton.next_power_of_2(rank)
    out = torch.empty(rows, vocab, dtype=head.dtype, device=head.device)
    _markov_bias_gemv_kernel[(triton.cdiv(vocab, block_v),)](
        embed,
        embed.stride(0),
        head,
        out,
        out.stride(0),
        rows,
        vocab,
        RANK=rank,
        BLOCK_V=block_v,
        BLOCK_B=MAX_ROWS,
        num_warps=num_warps,
    )
    return out
