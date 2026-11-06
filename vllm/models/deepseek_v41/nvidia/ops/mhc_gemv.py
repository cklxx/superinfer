# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A light split-K GEMV for the mHC coefficients on the side stream.

Same contract as DeepGEMM's ``tf32_hc_prenorm_gemm``: ``out[s] = x[:, K_s] @
fn[:, K_s].T`` and ``sqrsum[s] = (x[:, K_s] ** 2).sum(-1)`` per K split ``s``, in
FP32 (not TF32). Its CTAs use a small smem tile, so they share SMs with the
attention chain instead of holding whole SMs.
"""

from collections.abc import Callable

import torch

from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["M", "K", "k_per_split"])
def _hc_prenorm_gemv_kernel(
    x_ptr,
    fn_ptr,
    out_ptr,
    sqr_ptr,
    M,
    N: tl.constexpr,
    K,
    k_per_split,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    split = tl.program_id(0)
    m_block = tl.program_id(1)
    rows = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)
    k_start = split * k_per_split
    k_end = tl.minimum(k_start + k_per_split, K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    sqr = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for k0 in range(k_start, k_end, BLOCK_K):
        ks = k0 + tl.arange(0, BLOCK_K)
        k_ok = ks < k_end
        x = tl.load(
            x_ptr + rows[:, None] * K + ks[None, :],
            mask=(rows[:, None] < M) & k_ok[None, :],
            other=0.0,
        ).to(tl.float32)
        w = tl.load(
            fn_ptr + cols[None, :] * K + ks[:, None],
            mask=(cols[None, :] < N) & k_ok[:, None],
            other=0.0,
        )
        acc = tl.dot(x, w, acc, input_precision="ieee")
        sqr += tl.sum(x * x, axis=1)
    out = out_ptr + split * M * N + rows[:, None] * N + cols[None, :]
    tl.store(out, acc, mask=(rows[:, None] < M) & (cols[None, :] < N))
    tl.store(sqr_ptr + split * M + rows, sqr, mask=rows < M)


def hc_prenorm_gemv(
    x: torch.Tensor,
    fn: torch.Tensor,
    out: torch.Tensor,
    sqrsum: torch.Tensor,
    num_split: int,
) -> None:
    """``x`` [M, K] BF16, ``fn`` [N, K] FP32, ``out`` [num_split, M, N] and
    ``sqrsum`` [num_split, M] FP32, all contiguous."""
    m, k = x.shape
    n = fn.shape[0]
    assert fn.shape[1] == k and n <= 32
    assert out.shape == (num_split, m, n) and sqrsum.shape == (num_split, m)
    block_k = 128
    k_per_split = triton.cdiv(triton.cdiv(k, num_split), block_k) * block_k
    grid = (num_split, triton.cdiv(m, 16))
    _hc_prenorm_gemv_kernel[grid](
        x,
        fn,
        out,
        sqrsum,
        m,
        n,
        k,
        k_per_split,
        BLOCK_M=16,
        BLOCK_N=32,
        BLOCK_K=block_k,
        num_warps=4,
        num_stages=2,
    )


def warm_up_hc_prenorm_gemv(
    fn: torch.Tensor, rows: list[int], splits: Callable[[int, int], int]
) -> None:
    """Compile and load the GEMV for ``fn`` at every row count outside a CUDA
    graph capture."""
    k = fn.shape[1]
    for m in rows:
        num_split = splits(k, m)
        x = torch.zeros(m, k, dtype=torch.bfloat16, device=fn.device)
        out = torch.empty(num_split, m, fn.shape[0], device=fn.device)
        sqrsum = torch.empty(num_split, m, device=fn.device)
        hc_prenorm_gemv(x, fn, out, sqrsum, num_split)
