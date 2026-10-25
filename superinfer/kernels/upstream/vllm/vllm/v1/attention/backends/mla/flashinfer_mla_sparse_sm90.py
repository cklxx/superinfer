# Copied from vllm-project/vllm@4e591657157a021cab997f911d67f50c0d18a71e (Apache-2.0) and adapted; see NOTICE
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer sparse MLA backend for SM90 (Hopper) NoPE models.

Wraps FlashInfer's ``BatchMLAPagedAttentionWrapper`` (FA2/FA3 paths), which
as of FlashInfer 0.6.18 supports ``head_dim_kpe=0`` (GLM-5.3-Flash NoPE MLA)
and FP8 E4M3 KV caches on SM90 with in-kernel dequantization: the FP8 cache
is read directly (half the bf16 HBM traffic) and converted to BF16 in shared
memory, while queries stay BF16 (no query quantization).

Sparsity rides the same trick the FA-based sparse backend uses: with
``page_size=1`` the per-token top-k slot indices ARE the page table, so each
query token becomes one varlen batch row whose ``kv_indices`` slice is its
top-k row and whose ``kv_len`` is its valid count. Causality is already
encoded by the indexer's selection, so ``causal=False``.

CUDA-graph handling: ``plan()`` copies its inputs to host unconditionally,
so it must stay outside graph capture. The state owns a wrapper, reserved
capture-stable device buffers, and the plan parameters. The wrapper bakes
the per-row ``kv_len`` into its int schedule at plan() time — ``run()``
never reads the device-side buffer. Per-step content (top-k slots) is
written into the reserved buffers by ``pack_indices``, and captured runs
read the refreshed plan buffers on replay.

superinfer adaptation: the vLLM backend, metadata builder and impl classes
(and every ``vllm`` import) are dropped; ``_SM90State`` and the pack kernel
are kept. Plans use exact host lengths, so the upper-bound plan and its
device-side ``kv_end`` clamp (vLLM's async-scheduling workaround for
flashinfer#5559) are dropped too. The plan uses FlashInfer 0.7's canonical
``MLAPlanMetadata`` form and asks for the base-e LSE, which ``run`` returns
so the caller can fold an attention sink (FA3 takes none).
"""

import torch
import triton
import triton.language as tl

_WORKSPACE_BYTES = 128 * 1024 * 1024


@triton.jit
def _pack_topk_indices(
    slots,
    indptr,
    indices,
    WIDTH: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    start = tl.load(indptr + row)
    end = tl.load(indptr + row + 1)
    mask = (cols < end - start) & (cols < WIDTH)
    values = tl.load(slots + row * WIDTH + cols, mask=mask, other=0)
    first_slot = tl.load(slots + row * WIDTH)
    tl.store(
        indices + start + cols,
        tl.where(values >= 0, values, tl.maximum(first_slot, 0)),
        mask=mask,
    )


class _SM90State:
    """Wrapper, capture-stable buffers, and plan parameters.

    One instance serves every MLA layer of a batch shape because the plan
    depends only on the batch shape, not the layer.
    """

    def __init__(
        self,
        device: torch.device,
        num_heads: int,
        kv_dtype: torch.dtype,
        max_tokens: int,
        topk_width: int,
        kv_lora_rank: int,
        qk_rope_head_dim: int,
        sm_scale: float,
    ) -> None:
        from flashinfer.mla import BatchMLAPagedAttentionWrapper

        self.workspace = torch.empty(_WORKSPACE_BYTES, dtype=torch.uint8, device=device)
        self.device = device
        self.num_heads = num_heads
        self.kv_dtype = kv_dtype
        self.max_tokens = max_tokens
        self.topk_width = topk_width
        self.kv_lora_rank = kv_lora_rank
        self.qk_rope_head_dim = qk_rope_head_dim
        self.sm_scale = sm_scale
        # User-reserved buffers: with use_cuda_graph=True plan() refreshes
        # these in place, so run()'s captured kernels always read them.
        self.kv_indices = torch.zeros(
            max_tokens * topk_width, dtype=torch.int32, device=device
        )
        self.kv_len_arr = torch.full(
            (max_tokens,), topk_width, dtype=torch.int32, device=device
        )
        self.kv_indptr = torch.zeros(max_tokens + 1, dtype=torch.int32, device=device)
        self.wrapper = BatchMLAPagedAttentionWrapper(
            self.workspace,
            qo_indptr=torch.zeros(max_tokens + 1, dtype=torch.int32, device=device),
            kv_indptr=self.kv_indptr,
            kv_indices=self.kv_indices,
            kv_len_arr=self.kv_len_arr,
            use_cuda_graph=True,
            backend="fa3",
        )
        self._arange_cpu = torch.arange(self.max_tokens + 1, dtype=torch.int32)
        self._qo_cpu = torch.empty(self.max_tokens + 1, dtype=torch.int32)
        self._kv_cpu = torch.empty(self.max_tokens + 1, dtype=torch.int32)
        self._lens_cpu = torch.full(
            (self.max_tokens,), self.topk_width, dtype=torch.int32
        )

    def plan(self, num_tokens: int, kv_lens: torch.Tensor) -> None:
        """Plan exact per-row KV lengths (CPU int32, ``[num_tokens]``).

        Must run outside CUDA graph capture: the in-place refreshed
        plan_info/indptr buffers are what captured runs read.
        """
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "FlashInferMLASparseSM90 plan() called inside CUDA graph "
                "capture; lengths must be planned host-side before capture."
            )
        from flashinfer.mla import MLAPlanMetadata

        # CPU staging buffers are filled in place. Passing CPU tensors lets
        # the wrapper's internal .to("cpu") no-op; its reserved-buffer
        # copy_ then performs the single H2D transfer per tensor.
        # use_cuda_graph=True makes the wrapper copy qo/kv indptr into its
        # fixed (max_tokens+1)-sized buffers with exact-size copy_, so the
        # indptr must always be full-size. Rows past num_tokens are padded
        # empty (qo_indptr flat at num_tokens) — zero-query rows read no q
        # and schedule no work. FlashInfer 0.7 requires packed CSR offsets
        # matching the exact lengths, including zero-length padded rows.
        torch.clamp(self._arange_cpu, max=num_tokens, out=self._qo_cpu)
        self._lens_cpu.zero_()
        self._lens_cpu[:num_tokens] = kv_lens.to(torch.int32)
        self._kv_cpu[0] = 0
        torch.cumsum(self._lens_cpu, dim=0, out=self._kv_cpu[1:])
        # Only the live prefix of kv_indices: the wrapper snapshots and
        # copies whatever is passed.
        num_indices = max(int(self._kv_cpu[-1]), 1)
        self.wrapper.plan(
            metadata=MLAPlanMetadata.csr(
                qo_indptr=self._qo_cpu,
                kv_indptr=self._kv_cpu,
                kv_indices=self.kv_indices[:num_indices],
                kv_len_arr=self._lens_cpu,
            ),
            num_heads=self.num_heads,
            head_dim_ckv=self.kv_lora_rank,
            head_dim_kpe=self.qk_rope_head_dim,  # 0 (NoPE) or 64 (rope MLA)
            page_size=1,  # top-k slots are the page table
            causal=False,  # encoded by the indexer's selection
            sm_scale=self.sm_scale,
            q_data_type=torch.bfloat16,
            kv_data_type=self.kv_dtype,
            query_layout="split",
            kv_cache_layout="split",
            lse_mode="basee",
        )

    def pack_indices(self, topk_slots: torch.Tensor) -> None:
        """Write each row's valid prefix (valid entries first, -1 past them) at the planned offsets."""
        num_tokens, width = topk_slots.shape
        _pack_topk_indices[(num_tokens, triton.cdiv(width, 256))](
            topk_slots, self.kv_indptr, self.kv_indices, width, 256
        )

    def run(
        self, q_nope: torch.Tensor, q_pe: torch.Tensor, ckv: torch.Tensor, kpe: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(output, base-e LSE) of the planned rows; pages are ``[slots, 1, dim]``."""
        return self.wrapper.run(
            query=(q_nope, q_pe),
            kv_cache=(ckv, kpe),
            return_lse=True,
            return_lse_base_on_e=True,
        )
