"""V4.1 sparse MQA attention on SM90: one entry point over two copied public implementations.

`sparse_attention(query, kv, indices, scale, sink, lengths, impl=...)` returns `(output, lse)` with the
semantics of `deepinfer...attention_backend.torch_sparse_prefill`: query row i attends the live entries of
`indices[i]` (in `[0, kv.shape[0])` and, with `lengths`, in the first `lengths[i]` columns), LSE is base e and
`-inf` for a row with no live entry (whose output is 0), and the sink scales the output by
`sigmoid(lse - sink)` without entering the LSE.

- `flashinfer` (the `flashinfer_mla_sparse_sm90` kernel the resolver ships on SM90): FlashInfer FA3 batch MLA
  as NoPE page_size=1 MLA, through vLLM's `_SM90State` (`upstream/vllm`, kernel source pinned in
  `upstream/flashinfer`). FA3 takes no sink, so it is folded from the LSE.
- `flashmla`: FlashMLA's SM90 sparse prefill (`upstream/flashmla`), JIT-built from the copy; 64 or 128 query
  heads (others are zero-padded to the next), d_qk 512 or 576, d_v 512, native sink and lengths.

Either raises `AttentionKernelUnavailable` naming the missing module when its build is absent. `reference`
holds the numpy reference both are tested against; `python -m superinfer.kernels.attention` prints the shape
list the microbench measures. Imports without torch.
"""

from __future__ import annotations

import importlib
from typing import Any

Tensor = Any  # torch.Tensor

IMPLEMENTATIONS = ("flashinfer", "flashmla")
SHIPPED = "flashinfer"  # deepinfer/kernels.toml: attention -> flashinfer_mla_sparse_sm90 on sm90
_VLLM_STATE = "superinfer.kernels.upstream.vllm.vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm90"
_FLASHMLA = "superinfer.kernels.upstream.flashmla.flash_mla.flash_mla_interface"
_states: dict[tuple, Any] = {}


class AttentionKernelUnavailable(ImportError):
    """The requested attention implementation is not built in this process."""


def _flashinfer_state_module():
    try:
        importlib.import_module("flashinfer.mla")
        return importlib.import_module(_VLLM_STATE)
    except Exception as error:  # a missing package and a broken CUDA extension both mean "not built"
        raise AttentionKernelUnavailable(
            f"attention impl 'flashinfer' needs flashinfer.mla (flashinfer-python 0.7.2.post1) and triton: {error}"
        ) from error


def _flashmla_extension():
    try:
        interface = importlib.import_module(_FLASHMLA)
        interface.load_cuda()
        return interface
    except Exception as error:
        raise AttentionKernelUnavailable(
            f"attention impl 'flashmla' needs the FlashMLA SM90 extension (superinfer_flash_mla_sm90): {error}"
        ) from error


def available(impl: str) -> bool:
    try:
        (_flashinfer_state_module if impl == "flashinfer" else _flashmla_extension)()
    except AttentionKernelUnavailable:
        return False
    return True


def _live(indices: Tensor, num_kv: int, lengths: Tensor | None) -> Tensor:
    import torch

    valid = (indices >= 0) & (indices < num_kv)
    if lengths is not None:
        valid &= torch.arange(indices.shape[1], device=indices.device)[None, :] < lengths[:, None]
    return valid


def _flashinfer(
    query: Tensor, kv: Tensor, indices: Tensor, scale: float, sink: Tensor | None, lengths: Tensor | None
) -> tuple[Tensor, Tensor]:
    import torch

    state_module = _flashinfer_state_module()
    rows, heads, dim = query.shape
    valid = _live(indices, kv.shape[0], lengths)
    # The pack kernel takes each row's live entries as a prefix, -1 past it.
    order = torch.sort((~valid).to(torch.int8), dim=1, stable=True).indices
    slots = torch.where(valid, indices, -1).gather(1, order).to(torch.int32).contiguous()
    kv_lens = valid.sum(dim=1, dtype=torch.int32).cpu()
    key = (query.device, heads, dim, kv.dtype, indices.shape[1], scale)
    state = _states.get(key)
    if state is None or state.max_tokens < rows:
        state = _states[key] = state_module._SM90State(
            query.device, heads, kv.dtype, max(rows, 1), indices.shape[1], dim, 0, scale
        )
    state.plan(rows, kv_lens)
    state.pack_indices(slots)
    output, lse = state.run(query, query[..., :0], kv, kv[..., :0])
    empty = (kv_lens == 0).to(query.device)[:, None]
    lse = lse.masked_fill(empty, -torch.inf)
    output = output.masked_fill(empty[..., None], 0)
    if sink is not None:
        output = (output.float() * torch.sigmoid(lse - sink.float()[None, :])[..., None]).to(query.dtype)
    return output, lse


def _flashmla(
    query: Tensor, kv: Tensor, indices: Tensor, scale: float, sink: Tensor | None, lengths: Tensor | None
) -> tuple[Tensor, Tensor]:
    import torch

    interface = _flashmla_extension()
    heads = query.shape[1]
    padded = 64 if heads <= 64 else 128
    if heads > 128:
        raise ValueError(f"FlashMLA SM90 sparse prefill takes at most 128 query heads, got {heads}")
    if padded != heads:
        query = torch.cat([query, query.new_zeros(query.shape[0], padded - heads, query.shape[2])], dim=1)
        if sink is not None:
            sink = torch.cat([sink, sink.new_full((padded - heads,), -torch.inf)])
    output, _max_logits, lse = interface.flash_mla_sparse_fwd(
        query, kv, indices.to(torch.int32).unsqueeze(1), scale, d_v=512,
        attn_sink=None if sink is None else sink.float().contiguous(),
        topk_length=None if lengths is None else lengths.to(torch.int32).contiguous(),
    )
    output, lse = output[:, :heads], lse[:, :heads]
    empty = ~_live(indices, kv.shape[0], lengths).any(dim=1)[:, None]
    return output.masked_fill(empty[..., None], 0), lse.masked_fill(empty, -torch.inf)


def sparse_attention(
    query: Tensor,
    kv: Tensor,
    indices: Tensor,
    scale: float,
    sink: Tensor | None = None,
    lengths: Tensor | None = None,
    *,
    impl: str = SHIPPED,
) -> tuple[Tensor, Tensor]:
    """query `[rows, heads, 512]` bf16, kv `[slots, 1, 512]` bf16, indices `[rows, topk]` int, sink `[heads]` fp32,
    lengths `[rows]` int -> output `[rows, heads, 512]` bf16, lse `[rows, heads]` fp32."""
    if impl not in IMPLEMENTATIONS:
        raise ValueError(f"unknown attention impl {impl!r}; choose from {IMPLEMENTATIONS}")
    run = _flashinfer if impl == "flashinfer" else _flashmla
    return run(query, kv, indices, scale, sink, lengths)
