"""fp32 torch reference of the candidate MQA logits (`candidate_index` / paged `decode_index`).

    logits[q, c * B + j] = sum_h w[q, h] * relu(q[q, h] . (k[t] * sf[t])),  t = blocks[q, c] * B + j
`t` is sequence-local: column valid iff 0 <= t < ends[q] - starts[q]. Without a block table the
key is row `starts[q] + t` of the gathered key sequence; with one it is page
`block_table[q, t // page_size]`, row `t % page_size`. Invalid columns are -inf. Everything is
dequantized to fp32 before the products, so the only freedom left is reduction order.
`engine_candidate_mqa_logits` returns the engine's own `torch_candidate_mqa_logits`, executed from
the source of `index_attn.py` without importing that module (it imports deep_gemm and deep_select),
so tests and microbenches can also compare against exactly what the SM90 fallback runs.
`numpy_paged_mqa_logits` is the same math on the paged decode branch in float64 numpy, from inputs already
dequantized to float arrays; it is the reference the `decode_index` acceptance (max abs error, top-k overlap)
is measured against.
"""
from __future__ import annotations
import ast
from pathlib import Path
INDEX_ATTN = Path(__file__).resolve().parents[3] / "deepinfer/model_executor/models/v4_modules/index_attn.py"
_ENGINE_NAMES = ("candidate_token_indices", "torch_candidate_mqa_logits", "_torch_candidate_mqa_chunk")
def reference_candidate_mqa_logits(q, kv, weights, blocks, block_size, starts, ends, *, block_table=None):
    import torch
    keys, sf = kv
    if keys.element_size() == 1:  # advanced indexing of fp8 tensors is not implemented on every build
        keys = keys.view(torch.uint8)
    dtype = kv[0].dtype
    offsets = torch.arange(block_size, device=blocks.device)
    local = (blocks.long()[..., None] * block_size + offsets).flatten(1)
    valid = (local >= 0) & (local < (ends - starts).long()[:, None])
    out = torch.full(local.shape, -torch.inf, dtype=torch.float32, device=q.device)
    for row in range(q.shape[0]):
        t = local[row].clamp(min=0)
        if block_table is None:
            phys = (t + int(starts[row])).clamp(max=keys.shape[0] - 1)
            k = keys[phys].view(dtype).float() * sf.reshape(-1)[phys].float()[:, None]
        else:
            page_size = keys.shape[1]
            t = t.clamp(max=block_table.shape[1] * page_size - 1)
            pages = block_table[row, t // page_size].long().clamp(0, keys.shape[0] - 1)
            k = keys[pages, t % page_size].view(dtype).float().reshape(t.shape[0], -1)
            k = k * sf[pages, t % page_size].float().reshape(-1, 1)
        scores = (q[row].float() @ k.T).relu() * weights[row].float()[:, None]
        out[row] = torch.where(valid[row], scores.sum(0), -torch.inf)
    return out
def numpy_paged_mqa_logits(q, data, sf, weights, blocks, block_size, starts, ends, block_table):
    """float64 numpy logits `[tokens, blocks.shape[1] * block_size]`, -inf on invalid columns.
    q `[T, H, D]`, data `[pages, page, D]`, sf `[pages, page]`, weights `[T, H]` (float arrays); blocks,
    starts, ends, block_table integer arrays.
    """
    import numpy as np
    page_size = data.shape[1]
    local = (blocks.astype(np.int64)[..., None] * block_size + np.arange(block_size)).reshape(blocks.shape[0], -1)
    valid = (blocks.repeat(block_size, axis=1) >= 0) & (local < (ends - starts).astype(np.int64)[:, None])
    out = np.full(local.shape, -np.inf)
    for row in range(local.shape[0]):
        t = local[row][valid[row]]
        pages = block_table[row, t // page_size].astype(np.int64)
        k = data[pages, t % page_size].astype(np.float64) * sf[pages, t % page_size].astype(np.float64)[:, None]
        scores = np.maximum(q[row].astype(np.float64) @ k.T, 0.0) * weights[row].astype(np.float64)[:, None]
        out[row, valid[row]] = scores.sum(0)
def engine_candidate_mqa_logits():
    tree = ast.parse(INDEX_ATTN.read_text())
    nodes = [node for node in tree.body if getattr(node, "name", None) in _ENGINE_NAMES]
    assert len(nodes) == len(_ENGINE_NAMES), f"{INDEX_ATTN}: expected {_ENGINE_NAMES}"
    module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *nodes], type_ignores=[])
    namespace = {"torch": torch, "__name__": "index_attn_reference"}
    exec(compile(ast.fix_missing_locations(module), str(INDEX_ATTN), "exec"), namespace)
    return namespace["torch_candidate_mqa_logits"]
"""fp32 torch and float64 numpy references of the candidate MQA logits (`candidate_index` / paged `decode_index`).
so tests and microbenches can also compare against exactly what the SM90 fallback runs;
`engine_function` loads the other candidate helpers of that file the same way.
import functools
_ENGINE_NAMES = (
    "_align_mqa_weights",
    "candidate_token_indices",
    "torch_candidate_mqa_logits",
    "_torch_candidate_mqa_chunk",
    "gather_candidate_logits",
)
def numpy_candidate_mqa_logits(q, keys, sf, weights, blocks, block_size, starts, ends, *, block_table=None):
    """The same formula in float64 numpy, independent of torch: q [T, H, D], keys [N, D] (or
    [pages, page_size, D] with `block_table`) and sf [N] (or [pages, page_size]) already dequantized
    to float arrays, weights [T, H], integer blocks [T, C], starts and ends [T]. Returns float32 [T, C * B]."""
    q, keys, weights = (np.asarray(x, dtype=np.float64) for x in (q, keys, weights))
    sf = np.asarray(sf, dtype=np.float64)
    blocks, starts, ends = (np.asarray(x, dtype=np.int64) for x in (blocks, starts, ends))
    local = (blocks[..., None] * block_size + np.arange(block_size)).reshape(blocks.shape[0], -1)
    valid = (local >= 0) & (local < (ends - starts)[:, None])
    t = np.where(valid, local, 0)
    if block_table is None:
        phys = t + starts[:, None]
        k = keys.reshape(-1, keys.shape[-1])[phys] * sf.reshape(-1)[phys][..., None]
    else:
        page_size = keys.shape[1]
        pages = np.asarray(block_table, dtype=np.int64)[np.arange(t.shape[0])[:, None], t // page_size]
        k = keys[pages, t % page_size] * sf.reshape(keys.shape[:2])[pages, t % page_size][..., None]
    scores = np.maximum(np.einsum("qhd,qtd->qht", q, k), 0.0)
    out = (scores * weights[..., None]).sum(axis=1)
    return np.where(valid, out, -np.inf).astype(np.float32)
    return engine_function("torch_candidate_mqa_logits")
@functools.cache
def _engine_namespace() -> dict:
    return namespace
def engine_function(name: str):
    """One of `_ENGINE_NAMES` from index_attn.py, executed without importing that module."""
    assert name in _ENGINE_NAMES, name
    return _engine_namespace()[name]
