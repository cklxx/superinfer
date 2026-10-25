"""fp32 torch reference of the candidate MQA logits (`candidate_index` / paged `decode_index`).

    logits[q, c * B + j] = sum_h w[q, h] * relu(q[q, h] . (k[t] * sf[t])),  t = blocks[q, c] * B + j

`t` is sequence-local: column valid iff 0 <= t < ends[q] - starts[q]. Without a block table the
key is row `starts[q] + t` of the gathered key sequence; with one it is page
`block_table[q, t // page_size]`, row `t % page_size`. Invalid columns are -inf. Everything is
dequantized to fp32 before the products, so the only freedom left is reduction order.
"""

from __future__ import annotations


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
