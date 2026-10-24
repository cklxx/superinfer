"""attention: paged sparse MLA prefill and decode through `attention_backend`, against dense masked fp32."""

from __future__ import annotations

import pytest

from ._fixture import load_file, no_runner

pytestmark = pytest.mark.numerics

HEADS, DIM, PAGE, TOPK = 16, 512, 64, 96


def dense_masked_attention(torch, q, kv, selected, valid, scale, sink):
    """fp32 attention of q [H, D] over kv [T, D] restricted to kv[selected[valid]], with a zero-value sink."""
    mask = torch.ones(kv.shape[0], dtype=torch.bool, device=kv.device)
    mask[selected[valid].long()] = False
    scores = (q.float() @ kv.float().T * scale).masked_fill(mask[None, :], -torch.inf)
    denominator = torch.logaddexp(torch.logsumexp(scores, dim=-1), sink.float())
    return torch.exp(scores - denominator[:, None]) @ kv.float()


def selections(env, tokens: int, queries: int, salt: int):
    """Per-query top-k token ids with a tail of -1 / out-of-range padding, as the indexer emits."""
    torch = env.torch
    g = env.gen(salt)
    rows = []
    for i in range(queries):
        ids = torch.randperm(tokens, generator=g)[:TOPK].int()
        pad = 7 + i % 5
        ids[-pad:] = torch.tensor([-1, tokens + 3] * pad, dtype=torch.int32)[:pad]
        rows.append(ids)
    return torch.stack(rows).to(env.device)


@pytest.fixture
def backend(env):
    kernel = env.kernel("attention")
    if kernel != "torch_sparse_attention":
        no_runner(env, "attention", kernel)
    return kernel, load_file("deepinfer/model_executor/layers/attention_backend.py", "numerics_attention_backend")


def test_attention_prefill(env, backend):
    kernel, module = backend
    torch = env.torch
    tokens, queries = 300, 21
    q = env.randn((queries, HEADS, DIM), 1, torch.bfloat16)
    kv = env.randn((tokens, 1, DIM), 2, torch.bfloat16)
    sink = env.randn((HEADS,), 3)
    indices = selections(env, tokens, queries, 4)
    scale = DIM**-0.5

    out, _ = module.prefill_attn_varlen_sparse(q, kv, indices, scale, attn_sink=sink)
    valid = (indices >= 0) & (indices < tokens)
    reference = torch.stack([dense_masked_attention(torch, q[i], kv[:, 0], indices[i], valid[i], scale, sink)
                             for i in range(queries)])
    env.check("attention.prefill", kernel, reference, out, case=f"q={queries} kv={tokens} topk={TOPK} heads={HEADS}")


def v41_records(env, kv):
    """V4.1 FP8 KV records [blocks, PAGE, 1, 528] in a page-strided arena, and the fp32 values they decode to."""
    torch = env.torch
    tokens = kv.shape[0]
    tiles = kv.float().reshape(tokens, DIM // 32, 32)
    exponent = torch.ceil(torch.log2(tiles.abs().amax(-1).clamp_min(1e-30) / 448.0)).clamp(-127, 127)
    q8 = (tiles / torch.exp2(exponent)[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    blocks = tokens // PAGE
    arena = torch.zeros((blocks, PAGE * 528 + 64), dtype=torch.uint8, device=env.device)
    cache = arena.as_strided((blocks, PAGE, 1, 528), (PAGE * 528 + 64, 528, 528, 1))
    records = torch.cat((q8.reshape(tokens, DIM).view(torch.uint8), (exponent + 127).to(torch.uint8)), dim=-1)
    cache[:, :, 0].copy_(records.reshape(blocks, PAGE, 528))
    return cache, (q8.float() * torch.exp2(exponent)[..., None]).reshape(tokens, DIM)


def test_attention_decode(env, backend):
    kernel, module = backend
    torch = env.torch
    tokens, queries = 6 * PAGE, 19
    q = env.randn((queries, HEADS, DIM), 11, torch.bfloat16)
    cache, values = v41_records(env, env.randn((tokens, DIM), 12, torch.bfloat16))
    sink = env.randn((HEADS,), 13)
    indices = selections(env, tokens, queries, 14)
    lengths = torch.tensor([TOPK - 3 * (i % 4) for i in range(queries)], dtype=torch.int32, device=env.device)
    scale = DIM**-0.5

    out, _ = module.decode_mla_mqa_sparse(q, cache, DIM, indices, object(), scale, attn_sink=sink, index_length=lengths)
    position = torch.arange(TOPK, device=env.device)[None, :]
    valid = (indices >= 0) & (indices < tokens) & (position < lengths[:, None])
    reference = torch.stack([dense_masked_attention(torch, q[i], values, indices[i], valid[i], scale, sink)
                             for i in range(queries)])
    env.check("attention.decode", kernel, reference, out,
              case=f"q={queries} kv={tokens} page={PAGE} topk={TOPK} heads={HEADS} fp8 records")

