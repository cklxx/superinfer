"""DeepSeek attention options through the engine's attention_backend entry points.

The pinned fixture normally selects torch_sparse_attention on SM90. These tests
select each named option directly in the loaded adapter, retaining real package
entry points; they never substitute the already-covered torch fallback. FlashMLA
uses the engine's 2e5429f API/cache layout (SM100), not the older SM90 interface.
"""

from __future__ import annotations

import importlib
import types

import pytest

from ._fixture import Tolerance, definitions, skip

pytestmark = pytest.mark.numerics

DIM, PAGE, TOPK = 512, 64, 128
FUSED = "fused_norm_rope_attn_rope_cast"
FLASH = "flash_mla"
FLASHINFER = "flashinfer_mla_sparse_sm90"
SOURCE = "deepinfer/model_executor/layers/attention_backend.py"
TOLERANCES = {
    ("attention", FLASH): Tolerance(
        2**-7, "bf16 output rounding plus attention reduction order; reference reads identical stored Q/KV",
    ),
    ("attention", FLASHINFER): Tolerance(
        3 * 2**-8, "bf16 attention output and sink-rescale casts plus attention reduction order",
    ),
    ("attention", FUSED): Tolerance(
        2**-4 + 2**-6, "E4M3 output rounding (2^-4) plus bf16 RoPE/attention intermediates against fp32",
    ),
    ("attention.lse", FLASH): Tolerance(1e-3, "fp32 logsumexp of bf16 dot products and kernel exp approximation"),
    ("attention.lse", FLASHINFER): Tolerance(1e-3, "base-e fp32 logsumexp of bf16 dot products"),
    ("attention.lse", FUSED): Tolerance(2**-8, "bf16 Q RoPE before the dot, fp32 RMS scaling and logsumexp"),
}


def _backend(env, monkeypatch, kernel):
    major = 9 if kernel == FLASHINFER else 10
    if env.capability[0] != major:
        skip("attention", kernel, f"this option targets SM{major}0; device is {env.label}", env.label)
    package = "flashinfer.mla" if kernel == FLASHINFER else "flash_mla"
    try:
        api = importlib.import_module(package)
    except ImportError as exc:
        skip("attention", kernel, f"{package} is not importable ({exc})", env.label)
    namespace = dict(torch=env.torch, PLATFORM=types.SimpleNamespace(
        profile=types.SimpleNamespace(kernels={"attention": kernel})))
    names = {"SM90_ATTENTION", "FLASH_MLA_HEAD_CHOICES", "_pad_attention_heads",
             "prefill_attn_varlen_sparse", "decode_mla_mqa_sparse"}
    if kernel == FLASHINFER:
        names |= {"FLASHINFER_WORKSPACE_BYTES", "_flashinfer_wrapper", "flashinfer_page_table",
                  "flashinfer_sparse_attention", "flashinfer_sparse_decode", "_selected_cache_tokens"}
        namespace.update(BatchMLAPagedAttentionWrapper=api.BatchMLAPagedAttentionWrapper,
                         MLAPlanMetadata=api.MLAPlanMetadata, _flashinfer_wrappers={}, FlashMLASchedMeta=object)
    else:
        interface = importlib.import_module("flash_mla.flash_mla_interface")
        namespace.update(flash_mla_sparse_fwd=api.flash_mla_sparse_fwd,
                         flash_mla_with_kvcache=api.flash_mla_with_kvcache,
                         fused_norm_rope_attn_rope_cast=api.fused_norm_rope_attn_rope_cast,
                         FlashMLASchedMeta=interface.FlashMLASchedMeta)
    return definitions(monkeypatch, SOURCE, names, **namespace)


def _indices(env, queries, tokens, *, prefill=False, empty=False):
    torch = env.torch
    # Coprime stride visits distinct, noncontiguous slots across every physical page.
    ids = ((torch.arange(TOPK, device=env.device)[None, :] * 17
            + torch.arange(queries, device=env.device)[:, None] * 29) % tokens).int()
    ids[:, 5] = -1
    ids[:, -3:] = -1
    if prefill:
        ids[:, 9] = tokens + 3  # prefill accepts positive OOB; native decode accepts only -1
    lengths = (TOPK - torch.arange(queries, device=env.device) * 7).int()
    if empty:
        lengths[-1] = 0
    return ids, lengths


def _cache(env, tokens, salt):
    """Independent V4.1 interleaved records, with allocated padding after every page."""
    torch = env.torch
    kv = env.randn((tokens, DIM), salt, torch.bfloat16)
    tiles = kv.float().reshape(tokens, DIM // 32, 32)
    exponent = torch.ceil(torch.log2(tiles.abs().amax(-1).clamp_min(1e-30) / 448)).clamp(-127, 127)
    q8 = (tiles / torch.exp2(exponent)[..., None]).to(torch.float8_e4m3fn)
    # Native TMA addressing divides the page stride by the 528-byte record size.
    # A spare half-page preserves that contract and 512-byte alignment.
    stride = (PAGE + 32) * 528
    arena = torch.zeros((tokens // PAGE, stride), dtype=torch.uint8, device=env.device)
    cache = arena.as_strided((tokens // PAGE, PAGE, 1, 528), (stride, 528, 528, 1))
    records = torch.cat((q8.reshape(tokens, DIM).view(torch.uint8), (exponent + 127).to(torch.uint8)), -1)
    cache[:, :, 0].copy_(records.reshape(tokens // PAGE, PAGE, 528))
    return cache, (q8.float() * torch.exp2(exponent)[..., None]).reshape(tokens, DIM)


def _selected(torch, values, ids, lengths):
    valid = (ids >= 0) & (ids < len(values))
    valid &= torch.arange(ids.shape[1], device=ids.device)[None, :] < lengths[:, None]
    return values[ids.long().clamp(0, len(values) - 1)], valid


def _reference(torch, query, keys, valid, scale, sink):
    """Gather-list fp32 oracle: preserves multiplicity and never calls an engine fallback."""
    scores = (query.float() @ keys.float().transpose(1, 2)) * scale
    scores = scores.masked_fill(~valid[:, None, :], -torch.inf)
    lse = torch.logsumexp(scores, -1)
    denominator = lse if sink is None else torch.logaddexp(lse, sink.float()[None, :])
    probabilities = torch.exp(scores - denominator[..., None]).nan_to_num(0)
    return probabilities @ keys.float(), lse


def _inputs(env, stage, heads, with_sink, *, empty=False):
    torch = env.torch
    queries, tokens = 5, 5 * PAGE
    q = env.randn((queries, heads, DIM), 101, torch.bfloat16, scale=0.7)
    # Sink competes with logsumexp (~log(TOPK)), so dropping it is numerically visible.
    sink = env.randn((heads,), 102, scale=0.7) + 4 if with_sink else None
    ids, lengths = _indices(env, queries, tokens, prefill=stage == "prefill", empty=empty)
    extra = {}
    if stage == "prefill":
        storage = env.randn((tokens, 1, DIM), 103, torch.bfloat16)
        keys, valid = _selected(torch, storage[:, 0].float(), ids, lengths)
    else:
        storage, values = _cache(env, tokens, 104)
        keys, valid = _selected(torch, values, ids, lengths)
        extra_cache, extra_values = _cache(env, 3 * PAGE, 105)
        extra_ids, extra_lengths = _indices(env, queries, 3 * PAGE, empty=empty)
        extra_lengths = extra_lengths // 2  # independently truncated extra-cache contribution
        extra_keys, extra_valid = _selected(torch, extra_values, extra_ids, extra_lengths)
        keys, valid = torch.cat((keys, extra_keys), 1), torch.cat((valid, extra_valid), 1)
        extra = dict(key_cache_extra=extra_cache, indices_in_kvcache_extra=extra_ids,
                     index_length_extra=extra_lengths)
    return q, storage, ids, lengths, sink, keys, valid, extra


def _run(module, stage, q, storage, ids, lengths, sink, scale, extra, fused=None):
    kwargs = dict(attn_sink=sink, index_length=lengths, fused_norm_rope_cast_kwargs=fused)
    if stage == "prefill":
        return module.prefill_attn_varlen_sparse(q, storage, ids, scale, **kwargs)
    return module.decode_mla_mqa_sparse(q, storage, DIM, ids, module.FlashMLASchedMeta(), scale,
                                       **kwargs, **extra)


def _check(env, kernel, reference, candidate, ref_lse, lse, case):
    env.check("attention", kernel, reference, candidate, case=case,
              tolerance=TOLERANCES[("attention", kernel)])
    finite = ref_lse.isfinite()
    assert lse.shape == ref_lse.shape
    if (~finite).any():
        assert env.torch.isneginf(lse[~finite]).all(), "empty FlashInfer rows must have -inf LSE"
        assert (candidate[~finite] == 0).all(), "empty rows must produce exact zeros"
    env.check("attention.lse", kernel, ref_lse[finite], lse[finite], case=case,
              tolerance=TOLERANCES[("attention.lse", kernel)])


@pytest.mark.kernel_role("deepseek_v4_1", "attention", "flash_mla")
@pytest.mark.parametrize("stage", ["prefill", "decode"])
@pytest.mark.parametrize("with_sink", [False, True], ids=["no-sink", "sink"])
def test_attn_dsv4_attention_flash_mla(env, monkeypatch, stage, with_sink):
    module = _backend(env, monkeypatch, FLASH)
    q, storage, ids, lengths, sink, keys, valid, extra = _inputs(env, stage, 16, with_sink)
    scale = 1.3 * DIM**-0.5  # nondefault scale detects adapters silently using D^-0.5
    out, lse = _run(module, stage, q, storage, ids, lengths, sink, scale, extra)
    reference, ref_lse = _reference(env.torch, q, keys, valid, scale, sink)
    _check(env, FLASH, reference, out, ref_lse, lse,
           f"{stage} heads=16 padded to 64; sink={with_sink}; selected={env.kernel('attention')}; direct option")


@pytest.mark.kernel_role("deepseek_v4_1", "attention", "flashinfer_mla_sparse_sm90")
@pytest.mark.parametrize("stage", ["prefill", "decode"])
@pytest.mark.parametrize("with_sink", [False, True], ids=["no-sink", "sink"])
def test_attn_dsv4_attention_flashinfer_mla_sparse_sm90(env, monkeypatch, stage, with_sink):
    module = _backend(env, monkeypatch, FLASHINFER)
    q, storage, ids, lengths, sink, keys, valid, extra = _inputs(env, stage, 64, with_sink, empty=True)
    scale = 1.3 * DIM**-0.5
    out, lse = _run(module, stage, q, storage, ids, lengths, sink, scale, extra)
    reference, ref_lse = _reference(env.torch, q, keys, valid, scale, sink)
    _check(env, FLASHINFER, reference, out, ref_lse, lse,
           f"{stage} heads=64; empty row; sink={with_sink}; selected={env.kernel('attention')}; direct option")


def _rope(torch, x, positions, cos_sin, *, conjugate=False):
    out = x.float().clone()
    cos, sin = cos_sin[positions.long()].chunk(2, -1)
    cos, sin = cos[:, None], sin[:, None] * (-1 if conjugate else 1)
    even, odd = x.float()[..., -64::2], x.float()[..., -63::2]
    out[..., -64::2], out[..., -63::2] = even * cos - odd * sin, even * sin + odd * cos
    return out


def _unpack_output(torch, output, heads):
    q8, packed = output
    # Four little-endian UE8M0 exponent bytes per int32; shifts also work for col-major scales.
    exponents = torch.stack([(packed.to(torch.int64) >> (8 * i)) & 255 for i in range(4)], -1)
    scales = torch.exp2(exponents.flatten(-2).float() - 127)
    values = (q8.float().reshape(*scales.shape, 32) * scales[..., None]).reshape(q8.shape)
    rows, groups, _ = q8.shape
    return values.reshape(rows, groups, DIM // 32, heads // groups, 32).transpose(2, 3).reshape(rows, heads, DIM)


@pytest.mark.kernel_role("deepseek_v4_1", "attention", "fused_norm_rope_attn_rope_cast")
@pytest.mark.parametrize("stage", ["prefill", "decode"])
@pytest.mark.parametrize("norm", [False, True], ids=["no-norm", "norm"])
def test_attn_dsv4_attention_fused_norm_rope_attn_rope_cast(env, monkeypatch, stage, norm):
    module = _backend(env, monkeypatch, FUSED)
    torch = env.torch
    q, storage, ids, lengths, sink, keys, valid, extra = _inputs(env, stage, 64, True)
    positions = torch.tensor([1, 7, 31, 63, 95], dtype=torch.int32, device=env.device)
    frequencies = torch.arange(96, device=env.device)[:, None] * (
        10000 ** (-torch.arange(0, 64, 2, device=env.device).float() / 64))[None, :]
    cos_sin = torch.cat((frequencies.cos(), frequencies.sin()), -1)
    layer = types.SimpleNamespace(use_fused_norm_rope_attn_rope_cast=True, use_q_b_norm=norm,
                                  q_b_norm=types.SimpleNamespace(variance_epsilon=1e-4),
                                  rotary_emb=types.SimpleNamespace(is_neox_style=False, cos_sin_cache=cos_sin),
                                  qk_rope_head_dim=64, n_wv_group=8)
    attn = definitions(monkeypatch, "deepinfer/model_executor/models/v4_modules/attn.py",
                       {"V4AttentionBase._fused_norm_rope_cast_kwargs"})
    kwargs = attn._fused_norm_rope_cast_kwargs(layer, positions)
    # Layout emitted by the permuted Q projection: [D/16, H, 16] per token.
    permuted = q.reshape(len(q), 64, DIM // 16, 16).transpose(1, 2).contiguous().reshape(q.shape)
    scale = 1.3 * DIM**-0.5
    output, lse = _run(module, stage, permuted, storage, ids, lengths, sink, scale, extra, kwargs)
    query = _rope(torch, q, positions, cos_sin)
    if norm:
        query *= torch.rsqrt(q.float().square().mean(-1, keepdim=True) + 1e-4)
    reference, ref_lse = _reference(torch, query, keys, valid, scale, sink)
    reference = _rope(torch, reference, positions, cos_sin, conjugate=True)
    _check(env, FUSED, reference, _unpack_output(torch, output, 64), ref_lse, lse,
           f"{stage} norm={norm}; rope=64; groups=8; packed UE8M0/32; selected={env.kernel('attention')}; direct option")
