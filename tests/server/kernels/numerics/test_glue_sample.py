"""Engram and sampling engine numerics, outside the kernels.toml role registry.

Call the same tile_kernels entry points as DeepSeek, and load the real sampling
adapters with their CUDA factories (avoiding unrelated native/distributed imports).
The two private input records replace only unavailable native metadata containers.
No kernel_role marker applies. Greedy ties sample among maxima using Philox;
top-k and zero-residual argmax ties instead prefer the lowest token index.
"""

from __future__ import annotations

import importlib
import math
import random
import time
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from ._fixture import Tolerance, definitions, skip

pytestmark = pytest.mark.numerics

TOLERANCES = {
    ("engram.hash", "engram_hash"): Tolerance(0, "integer XOR, modulo and offsets must match exactly"),
    ("engram.weight", "fused_weight"): Tolerance(0, "two BF16 operands multiply exactly in FP32"),
    ("engram.gate", "engram_gate_fwd"): Tolerance(2**-7, "BF16 output rounding plus FP32 reduction order"),
    ("sampling.greedy", "fused_sample"): Tolerance(0, "exact token IDs, with seeded Philox tie selection"),
    ("sampling.argmax", "fused_sample"): Tolerance(0, "zero-residual fallback takes the first maximum logit"),
    ("sampling.mask", "fused_sample"): Tolerance(0, "stable top-p then top-k must retain exactly the same token set"),
    ("sampling.logprobs", "fused_sample"): Tolerance(2e-6, "FP32 exp/log and reduction order in temperature and log-softmax"),
    **{
        ("sampling.distribution", kernel): Tolerance(
            30.66485, "Pearson chi-square, 3 degrees of freedom, nominal false-alarm probability 1e-6 per case"
        )
        for kernel in ("random_sampling", "fused_sample")
    },
}


@dataclass
class _LogitsInputs:
    temperatures: object
    top_ps: object
    top_ks: object


@dataclass
class _SamplingInputs:
    logits: _LogitsInputs
    seq_seeds: object
    sample_positions: object


def _check(env, row, kernel, reference, candidate, case):
    return env.check(row, kernel, reference, candidate, case=case, tolerance=TOLERANCES[row, kernel])


def _exact(env, row, kernel, reference, candidate, case):
    # Shift small integer/boolean values to avoid the fixture's undefined zero scale.
    _check(env, row, kernel, reference.float() + 1, candidate.float() + 1, case)
    assert env.torch.equal(reference, candidate), f"{row}: exact comparison failed ({case})"


def _engram(env, row, kernel):
    try:
        return importlib.import_module("tile_kernels.engram")
    except ImportError as exc:
        skip(row, kernel, f"tile_kernels.engram is not importable ({exc})", env.label)


def _sampling(env, monkeypatch, kernel):
    if env.capability < (9, 0):
        skip("sampling", kernel,
             "unconditional T.pdl_sync/T.pdl_trigger require SM90+; TileLang compilation on SM89 reports: PDL is not supported",
             env.label)
    try:
        backend = importlib.import_module(f"deepinfer.model_executor.layers.tilelang_ops.cuda.{kernel}")
    except ImportError as exc:
        skip("sampling", kernel, f"CUDA TileLang backend is not importable ({exc})", env.label)
    names = {kernel} | ({"_MTP_SEED_OFFSET"} if kernel == "fused_sample" else set())
    return definitions(
        monkeypatch, f"deepinfer/model_executor/layers/tilelang_ops/{kernel}.py", names,
        torch=env.torch, ops=backend, LogitsTransformInputs=_LogitsInputs, SamplingKernelInputs=_SamplingInputs,
    )


def _params(env, rows, *, temperature=1.0, top_p=1.0, top_k=-1):
    torch = env.torch
    return _SamplingInputs(
        _LogitsInputs(
            torch.full((rows,), temperature, device=env.device),
            torch.full((rows,), top_p, device=env.device),
            torch.full((rows,), top_k, dtype=torch.int32, device=env.device),
        ),
        (torch.arange(rows, device=env.device) + 12345).to(torch.uint64),
        torch.arange(rows, dtype=torch.int32, device=env.device) % 19,
    )


@pytest.mark.parametrize("masked", [False, True])
def test_glue_sample_engram_hash(env, masked):
    torch = env.torch
    engine = _engram(env, "engram.hash", "engram_hash")
    tokens = (env.randn((37, 4), 701).abs() * 10000).to(torch.int32)
    tokens[0] = 0
    tokens[1] = 17
    multipliers = torch.tensor(
        [[2**33 + 17, 2**34 + 29, 2**35 + 43, 2**36 + 59],
         [2**37 + 71, 2**38 + 89, 2**39 + 101, 2**40 + 113]],
        dtype=torch.int64, device=env.device,
    )
    sizes = torch.tensor([101, 103, 107, 109, 113, 127, 131, 137, 139,
                          149, 151, 157, 163, 167, 173, 179, 181, 191],
                         dtype=torch.int32, device=env.device).reshape(2, 3, 3)
    offsets = (sizes.flatten(1).cumsum(-1) - sizes.flatten(1) + 11).to(torch.int32)
    mask = torch.arange(37, device=env.device) % 7 == 2 if masked else None
    parts = []
    prefix = tokens[:, 0].long()[None] * multipliers[:, 0, None]
    for n in range(1, 4):
        prefix = prefix ^ (tokens[:, n].long()[None] * multipliers[:, n, None])
        parts.append(prefix[..., None].remainder(sizes[:, n - 1, None].long()))
    reference = torch.cat(parts, -1) + offsets[:, None]
    if mask is not None:
        reference[:, mask] = -1
    out = engine.engram_hash(tokens, multipliers, sizes, offsets, mask)
    assert out.dtype == torch.int32
    _exact(env, "engram.hash", "engram_hash", reference.to(torch.int32), out, f"37 tokens, 2 layers, mask={masked}")


def test_glue_sample_engram_fused_weight(env):
    torch = env.torch
    engine = _engram(env, "engram.weight", "fused_weight")
    hidden = env.randn((4, 512), 702, torch.bfloat16)
    embed = env.randn((4, 512), 703, torch.bfloat16)
    out = engine.fused_weight(hidden, embed)
    assert out.dtype == torch.float32
    _check(env, "engram.weight", "fused_weight", hidden.float() * embed.float(), out, "4 x 512 BF16 weights")


@pytest.mark.parametrize("masked", [False, True])
def test_glue_sample_engram_gate(env, monkeypatch, masked):
    torch = env.torch
    engine = _engram(env, "engram.gate", "engram_gate_fwd")
    hidden = env.randn((7, 4, 512), 704, torch.bfloat16)
    kv = env.randn((7, 5, 512), 705, torch.bfloat16)
    weights = env.randn((4, 512), 706, scale=0.2) + 1
    hidden[0] = 0
    hidden[1] *= 0.001
    kv[1, :4] *= 0.001
    kv[2, :4] = hidden[2]
    kv[3, :4] = -hidden[3]
    original = hidden.clone()
    mask = torch.tensor([False, False, False, False, True, False, True], device=env.device) if masked else None
    eps, clamp = 1e-3, 0.04
    x, k, v = hidden.float(), kv[:, :4].float(), kv[:, 4].float()
    score = (x * k * weights[None]).sum(-1) * torch.rsqrt(x.square().mean(-1) + eps)
    score *= torch.rsqrt(k.square().mean(-1) + eps) / math.sqrt(512)
    gate = torch.sigmoid(torch.copysign(score.abs().clamp_min(clamp).sqrt(), score))
    reference = x + gate[..., None] * v[:, None]
    if mask is not None:
        reference[mask] = x[mask]
    # Execute Engram.forward's real projection reshape, flags and image-mask plumbing.
    adapter = definitions(monkeypatch, "deepinfer/model_executor/models/v4_modules/engram.py", {"Engram.forward"},
                          tile_kernels=SimpleNamespace(engram=engine))
    layer = SimpleNamespace(fused_kv_projection=lambda value: value, weight_fused=weights, eps=eps, clamp_value=clamp)
    out = adapter.forward(layer, hidden, lambda: kv.flatten(1), images_seq_mask=mask)
    assert out.data_ptr() == hidden.data_ptr(), "engine engram gate must update hidden states in place"
    _check(env, "engram.gate", "engram_gate_fwd", reference, out, f"7 x 4 x 512, in-place, mask={masked}")
    if mask is not None:
        assert torch.equal(out[mask], original[mask]), "image tokens must retain their original hidden states"


def _mask_reference(torch, logits, params):
    scaled = logits.float() / params.temperatures[:, None]
    order = torch.argsort(scaled, descending=True, stable=True, dim=-1)
    sorted_probs = scaled.softmax(-1).gather(1, order)
    keep = sorted_probs.cumsum(-1) - sorted_probs <= params.top_ps[:, None]
    ranks = torch.arange(logits.shape[1], device=logits.device)[None]
    keep &= (params.top_ks[:, None] < 0) | (ranks < params.top_ks[:, None])
    mask = torch.zeros_like(keep).scatter(1, order, keep)
    return mask, scaled.masked_fill(~mask, -torch.inf).log_softmax(-1)


def _philox_words(seed, sequence):
    """Independent Philox4x32-10 integer oracle for curand_init(seed, seq, 0)."""
    mask = (1 << 32) - 1
    counter = sequence << 64
    while True:
        words = [(counter >> (32 * i)) & mask for i in range(4)]
        key0, key1 = seed & mask, (seed >> 32) & mask
        for _ in range(10):
            prod0, prod1 = 0xD2511F53 * words[0], 0xCD9E8D57 * words[2]
            words = [(prod1 >> 32) ^ words[1] ^ key0, prod1 & mask,
                     (prod0 >> 32) ^ words[3] ^ key1, prod0 & mask]
            key0 = (key0 + 0x9E3779B9) & mask
            key1 = (key1 + 0xBB67AE85) & mask
        yield from words
        counter = (counter + 1) & ((1 << 128) - 1)


def _greedy_reference(torch, logits, params):
    # Subtract before scaling, as needed to keep FP32 ties exact at tiny temperature.
    probabilities = ((logits.float() - logits.amax(-1, keepdim=True)) / params.logits.temperatures[:, None]).softmax(-1)
    weights = (probabilities * 2**31).long().cpu()
    reference = []
    for row, seed, position in zip(weights, params.seq_seeds.cpu().tolist(), params.sample_positions.cpu().tolist(), strict=True):
        total = int(row.sum())
        limit = ((1 << 32) - 1) // total * total
        words = _philox_words(seed, 3 * position)
        word = next(words)
        while word >= limit:
            word = next(words)
        reference.append(int((row.cumsum(0) > word % total).int().argmax()))
    return torch.tensor(reference, dtype=torch.int32, device=logits.device)


def test_glue_sample_greedy(env, monkeypatch):
    torch = env.torch
    adapter = _sampling(env, monkeypatch, "fused_sample")
    config = definitions(monkeypatch, "deepinfer/sampling_params.py", {"SamplingParams", "SAMPLING_EPS"},
                         torch=torch, random=random).SamplingParams(temperature=0, seq_seed=0)
    params = _params(env, 8, temperature=config.temperature, top_p=config.top_p, top_k=config.top_k)
    seeds = [0, 1, 2, 3, 42, 1234, 2**32 + 1, 2**64 - 1]
    params.seq_seeds[:] = torch.tensor(seeds, dtype=torch.uint64, device=env.device)
    params.sample_positions[:] = torch.tensor([0, 0, 0, 0, 0, 1, 7, 11], dtype=torch.int32, device=env.device)
    logits = env.randn((8, 32), 708, scale=0.1)
    logits[:4, [1, 29]] = 2  # Two-way ties, including a seed that consumes >4 Philox words.
    logits[4:6, [0, 3, 17, 31]] = 2  # Four-way ties.
    logits[6, 31] = 2
    logits[7, 5] = 2
    reference = _greedy_reference(torch, logits, params)
    assert torch.equal(reference[6:], logits[6:].argmax(-1).int())
    _, out, *_ = adapter.fused_sample(logits, params)
    _exact(env, "sampling.greedy", "fused_sample", reference, out,
           "temperature=0 engine conversion, unique maxima and seeded 2/4-way ties")


@pytest.mark.parametrize("vocab", [32, 264])
def test_glue_sample_top_k_top_p_mask(env, monkeypatch, vocab):
    torch = env.torch
    adapter = _sampling(env, monkeypatch, "fused_sample")
    logits = env.randn((8, vocab), 707)
    logits[4] = 0  # Ties, including signed zero, are stable in token order.
    logits[4, ::2] = -0.0
    logits[5] = (torch.arange(vocab, device=env.device) % 5).float()
    logits[6] = 0
    logits[6, 9] = 5
    logits[7, ::3] = -torch.inf
    params = _params(env, 8).logits
    params.temperatures[:] = torch.tensor([0.7, 1.3, 0.5, 1.0, 1.0, 1.7, 1.0, 0.8], device=env.device)
    params.top_ps[:] = torch.tensor([1.0, 1.0, 0.73, 0.81, 0.23, 1.0, 1e-7, 0.68], device=env.device)
    params.top_ks[:] = torch.tensor([-1, 7, -1, 5, -1, 9, -1, vocab + 1], device=env.device)
    original = logits.clone()
    mask, reference = _mask_reference(torch, logits, params)
    out, *unused = adapter.fused_sample(logits, params)
    assert all(value is None for value in unused)
    _exact(env, "sampling.mask", "fused_sample", mask, out.isfinite(), f"vocab={vocab}, disabled/k/p/both/ties/signed-zero")
    _check(env, "sampling.logprobs", "fused_sample", reference[mask], out[mask], f"vocab={vocab}, retained logprobs")
    assert torch.equal(original, logits), "fused sampling must not modify logits"


@pytest.mark.parametrize("kernel,variant", [("random_sampling", False), ("random_sampling", True),
                                            ("fused_sample", False), ("fused_sample", True)])
def test_glue_sample_random_distribution(env, monkeypatch, kernel, variant):
    torch = env.torch
    adapter = _sampling(env, monkeypatch, kernel)
    rows, vocab = 16384, 8 if kernel == "random_sampling" else 32
    probabilities = torch.zeros(vocab, device=env.device)
    probabilities[[0, 1, 2, 4]] = torch.tensor([0.125, 0.125, 0.25, 0.5], device=env.device)
    values = probabilities.expand(rows, -1).contiguous()
    if kernel == "fused_sample":
        values = values.log()
    original = values.clone()
    params = _params(env, rows)

    def _run(count):
        if kernel == "random_sampling":
            return adapter.random_sampling(values[:count], params.seq_seeds[:count], params.sample_positions[:count], variant)
        local = _SamplingInputs(_LogitsInputs(params.logits.temperatures[:count], params.logits.top_ps[:count],
                                             params.logits.top_ks[:count]),
                                params.seq_seeds[:count], params.sample_positions[:count])
        return adapter.fused_sample(values[:count], local, tag="draft" if variant else "default")[1]

    _run(1)  # Compile outside the bounded statistical-draw interval.
    torch.cuda.synchronize()
    start = time.perf_counter()
    out = _run(rows)
    assert out.dtype == torch.int32 and out.shape == (rows,)
    assert bool(((out >= 0) & (out < vocab)).all())
    counts = torch.bincount(out.long(), minlength=vocab).float()
    assert counts[probabilities == 0].sum().item() == 0, "sampled a zero-probability token"
    expected = probabilities[probabilities > 0] * rows
    statistic = ((counts[probabilities > 0] - expected).square() / expected).sum()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    # This encodes chi-square as the fixture's observed error: |(1+X)-1|/1 = X.
    _check(env, "sampling.distribution", kernel, torch.ones_like(statistic), 1 + statistic,
           f"variant={variant}, draws={rows}, df=3, counts={counts[probabilities > 0].tolist()}, draw_seconds={elapsed:.4f}")
    assert elapsed < 10, f"statistical draws took {elapsed:.3f}s (limit 10s, excluding JIT)"
    assert torch.equal(values, original), "sampling input must remain read-only"
    assert torch.equal(out, _run(rows)), "fixed seeds/positions must replay exactly"


def test_glue_sample_argmax_zero_residual(env, monkeypatch):
    torch = env.torch
    adapter = _sampling(env, monkeypatch, "fused_sample")
    # A large, almost uniform vocabulary makes every residual < one fixed-point
    # quantum while both target and draft remain normalized distributions.
    vocab = 129280
    logits = torch.zeros((3, vocab), device=env.device)
    logits[:, 0] = -torch.inf
    logits[:, -2:] = 0.005
    logits[1, -1] = 0.01  # Unique maximum; other rows tie in the partial last tile.
    params = _params(env, 3)
    target = logits.float().log_softmax(-1)
    draft = target + math.log1p(-1e-6)
    draft[:, 0] = math.log(1e-6)
    residual = (target.exp() - (draft - 5e-5).exp()).clamp_min(0)
    assert bool((residual < 2**-31).all()), "fixture must force the fixed-point zero-residual branch"
    _, out, accepted, _, accept_probs = adapter.fused_sample(
        logits, params, is_verify=torch.ones(3, dtype=torch.bool, device=env.device),
        last_nextn_token_logprobs=draft,
        last_next_n_token_ids=torch.tensor([-1, 0, -1], dtype=torch.int32, device=env.device),
    )
    _exact(env, "sampling.argmax", "fused_sample", logits.argmax(-1).int(), out,
           "normalized zero residual; ties choose lowest ID; final partial tile")
    assert not bool(accepted.any())
    assert torch.equal(accept_probs, torch.ones_like(accept_probs))
