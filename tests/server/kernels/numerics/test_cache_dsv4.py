"""DeepSeek cache/glue numerics through the engine's HC and absorb adapters.

``mega_mhc`` and FP8-output einsum run their SM100 option directly when the pinned
profile selects another option. BF16-output einsum uses the device profile's
precision and explicitly selects the BF16 option on SM100. The following dense projection
and inverse RoPE are identities (position zero); neither belongs to these rows.
"""

from __future__ import annotations

import types
from dataclasses import dataclass, replace

import pytest

from ._fixture import Tolerance, definitions, fp8_rows, skip

pytestmark = pytest.mark.numerics

TOLERANCES = {
    ("mhc", "mega_mhc"): Tolerance(
        1e-2, "BF16 post and mixed-input boundaries are modeled; TF32 mix accumulation and final BF16 rounding remain",
    ),
    ("absorb_einsum", "fp8_einsum_fp8_out"): Tolerance(
        8e-2, "same dequantized FP8 operands; output E4M3 rounding (at most 1/16), BF16 epilogue and FP8 accumulation",
    ),
    ("absorb_einsum", "fp8_einsum_bf16_out"): Tolerance(
        1e-2, "same dequantized FP8 operands; reduced-precision FP8 accumulation plus BF16 output rounding",
    ),
}


def _deep_gemm(env, row, kernel, *, sm100=False):
    if sm100 and env.capability < (10, 0):
        skip(row, kernel, f"{kernel} needs SM100; device is {env.label}", env.label)
    return env.require_deep_gemm(row, kernel)


def _mhc_reference(torch, x, residual, post, comb, previous_pre, modules, layer):
    """FP32 arithmetic, with the two BF16 storage boundaries of the HC contract."""
    updated = (x.float()[:, None] * post + torch.einsum("tij,tih->tjh", comb, residual.float()))
    updated = updated.bfloat16().float()
    flat = updated.flatten(1)
    mixes = (flat @ modules.fn.T) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + layer.hc_norm_eps)
    mult = layer.hc_mult
    scales = torch.cat((modules.scale[0].expand(mult), modules.scale[1].expand(mult),
                        modules.scale[2].expand(mult * mult)))
    mixes = mixes * scales + modules.base
    pre = mixes[:, :mult].sigmoid()[..., None] + layer.hc_pre_eps
    new_post = mixes[:, mult:2 * mult].sigmoid()[..., None] * layer.hc_post_mult_value
    new_comb = mixes[:, 2 * mult:].reshape(-1, mult, mult).softmax(-1) + layer.hc_sinkhorn_eps
    new_comb = new_comb / (new_comb.sum(-2, keepdim=True) + layer.hc_sinkhorn_eps)
    for _ in range(layer.hc_sinkhorn_repeat - 1):
        new_comb = new_comb / (new_comb.sum(-1, keepdim=True) + layer.hc_sinkhorn_eps)
        new_comb = new_comb / (new_comb.sum(-2, keepdim=True) + layer.hc_sinkhorn_eps)
    mixed = (updated * (pre if previous_pre is None else previous_pre)).sum(1).bfloat16().float()
    norm = modules.layer_norm
    output = mixed * torch.rsqrt(mixed.square().mean(-1, keepdim=True) + norm.variance_epsilon)
    output = output * norm.weight.float() * norm.out_scale
    return updated, pre, new_post, new_comb, output


@pytest.mark.kernel_role("deepseek_v4_1", "mhc", "mega_mhc")
@pytest.mark.parametrize("shifted", [False, True], ids=["unshifted", "shifted"])
@pytest.mark.parametrize("tokens", [1, 17])
def test_cache_dsv4_mhc_mega_mhc(env, monkeypatch, shifted, tokens):
    row, kernel = "mhc", "mega_mhc"
    selected = env.kernel(row)
    deep_gemm = _deep_gemm(env, row, kernel, sm100=True)
    torch = env.torch
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    lazy = definitions(monkeypatch, "deepinfer/model_executor/models/v4_modules/hc_lazy.py",
                       {"HCLazyPostData"}, torch=torch, dataclass=dataclass)
    adapter = definitions(monkeypatch, "deepinfer/model_executor/models/v4_modules/hc.py",
                          {"HCLayerMixin._mega_mhc"}, torch=torch, deep_gemm=deep_gemm,
                          HCLazyPostData=lazy.HCLazyPostData)
    mult, hidden = 4, 1024  # the adapter and DeepGEMM require hidden % (16 * 64) == 0
    x = env.randn((tokens, hidden), 501, torch.bfloat16)
    residual = env.randn((tokens, mult, hidden), 502, torch.bfloat16)
    post = env.randn((tokens, mult, 1), 503).sigmoid() * 1.4
    comb = env.randn((tokens, mult, mult), 504).softmax(-1)
    previous_pre = env.randn((tokens, mult, 1), 505).sigmoid() if shifted else None
    modules = types.SimpleNamespace(
        fn=env.randn((mult * (mult + 2), mult * hidden), 506, scale=(mult * hidden)**-0.5),
        scale=env.randn((3,), 507, scale=0.2) + 0.7,
        base=env.randn((mult * (mult + 2),), 508, scale=0.3),
        layer_norm=types.SimpleNamespace(
            weight=(env.randn((hidden,), 509, scale=0.2) + 1).bfloat16(),
            variance_epsilon=7e-6, out_scale=1.25, use_fp8=False,
        ),
    )
    layer = types.SimpleNamespace(hc_shifted=shifted, hc_mult=mult, hc_norm_eps=2e-5,
                                  hc_pre_eps=3e-4, hc_post_mult_value=1.3,
                                  hc_sinkhorn_eps=2e-6, hc_sinkhorn_repeat=20)
    old = lazy.HCLazyPostData(residual[None], post[None], comb[None],
                             previous_pre[None] if shifted else None)
    reference = _mhc_reference(torch, x, residual, post, comb, previous_pre, modules, layer)
    normalized, bf16, new = adapter._mega_mhc(layer, x, old, modules)
    case = f"tokens={tokens} hidden={hidden} shifted={shifted}; selected={selected}; direct SM100 adapter"
    outputs = [("post residual", reference[0], new.residual[0]),
               ("next post mix", reference[2], new.post_layer_mix[0]),
               ("next residual mix", reference[3], new.comb_res_mix[0]),
               ("RMSNorm", reference[4], bf16)]
    if shifted:
        outputs.append(("next pre mix", reference[1], new.pre_layer_mix[0]))
    else:
        assert new.pre_layer_mix is None
    for name, ref, actual in outputs:
        env.check(row, kernel, ref, actual, case=f"{name}; {case}", tolerance=TOLERANCES[(row, kernel)])
    assert normalized is bf16
    assert all(value is None for value in (old.residual, old.post_layer_mix, old.comb_res_mix, old.pre_layer_mix))


class _AbsorbOutput:
    """Stop at the absorb output, before the separately tested dense projection."""

    def __init__(self, input_size, *args, **kwargs):
        self.input_size = input_size

    def __call__(self, value):
        return value


def _unpack_fp8(torch, values, packed_scales, gran=32):
    # Make the SF tensor contiguous before reinterpreting: the engine emits TMA column-major words.
    exponents = packed_scales.contiguous().view(torch.uint8).to(torch.int32) - 127
    scales = torch.exp2(exponents.float()).repeat_interleave(gran, -1)
    return values.float().reshape(scales.shape) * scales


def _absorb(env, monkeypatch, kernel, tokens, clamp=None):
    row = "absorb_einsum"
    selected = env.kernel(row)
    fp8_output = kernel == "fp8_einsum_fp8_out"
    deep_gemm = _deep_gemm(env, row, kernel, sm100=fp8_output)
    try:
        import tile_kernels
    except ImportError as exc:
        skip(row, kernel, f"tile_kernels is not importable ({exc})", env.label)
    from deepinfer.platform import build_profile

    torch = env.torch
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    profile = build_profile("sm100" if env.capability >= (10, 0) else "sm90")
    assert kernel in {option.kernel for option in profile.kernels.options(row)}
    # Select the BF16 fallback directly on SM100, preserving its packed 32-wide scales.
    profile = replace(profile, kernels={**profile.kernels.names(), row: kernel})
    platform = types.SimpleNamespace(profile=profile, fp8_sf_type=torch.int32)
    gran = profile.precision.granularity
    cast = definitions(monkeypatch, "deepinfer/model_executor/layers/linear.py",
                       {"get_fp8_casting_granularity", "get_fp8_cast_params"}, PLATFORM=platform)
    adapter = definitions(monkeypatch, "deepinfer/model_executor/models/v4_modules/attn.py",
                          {"V4AttentionBase._init_wv_o_proj", "V4AttentionBase._wv_and_o_proj"},
                          torch=torch, nn=torch.nn, PLATFORM=platform, deep_gemm=deep_gemm,
                          tile_kernels=tile_kernels, ReplicatedLinear=_AbsorbOutput,
                          get_fp8_casting_granularity=cast.get_fp8_casting_granularity,
                          get_fp8_cast_params=cast.get_fp8_cast_params)
    groups, output_dim, depth = 2, 256, 512
    weights = env.randn((groups * output_dim, depth), 521, scale=depth**-0.5)
    tiles = weights.reshape(groups * output_dim // gran, gran, depth // gran, gran)
    sf = tiles.abs().amax((1, 3)).clamp_min(1e-30) / 448.0
    if profile.precision.packed_scales:
        sf = torch.exp2(torch.ceil(torch.log2(sf)))
    quantized = (tiles / sf[:, None, :, None]).to(torch.float8_e4m3fn)
    weight = quantized.reshape(groups * output_dim, depth)
    weight.sf = sf
    weight_ref = (quantized.float() * sf[:, None, :, None]).reshape(groups, output_dim, depth)
    layer = types.SimpleNamespace(n_wv_group=groups, o_head_dim=output_dim, wv_group_dim=depth,
                                  qk_rope_head_dim=64, use_fused_norm_rope_attn_rope_cast=False,
                                  rotary_emb=lambda *args, **kwargs: None)
    source = types.SimpleNamespace(Wv=types.SimpleNamespace(weight=weight),
                                   out_proj=types.SimpleNamespace(weight=None), einsum_out_clamp_value=clamp)
    adapter._init_wv_o_proj(layer, source, types.SimpleNamespace(hidden_size=1024))
    context = env.randn((tokens, groups * depth), 522, torch.bfloat16)
    # Independently decode the same power-of-two per-token quantization the adapter requests.
    _, _, context_ref = fp8_rows(torch, context, gran, power_of_two=True)
    reference = torch.einsum("bhr,hdr->bhd", context_ref.reshape(tokens, groups, depth), weight_ref)
    if clamp is not None:
        reference = reference.clamp(-clamp, clamp)
    output = adapter._wv_and_o_proj(layer, context, torch.zeros(tokens, device=env.device, dtype=torch.int64))
    assert layer.use_fp8_einsum_output == fp8_output
    if fp8_output:
        assert output[0].dtype == torch.float8_e4m3fn and output[1].dtype == torch.int32
        assert output[1].stride(0) == 1
        output = _unpack_fp8(torch, *output)
    else:
        assert output.dtype == torch.bfloat16
    env.check(row, kernel, reference.flatten(1), output,
              case=f"tokens={tokens} groups={groups} d={output_dim} r={depth} gran={gran} clamp={clamp}; "
                   f"selected={selected}; adapter profile={profile.platform.name}",
              tolerance=TOLERANCES[(row, kernel)])


@pytest.mark.kernel_role("deepseek_v4_1", "absorb_einsum", "fp8_einsum_fp8_out")
@pytest.mark.parametrize("tokens", [1, 17])
def test_cache_dsv4_absorb_einsum_fp8_einsum_fp8_out(env, monkeypatch, tokens):
    _absorb(env, monkeypatch, "fp8_einsum_fp8_out", tokens)


@pytest.mark.kernel_role("deepseek_v4_1", "absorb_einsum", "fp8_einsum_bf16_out")
@pytest.mark.parametrize("tokens", [1, 17])
@pytest.mark.parametrize("clamp", [None, 0.7], ids=["unclamped", "clamped"])
def test_cache_dsv4_absorb_einsum_fp8_einsum_bf16_out(env, monkeypatch, tokens, clamp):
    _absorb(env, monkeypatch, "fp8_einsum_bf16_out", tokens, clamp)
