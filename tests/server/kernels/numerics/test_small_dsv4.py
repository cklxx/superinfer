"""Inverse RoPE + FP8 cast at the engine's pre-absorb boundary.

Both options run through ``V4AttentionBase._wv_and_o_proj``. The fixture's
pinned SM90 profile selects ``rotary+per_token_cast`` because it deliberately
disables the fused-small capability; the Triton row explicitly selects that
option in an otherwise identical local adapter profile. The downstream
DeepGEMM consumer only captures its input, so these tests require no DeepGEMM.
The unfused option also exercises the engine's ``RotaryEmbedding.forward``
and ``get_fp8_cast_params`` rather than duplicating their argument plumbing.
"""

from __future__ import annotations

from dataclasses import replace
import types

import pytest

from superinfer.kernels.fused.reference import per_token_cast_ref, rope_ref

from ._fixture import Tolerance, definitions, skip

pytestmark = pytest.mark.numerics

TOLERANCES = {
    ("rope_cast", kernel): Tolerance(
        2.0**-4 + 2.0**-7,
        "E4M3 rounding (2^-4) plus bf16 rotation rounding and fp32 arithmetic (2^-7), against fp32 RoPE",
    )
    for kernel in ("triton_rope_cast", "rotary+per_token_cast")
}


class _AtAbsorb(Exception):
    """Stop after the real adapter has produced the FP8 activation and scales."""

    def __init__(self, operands):
        self.operands = operands


def _capture_absorb(equation, activation, weight, out, **kwargs):
    assert equation == "bhr,hdr->bhd"
    raise _AtAbsorb(activation)


def _scales(torch, sf, packed):
    if not packed:
        return sf.float()
    # Four UE8M0 exponent bytes per int32, in the engine's little-endian order.
    shifts = torch.arange(4, device=sf.device, dtype=torch.int32) * 8
    exponents = ((sf.unsqueeze(-1) >> shifts) & 255).flatten(-2)
    return torch.exp2(exponents.float() - 127)


def _run_rope_cast(env, monkeypatch, kernel, tokens, neox):
    torch = env.torch
    selected = env.kernel("rope_cast")
    if kernel == "triton_rope_cast":
        if env.profile.precision.packed_scales:
            skip("rope_cast", kernel, "Triton rope_cast requires the SM90 unpacked-scale profile", env.label)
        try:
            from superinfer.kernels.fused.rope_cast import norm_rope_cast
        except ImportError as exc:
            skip("rope_cast", kernel, f"Triton rope_cast is not importable ({exc})", env.label)
        assert callable(norm_rope_cast)
    try:
        import tile_kernels
        from tile_kernels.transform import apply_rotary
    except ImportError as exc:
        skip("rope_cast", kernel, f"tile_kernels is not importable ({exc})", env.label)

    # Select this row's real branch without changing the shared fixture/profile.
    platform = types.SimpleNamespace(
        profile=replace(env.profile, kernels={"rope_cast": kernel}),
        fp8_sf_type=env.platform.fp8_sf_type,
    )
    linear = definitions(
        monkeypatch, "deepinfer/model_executor/layers/linear.py",
        {"get_fp8_casting_granularity", "get_fp8_cast_params"}, PLATFORM=platform,
    )
    rotary = definitions(
        monkeypatch, "deepinfer/model_executor/layers/rotary_embedding.py",
        {"RotaryEmbedding"}, torch=torch, nn=torch.nn, apply_rotary=apply_rotary,
    )
    attn = definitions(
        monkeypatch, "deepinfer/model_executor/models/v4_modules/attn.py",
        {"V4AttentionBase._wv_and_o_proj"}, torch=torch, PLATFORM=platform,
        tile_kernels=tile_kernels, deep_gemm=types.SimpleNamespace(fp8_einsum=_capture_absorb),
        get_fp8_casting_granularity=linear.get_fp8_casting_granularity,
        get_fp8_cast_params=linear.get_fp8_cast_params,
    )

    heads, head_dim, rotary_dim, groups = 4, 512, 64, 2
    gran = linear.get_fp8_casting_granularity()
    context = env.randn((tokens, heads, head_dim), 401 + tokens, torch.bfloat16)
    angles = env.randn((32, rotary_dim // 2), 420, torch.float32)
    cache = torch.cat((angles.cos(), angles.sin()), dim=-1).contiguous()
    positions = torch.tensor([7, 1, 31, 0, 15, 3, 31][:tokens], dtype=torch.int32, device=env.device)
    # Only the forward adapter is under test, so supply the cache without
    # exercising the unrelated frequency/cache constructor.
    rope = rotary.RotaryEmbedding.__new__(rotary.RotaryEmbedding)
    torch.nn.Module.__init__(rope)
    rope.rotary_dim, rope.is_neox_style, rope.cos_sin_cache = rotary_dim, neox, cache
    layer = types.SimpleNamespace(
        qk_head_dim=head_dim, qk_rope_head_dim=rotary_dim, n_wv_group=groups,
        wv_group_dim=heads * head_dim // groups, o_head_dim=128,
        use_fused_norm_rope_attn_rope_cast=False, use_fp8_einsum_output=False,
        rotary_emb=rope, wv_weight=types.SimpleNamespace(sf=None),
    )
    # The unfused branch writes its input in place. Preserve the reference input.
    original = context.clone()
    with pytest.raises(_AtAbsorb) as captured:
        attn._wv_and_o_proj(layer, context, positions)
    q, packed_sf = captured.value.operands
    assert q.dtype == torch.float8_e4m3fn
    assert q.shape == (tokens, groups, layer.wv_group_dim)
    sf = _scales(torch, packed_sf, platform.profile.precision.packed_scales)
    assert sf.shape == (tokens, groups, layer.wv_group_dim // gran)
    candidate = (q.float().reshape(tokens, groups, -1, gran) * sf[..., None]).reshape(original.shape)

    reference = rope_ref(original.float(), positions, cache, head_dim - rotary_dim, neox, True)
    case = f"tokens={tokens} heads={heads} dim={head_dim} neox={neox} group={gran}; profile selects {selected}"
    tolerance = TOLERANCES[("rope_cast", kernel)]
    # Check the rotated suffix separately so a large untouched prefix cannot
    # conceal an error in the actual rotation.
    for label, columns in (("prefix", slice(None, -rotary_dim)), ("inverse-rope", slice(-rotary_dim, None))):
        env.check("rope_cast", kernel, reference[..., columns], candidate[..., columns],
                  case=f"{case}; {label}", tolerance=tolerance)
    rounded = rope_ref(original, positions, cache, head_dim - rotary_dim, neox, True)
    _, sf_ref = per_token_cast_ref(rounded.flatten(1), gran, round_sf=True)
    env.check("rope_cast", kernel, sf_ref, sf.reshape(tokens, -1),
              case=f"{case}; dequantization scales", tolerance=tolerance)


@pytest.mark.kernel_role("deepseek_v4_1", "rope_cast", "triton_rope_cast")
@pytest.mark.parametrize("tokens", [1, 7])
@pytest.mark.parametrize("neox", [True, False])
def test_small_dsv4_rope_cast_triton_rope_cast(env, monkeypatch, tokens, neox):
    _run_rope_cast(env, monkeypatch, "triton_rope_cast", tokens, neox)


@pytest.mark.kernel_role("deepseek_v4_1", "rope_cast", "rotary+per_token_cast")
@pytest.mark.parametrize("tokens", [1, 7])
@pytest.mark.parametrize("neox", [True, False])
def test_small_dsv4_rope_cast_rotary_per_token_cast(env, monkeypatch, tokens, neox):
    _run_rope_cast(env, monkeypatch, "rotary+per_token_cast", tokens, neox)
