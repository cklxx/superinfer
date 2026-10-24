"""absorb_einsum: the MLA output absorb `bhr,hdr->bhd`, set up by `V4AttentionBase._init_wv_o_proj` from the FP8
block-scaled Wv checkpoint weight and run by `V4AttentionBase._wv_and_o_proj`."""

from __future__ import annotations

import types

import pytest

from ._fixture import definitions, no_runner

pytestmark = pytest.mark.numerics

TOKENS, GROUPS, O_DIM, GROUP_DIM = 23, 4, 256, 512


class Identity:
    """Stands in for `out_proj`: the projection after the absorb belongs to the dense GEMM, not this role."""

    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, x):
        return x


def test_absorb_einsum(env, monkeypatch):
    kernel = env.kernel("absorb_einsum")
    if kernel != "torch_bf16_einsum":
        no_runner(env, "absorb_einsum", kernel)
    torch = env.torch
    gran = env.profile.precision.granularity
    attn = definitions(monkeypatch, "deepinfer/model_executor/models/v4_modules/attn.py",
                       {"V4AttentionBase._init_wv_o_proj", "V4AttentionBase._wv_and_o_proj"},
                       torch=torch, nn=torch.nn, PLATFORM=env.platform, ReplicatedLinear=Identity,
                       get_fp8_casting_granularity=lambda: gran)

    # Checkpoint Wv: FP8 E4M3 with one fp32 scale per gran x gran block (non power-of-two, as requantized for SM90).
    w = env.randn((GROUPS * O_DIM, GROUP_DIM), 1, scale=GROUP_DIM**-0.5)
    tiles = w.reshape(GROUPS * O_DIM // gran, gran, GROUP_DIM // gran, gran)
    sf = tiles.abs().amax(dim=(1, 3)) / 448.0
    weight = (tiles / sf[:, None, :, None]).to(torch.float8_e4m3fn).reshape(GROUPS * O_DIM, GROUP_DIM)
    weight.sf = sf
    w_ref = (weight.float().reshape(tiles.shape) * sf[:, None, :, None]).reshape(GROUPS, O_DIM, GROUP_DIM)

    layer = types.SimpleNamespace(n_wv_group=GROUPS, o_head_dim=O_DIM, wv_group_dim=GROUP_DIM, qk_rope_head_dim=64,
                                  use_fused_norm_rope_attn_rope_cast=False, rotary_emb=lambda *args, **kwargs: None)
    module = types.SimpleNamespace(Wv=types.SimpleNamespace(weight=weight), out_proj=types.SimpleNamespace(weight=None))
    attn._init_wv_o_proj(layer, module, types.SimpleNamespace(hidden_size=1024))
    context = env.randn((TOKENS, GROUPS * GROUP_DIM), 2, torch.bfloat16)
    out = attn._wv_and_o_proj(layer, context, None)

    reference = torch.einsum("bhr,hdr->bhd", context.float().reshape(TOKENS, GROUPS, GROUP_DIM), w_ref)
    env.check("absorb_einsum", kernel, reference.flatten(1), out,
              case=f"tokens={TOKENS} groups={GROUPS} o_dim={O_DIM} group_dim={GROUP_DIM} fp8 Wv {gran}x{gran} fp32 sf")
