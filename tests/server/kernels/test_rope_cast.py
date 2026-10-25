"""The `rope_cast` role: the table picks `triton_rope_cast` on SM90, and its entry point matches the numpy reference.

The device tests run only with SUPERINFER_RUN_GPU=1, a CUDA device and Triton; the command is in
docs/kernel-matrix-v41.md.
"""

from __future__ import annotations

import importlib.util
import os

import pytest

from deepinfer.platform import build_profile, platform_facts

ROTARY = 64
NOPE = 448
GROUP = 128

_DEVICE = (
    os.environ.get("SUPERINFER_RUN_GPU") == "1"
    and all(importlib.util.find_spec(name) is not None for name in ("torch", "triton"))
)
if _DEVICE:
    import torch

    _DEVICE = torch.cuda.is_available()
device = pytest.mark.skipif(not _DEVICE, reason="needs a device: set SUPERINFER_RUN_GPU=1 with CUDA and Triton")


def test_rope_cast_resolves_to_the_triton_kernel_on_sm90_only_with_the_build_capability():
    caps = platform_facts("sm90").capabilities
    assert build_profile("sm90", capabilities=caps | {"triton_fused_small"}).kernels["rope_cast"] == "triton_rope_cast"
    assert build_profile("sm90", capabilities=caps).kernels["rope_cast"] == "rotary+per_token_cast"


def _inputs(tokens: int, heads: int = 64):
    torch.manual_seed(tokens)
    inv_freq = 1.0 / (10000 ** (torch.arange(0, ROTARY, 2, device="cuda").float() / ROTARY))
    freqs = torch.outer(torch.arange(65536, device="cuda").float(), inv_freq)
    cache = torch.cat([freqs.cos(), freqs.sin()], dim=-1).contiguous()
    x = torch.randn(tokens, heads, NOPE + ROTARY, device="cuda").bfloat16()
    positions = torch.randint(0, 65536, (tokens,), device="cuda", dtype=torch.int64)
    return x, positions, cache, (x.float().cpu().numpy(), positions.cpu().numpy(), cache.cpu().numpy())


@device
@pytest.mark.gpu
@pytest.mark.numerics
def test_rope_cast_bf16_before_the_cast_matches_the_numpy_reference():
    import numpy as np

    from superinfer.kernels.fused import norm_rope_cast
    from superinfer.kernels.fused.reference import inv_rope_fp8_quant_np

    for tokens in (1, 7, 128):
        x, positions, cache, host = _inputs(tokens)
        y = norm_rope_cast(x, positions, cache, offset=NOPE, neox=False, conjugate=True).float().cpu().numpy()
        ref = inv_rope_fp8_quant_np(*host, nope_dim=NOPE)
        # 1e-3 absolute, or one bf16 ulp of the reference: fp32 FMA order can flip the bf16 rounding of a tie
        ulp = np.exp2(np.floor(np.log2(np.maximum(np.abs(ref), 2.0**-126))) - 7)
        assert (np.abs(y - ref) <= np.maximum(1e-3, ulp)).all(), tokens


@device
@pytest.mark.gpu
@pytest.mark.numerics
def test_rope_cast_fp8_and_scales_match_the_numpy_reference_and_other_calls_are_rejected():
    import numpy as np

    from superinfer.kernels.fused import norm_rope_cast
    from superinfer.kernels.fused.reference import inv_rope_fp8_quant_np

    for tokens in (1, 7, 128):
        x, positions, cache, host = _inputs(tokens)
        q, sf = norm_rope_cast(x, positions, cache, offset=NOPE, neox=False, conjugate=True, group=GROUP)
        q_ref, sf_ref = inv_rope_fp8_quant_np(*host, nope_dim=NOPE, group=GROUP)
        assert q.shape == q_ref.shape and q.dtype == torch.float8_e4m3fn and q.is_contiguous()
        assert sf.shape == sf_ref.shape and sf.stride() == (1, (tokens + 3) // 4 * 4)  # TMA-aligned column-major
        sf = sf.cpu().numpy()
        assert (np.abs(sf - sf_ref) <= 1e-3 * sf_ref).all()
        # one e4m3 step of the reference value, the most a one-ulp bf16 flip upstream of the cast can move it
        step = np.exp2(np.maximum(np.floor(np.log2(np.maximum(np.abs(q_ref), 2.0**-6))), -6) - 3)
        assert (np.abs(q.float().cpu().numpy() - q_ref) <= step).all()
    with pytest.raises(ValueError):
        norm_rope_cast(x, positions, cache, conjugate=True, group=GROUP)  # NeoX pairs: not the V4.1 role
