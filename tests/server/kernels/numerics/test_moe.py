"""moe: routed-expert grouped GEMM through `mlp._grouped_gemm`, weights packed by `mlp.process_moe_weight`."""

from __future__ import annotations

import pytest

from ._fixture import definitions, no_runner

pytestmark = pytest.mark.numerics

EXPERTS, N, K = 4, 256, 512
RUNNERS = {"m_grouped_bf16_gemm_nt_contiguous": "bf16xbf16", "m_grouped_fp8_fp4_gemm_nt_contiguous": "fp8xfp8"}


@pytest.mark.parametrize("mma", ["bf16xbf16", "fp8xfp8"])
def test_moe_grouped_gemm(env, monkeypatch, mma):
    kernel = env.kernel("moe", mma=mma, within_nvl=False)
    if RUNNERS.get(kernel) != mma:
        no_runner(env, "moe", kernel)
    torch = env.torch
    deep_gemm = env.require_deep_gemm("moe", kernel)
    import tile_kernels

    granularity = env.profile.precision.granularity
    mlp = definitions(monkeypatch, "deepinfer/model_executor/models/v4_modules/mlp.py", {"process_moe_weight", "_grouped_gemm"},
                      torch=torch, nn=torch.nn, deep_gemm=deep_gemm, tile_kernels=tile_kernels, PLATFORM=env.platform,
                      get_fp8_casting_granularity=lambda: granularity)
    # Same alignment DeepseekMoE sets before the first grouped GEMM.
    alignment = deep_gemm.get_theoretical_mk_alignment_for_contiguous_layout()
    deep_gemm.set_mk_alignment_for_contiguous_layout(alignment)

    # Rows per expert, each group padded to the alignment; psum holds start-of-group + valid rows.
    g = env.gen(1)
    counts = [int(c) for c in torch.randint(alignment // 2, 2 * alignment, (EXPERTS,), generator=g)]
    counts[1] = 0  # an expert that receives no token
    starts, psum, valid, m = [], [], [], 0
    for c in counts:
        starts.append(m)
        psum.append(m + c)
        valid.extend(range(m, m + c))
        m += (c + alignment - 1) // alignment * alignment
    psum_t = torch.tensor(psum, dtype=torch.int32, device=env.device)
    a = env.randn((m, K), 2, torch.bfloat16)
    w = env.randn((EXPERTS, N, K), 3, torch.bfloat16, scale=K**-0.5)
    hf = w.mT.reshape(EXPERTS * K, N).contiguous()  # HF storage: [experts * k, n]

    if mma == "bf16xbf16":
        a_in, a_ref = a, a.float()
        w_in, w_ref = mlp.process_moe_weight(hf, n_experts=EXPERTS), w.float()
    else:
        tiles = hf.float().reshape(EXPERTS * K // granularity, granularity, N // granularity, granularity)
        sf = tiles.abs().amax(dim=(1, 3)).clamp_min(1e-30) / 448.0
        hf_q = (tiles / sf[:, None, :, None]).to(torch.float8_e4m3fn).reshape(EXPERTS * K, N)
        hf_q.sf = sf
        w_ref = (hf_q.float().reshape(tiles.shape) * sf[:, None, :, None]).reshape(EXPERTS, K, N).mT
        packed = mlp.process_moe_weight(hf_q, n_experts=EXPERTS)
        w_in = (packed, packed.sf)
        # Activations as the engine casts them (`get_fp8_cast_params` under this profile).
        a_in = tile_kernels.quant.per_token_cast(a, fmt="e4m3", num_per_channels=granularity, round_sf=True,
                                                 use_packed_ue8m0=env.profile.precision.packed_scales,
                                                 use_tma_aligned_col_major_sf=True)
        values, scales = a_in
        a_ref = (values.float().reshape(m, K // granularity, granularity) * scales.float()[..., None]).reshape(m, K)

    out = torch.zeros((m, N), dtype=torch.bfloat16, device=env.device)
    mlp._grouped_gemm(a_in, w_in, out, psum_t, sum(counts) // EXPERTS, mma != "bf16xbf16", False)
    reference = torch.zeros((m, N), dtype=torch.float32, device=env.device)
    for e, (start, c) in enumerate(zip(starts, counts, strict=True)):
        reference[start:start + c] = a_ref[start:start + c] @ w_ref[e].T
    rows = torch.tensor(valid, device=env.device)
    env.check("moe", kernel, reference[rows], out[rows], case=f"{mma} experts={EXPERTS} rows={counts} n={N} k={K}")
