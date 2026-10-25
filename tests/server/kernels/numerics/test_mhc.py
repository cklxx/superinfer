"""mhc: the unfused SM90 hyper-connection path, `mhc_ops.mhc_prenorm_gemm` + `mhc_modeling.mhc_pre_big_fuse` +
`mhc_ops.mhc_post` (tile_kernels.mhc fed by DeepGEMM's TF32 prenorm GEMM)."""

from __future__ import annotations

import pytest

from ._fixture import definitions, no_runner, skip

pytestmark = pytest.mark.numerics

TOKENS, MULT, HIDDEN = 29, 4, 512
MULT3 = MULT * (2 + MULT)
RMS_EPS, PRE_EPS, SINKHORN_EPS, POST_MULT, SINKHORN_REPEAT = 1e-6, 1e-6, 1e-6, 2.0, 20


def tf32_double(torch):
    """fp32 split-K partials with deep_gemm.tf32_hc_prenorm_gemm's contract, for devices without DeepGEMM."""

    def tf32_hc_prenorm_gemm(x, fn, out, sqr_sum, num_splits=None):
        splits = num_splits or 1
        chunk = x.shape[1] // splits
        for i in range(splits):
            xs, fs = x[:, i * chunk:(i + 1) * chunk].float(), fn[:, i * chunk:(i + 1) * chunk]
            (out[i] if num_splits else out).copy_(xs @ fs.T)
            (sqr_sum[i] if num_splits else sqr_sum).copy_(xs.square().sum(-1))

    return tf32_hc_prenorm_gemm


def mhc(env, monkeypatch, row: str, *, require_gemm: bool):
    """The engine's mhc functions, with DeepGEMM's prenorm GEMM when importable, else the fp32 double."""
    kernel = env.kernel("mhc")
    if kernel != "tile_kernels.mhc":
        no_runner(env, "mhc", kernel)
    torch = env.torch
    if require_gemm:
        deep_gemm = env.require_deep_gemm(row, "tf32_hc_prenorm_gemm")
    else:
        try:
            import deep_gemm
        except ImportError:
            deep_gemm = None
    gemm = deep_gemm.tf32_hc_prenorm_gemm if deep_gemm else tf32_double(torch)
    source = "deep_gemm.tf32_hc_prenorm_gemm" if deep_gemm else "fp32 torch prenorm partials (no deep_gemm)"
    try:
        from tile_kernels.config import is_ascend
        from tile_kernels.mhc.post_kernel import mhc_post_fwd
        from tile_kernels.mhc.pre_big_fuse_kernel import mhc_pre_big_fuse_fwd
    except ImportError as exc:
        skip(row, kernel, f"tile_kernels is not importable ({exc})", env.label)
    ops = definitions(monkeypatch, "deepinfer/model_executor/models/v4_modules/mhc_ops.py",
                      {"N_SPLITS_ASCEND", "N_SPLITS_CUDA", "default_n_splits", "mhc_prenorm_gemm", "mhc_post"},
                      torch=torch, tf32_hc_prenorm_gemm=gemm, is_ascend=is_ascend, mhc_post_fwd=mhc_post_fwd)
    modeling = definitions(monkeypatch, "deepinfer/model_executor/models/v4_modules/mhc_modeling.py", {"mhc_pre_big_fuse"},
                           torch=torch, default_n_splits=ops.default_n_splits, mhc_prenorm_gemm=ops.mhc_prenorm_gemm,
                           mhc_pre_big_fuse_fwd=mhc_pre_big_fuse_fwd)
    return kernel, ops, modeling, source


def inputs(env):
    torch = env.torch
    residual = env.randn((1, TOKENS, MULT, HIDDEN), 1, torch.bfloat16)
    fn = env.randn((MULT3, MULT * HIDDEN), 2, scale=(MULT * HIDDEN) ** -0.5)
    scale = env.randn((3,), 3, scale=0.5).abs() + 0.5
    base = env.randn((MULT3,), 4, scale=0.5)
    return residual, fn, scale, base


def reference_pre(torch, residual, fn, scale, base):
    """fp32: RMS-normalised mixes, sigmoid pre/post mixes, Sinkhorn-normalised residual mix, mixed input."""
    x = residual[0].float()
    flat = x.reshape(TOKENS, MULT * HIDDEN)
    mixes = (flat @ fn.T) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + RMS_EPS)
    scales = torch.cat([scale[0].expand(MULT), scale[1].expand(MULT), scale[2].expand(MULT * MULT)])
    mixes = mixes * scales + base
    pre = mixes[:, :MULT].sigmoid() + PRE_EPS
    post = mixes[:, MULT:2 * MULT].sigmoid() * POST_MULT
    comb = mixes[:, 2 * MULT:].reshape(TOKENS, MULT, MULT).softmax(-1) + SINKHORN_EPS
    comb = comb / (comb.sum(-2, keepdim=True) + SINKHORN_EPS)
    for _ in range(SINKHORN_REPEAT - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + SINKHORN_EPS)
        comb = comb / (comb.sum(-2, keepdim=True) + SINKHORN_EPS)
    layer_input = (x * pre[..., None]).sum(-2)
    return post[..., None], comb, layer_input


def test_mhc_prenorm_gemm(env, monkeypatch):
    _, ops, _, _ = mhc(env, monkeypatch, "mhc.prenorm_gemm", require_gemm=True)
    residual, fn, _, _ = inputs(env)
    out_mul, sqr_sum = ops.mhc_prenorm_gemm(residual[0], fn, ops.default_n_splits())
    flat = residual[0].float().reshape(TOKENS, MULT * HIDDEN)
    env.check("mhc.prenorm_gemm", "tf32_hc_prenorm_gemm", flat @ fn.T, out_mul.sum(0).reshape(TOKENS, MULT3),
              case=f"m={TOKENS} n={MULT3} k={MULT * HIDDEN} splits={out_mul.shape[0]}")
    env.check("mhc.prenorm_gemm", "tf32_hc_prenorm_gemm", flat.square().sum(-1), sqr_sum.sum(0).reshape(TOKENS),
              case="sum of squares")


def test_mhc_pre(env, monkeypatch):
    kernel, _, modeling, source = mhc(env, monkeypatch, "mhc.pre", require_gemm=False)
    torch = env.torch
    residual, fn, scale, base = inputs(env)
    post, comb, layer_input = modeling.mhc_pre_big_fuse(residual, fn, scale, base, RMS_EPS, PRE_EPS, SINKHORN_EPS,
                                                        POST_MULT, SINKHORN_REPEAT)
    ref_post, ref_comb, ref_input = reference_pre(torch, residual, fn, scale, base)
    case = f"tokens={TOKENS} mult={MULT} hidden={HIDDEN} sinkhorn={SINKHORN_REPEAT}; {source}"
    env.check("mhc.pre", kernel, ref_post, post[0], case="post mix; " + case)
    env.check("mhc.pre", kernel, ref_comb, comb[0], case="comb mix; " + case)
    env.check("mhc.pre", kernel, ref_input, layer_input[0], case="layer input; " + case)


def test_mhc_post(env, monkeypatch):
    kernel, ops, _, _ = mhc(env, monkeypatch, "mhc.post", require_gemm=False)
    torch = env.torch
    residual, _, _, _ = inputs(env)
    x = env.randn((1, TOKENS, HIDDEN), 5, torch.bfloat16)
    post = env.randn((1, TOKENS, MULT, 1), 6).sigmoid() * POST_MULT
    comb = env.randn((1, TOKENS, MULT, MULT), 7).softmax(-1)
    out = ops.mhc_post(x, residual, post, comb)
    reference = x.float()[:, :, None, :] * post + torch.einsum("abmn,abmc->abnc", comb, residual.float())
    env.check("mhc.post", kernel, reference, out, case=f"tokens={TOKENS} mult={MULT} hidden={HIDDEN}")
