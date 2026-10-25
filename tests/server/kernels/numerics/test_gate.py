"""gate: router GEMM (`linear.bf16_gemm_nt`, fp32 out) and top-k routing (`tile_kernels.moe.moe_topk_gate`)."""

from __future__ import annotations

import pytest

from ._fixture import definitions, no_runner, skip

pytestmark = pytest.mark.numerics

TOKENS, HIDDEN, EXPERTS, TOPK, SCALING = 37, 1024, 256, 8, 2.5


def stages(env) -> list[str]:
    kernel = env.kernel("gate")
    if kernel != "bf16_gemm_nt+moe_topk_gate":
        no_runner(env, "gate", kernel)
    return kernel.split("+")


def test_gate_gemm(env, monkeypatch):
    kernel = stages(env)[0]
    torch = env.torch
    deep_gemm = env.require_deep_gemm("gate.gemm", kernel)
    linear = definitions(monkeypatch, "deepinfer/model_executor/layers/linear.py", {"bf16_gemm_nt"},
                         deep_gemm=deep_gemm, torch=torch)
    x = env.randn((TOKENS, HIDDEN), 1, torch.bfloat16)
    w = env.randn((EXPERTS, HIDDEN), 2, torch.bfloat16, scale=HIDDEN**-0.5)
    out = torch.empty((TOKENS, EXPERTS), dtype=torch.float32, device=env.device)
    linear.bf16_gemm_nt(x, w, out)
    env.check("gate.gemm", kernel, x.float() @ w.float().T, out, case=f"m={TOKENS} n={EXPERTS} k={HIDDEN} fp32 out")


def test_gate_topk(env):
    kernel = stages(env)[1]
    torch = env.torch
    try:
        from tile_kernels.moe import moe_topk_gate
    except ImportError as exc:
        skip("gate.topk", kernel, f"tile_kernels is not importable ({exc})", env.label)
    logits = env.randn((TOKENS, EXPERTS), 3)
    bias = env.randn((EXPERTS,), 4, scale=0.1)
    mask = torch.ones(TOKENS, dtype=torch.bool, device=env.device)
    mask[5] = False  # a padding token routes nowhere
    # The EPLB identity map the engine passes when no expert is replicated.
    to_physical = torch.arange(EXPERTS, dtype=torch.int32, device=env.device)[:, None].contiguous()
    count = torch.ones(EXPERTS, dtype=torch.int32, device=env.device)
    idx, weights = moe_topk_gate(logits, num_topk=TOPK, use_shared_as_routed=False, num_shared_experts=0,
                                 routed_scaling_factor=SCALING, ep_rank=0, mask=mask, bias=bias,
                                 to_physical_map=to_physical, logical_count=count, scoring_func="sqrtsoftplus")

    scores = torch.nn.functional.softplus(logits).sqrt()
    ref_idx = (scores + bias).topk(TOPK, dim=-1).indices
    picked = scores.gather(1, ref_idx)
    ref_weights = picked / picked.sum(-1, keepdim=True) * SCALING
    routed = mask.nonzero().squeeze(1)
    assert (idx[~mask] == -1).all() and (weights[~mask] == 0).all(), "masked token was routed"
    order, ref_order = idx[routed].argsort(-1), ref_idx[routed].argsort(-1)
    mismatched = (idx[routed].gather(1, order) != ref_idx[routed].gather(1, ref_order)).any(-1).sum().item()
    if mismatched:
        env.check("gate.topk", kernel, ref_weights[routed], torch.full_like(ref_weights[routed], torch.inf),
                  case=f"{mismatched} tokens chose a different expert set")
    env.check("gate.topk", kernel, ref_weights[routed].gather(1, ref_order), weights[routed].gather(1, order),
              case=f"tokens={TOKENS} experts={EXPERTS} topk={TOPK} sqrtsoftplus, 1 masked")
