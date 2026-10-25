"""SM100 mega kernels through the engine's weight conversion and MoE/gate adapters.

The pinned SM90 profile selects grouped GEMMs and the unfused gate instead. These
tests call the SM100 option explicitly, after checking its actual architecture;
they do not substitute the already covered SM90 kernels. Mega-MoE uses a real
single-rank buffer with prescribed routing, isolating expert numerics from the
separate mega-gate test. No external source checkout is needed at test time.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import timedelta
from types import MethodType, SimpleNamespace

import pytest

from ._fixture import Tolerance, definitions, skip

pytestmark = pytest.mark.numerics

MLP = "deepinfer/model_executor/models/v4_modules/mlp.py"
TOLERANCES = {
    ("moe", "bf16_mega_moe"): Tolerance(
        2**-6,
        "BF16 intermediate/output rounding and fp32 reduction order across two GEMMs, SwiGLU and top-k combine",
    ),
    ("moe", "fp8_fp4_mega_moe"): Tolerance(
        2**-4,
        "same decoded FP8/FP4 inputs; internal E4M3 activation rounding boundaries plus BF16 GEMM/output rounding",
    ),
    ("gate", "bf16_mega_gate"): Tolerance(
        1e-4,
        "fp32 BF16-product reduction, sqrt-softplus and normalization; selected physical experts must match exactly",
    ),
}


def _require_mega(env, row, kernel):
    # The pinned DeepGEMM implementations assert arch_major == 10, not SM90+.
    if env.capability[0] != 10:
        skip(row, kernel, f"{kernel} requires SM100-class CUDA hardware; device is {env.label}", env.label)
    deep_gemm = env.require_deep_gemm(row, kernel)
    if not hasattr(deep_gemm, kernel):
        skip(row, kernel, f"installed deep_gemm does not export {kernel}", env.label)
    return deep_gemm


@contextmanager
def _single_rank_group(env, kernel, tmp_path):
    dist = env.torch.distributed
    if not dist.is_available():
        skip("moe", kernel, "torch.distributed is unavailable for the single-rank buffer", env.label)
    created = not dist.is_initialized()
    if created:
        if not dist.is_gloo_available():
            skip("moe", kernel, "Gloo is unavailable for the single-rank buffer's host barrier", env.label)
        # The buffer uses ordinary CUDA allocation at world_size=1; Gloo only
        # supplies the process-group identity and its host-side barrier.
        dist.init_process_group("gloo", init_method=(tmp_path / "mega-rendezvous").as_uri(),
                                rank=0, world_size=1, timeout=timedelta(seconds=30))
    try:
        if dist.get_world_size() != 1:
            skip("moe", kernel, "this numerics case requires a single-rank process group", env.label)
        yield dist.group.WORLD
    finally:
        if created:
            dist.destroy_process_group()


def _fp8_reference(torch, x):
    """Independent per-32 E4M3/UE8M0 storage model, returned as float32."""
    tiles = x.float().reshape(*x.shape[:-1], x.shape[-1] // 32, 32)
    scale = torch.exp2(torch.ceil(torch.log2(tiles.abs().amax(-1).clamp_min(1e-4) / 448)))
    values = (tiles / scale[..., None]).to(torch.float8_e4m3fn).float()
    return (values * scale[..., None]).reshape(x.shape)


def _decode_fp4(torch, packed, scales):
    """Decode E2M1 nibbles independently of DeepGEMM's packing helpers."""
    codes = torch.stack((packed.to(torch.int32) & 15, (packed.to(torch.int32) >> 4) & 15), -1)
    lut = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=packed.device)
    values = lut[codes & 7] * torch.where(codes & 8 != 0, -1.0, 1.0)
    return values.flatten(-2) * scales.repeat_interleave(32, -1)


def _expert_weights(env, deep_gemm, weight, mma):
    torch = env.torch
    if mma == "bf16xbf16":
        return torch.nn.Parameter(weight.clone(), requires_grad=False), weight.float()
    from deep_gemm.utils import per_token_cast_to_fp4, per_token_cast_to_fp8

    cast = per_token_cast_to_fp4 if mma == "fp8xfp4" else per_token_cast_to_fp8
    quantized, scales, references = [], [], []
    for expert in weight:
        q, sf = cast(expert, use_ue8m0=True, gran_k=32)
        quantized.append(q)
        scales.append(sf)
        references.append(_decode_fp4(torch, q, sf) if mma == "fp8xfp4"
                          else q.float() * sf.repeat_interleave(32, -1))
    groups, n, k = weight.shape
    parameter = torch.nn.Parameter(torch.stack(quantized), requires_grad=False)
    parameter.sf = deep_gemm.transform_sf_into_required_layout(
        torch.stack(scales), n, k, recipe=(1, 32), num_groups=groups,
    )
    return parameter, torch.stack(references)


def _moe_reference(torch, x, first, second, indices, weights, clamp, fp8):
    result = torch.zeros_like(x, dtype=torch.float32)
    for expert in range(first.shape[0]):
        tokens, slots = (indices == expert).nonzero(as_tuple=True)
        if tokens.numel() == 0:
            continue
        # The fused kernel stores first-GEMM results as BF16 before SwiGLU,
        # and weights activations before the second GEMM.
        gate, up = (x[tokens].float() @ first[expert].T).to(torch.bfloat16).float().chunk(2, -1)
        activated = torch.nn.functional.silu(gate.clamp(max=clamp)) * up.clamp(-clamp, clamp)
        activated *= weights[tokens, slots, None]
        activated = _fp8_reference(torch, activated) if fp8 else activated.to(torch.bfloat16).float()
        contribution = (activated @ second[expert].T).to(torch.bfloat16).float()
        result.index_add_(0, tokens, contribution)
    return result


def _run_mega_moe(env, monkeypatch, tmp_path, mma, kernel):
    deep_gemm = _require_mega(env, "moe", kernel)
    torch = env.torch
    tokens, hidden, intermediate, experts, topk, clamp = 11, 256, 256, 4, 2, 0.75
    selected = env.kernel("moe", mma=mma, within_nvl=True)
    adapter = definitions(
        monkeypatch, MLP,
        {"_convert_mega_moe_weight", "DeepseekMoE.post_load_weights", "DeepseekMoE._weight_and_sf",
         "DeepseekMoE.mega_moe_forward", "DeepseekMoE.shared_forward"},
        torch=torch, nn=torch.nn, deep_gemm=deep_gemm,
    )
    x = env.randn((tokens, hidden), 301, torch.bfloat16)
    first = env.randn((experts, 2 * intermediate, hidden), 302, torch.bfloat16, scale=hidden**-0.5)
    second = env.randn((experts, hidden, intermediate), 303, torch.bfloat16, scale=intermediate**-0.5)
    first, first_ref = _expert_weights(env, deep_gemm, first, mma)
    second, second_ref = _expert_weights(env, deep_gemm, second, mma)
    scores = env.randn((tokens, experts), 304)
    scores[:, -1] = -torch.inf  # Leave an expert empty, including its receive counter.
    chosen, indices = scores.topk(topk, -1)
    weights = chosen.softmax(-1) * 1.7
    indices[3, 0], weights[3, 0] = -1, 0  # Partially routed token.
    indices[5], weights[5] = -1, 0  # Completely masked token must produce zero.
    initial_counts = torch.arange(experts, dtype=torch.int32, device=env.device)
    counts = initial_counts.clone()

    def prescribed_gate(_hidden, _metadata, out):
        out[0].copy_(indices)
        out[1].copy_(weights)
        return out

    fp8 = mma != "bf16xbf16"
    state = SimpleNamespace(
        use_mega_moe=True, use_fp8_act=fp8, fuse_shared=False, has_shared=False,
        hidden_size=hidden, gate_up_proj_weight=first, down_proj_weight=second,
        mega_moe_func=getattr(deep_gemm, kernel), activation_type="swiglu", swiglu_clamp_value=clamp,
        gate_forward=prescribed_gate, _eplb_layer=lambda: SimpleNamespace(expert_count=counts),
    )
    state._weight_and_sf = MethodType(adapter._weight_and_sf, state)
    state.shared_forward = MethodType(adapter.shared_forward, state)
    adapter.post_load_weights(state)
    with _single_rank_group(env, kernel, tmp_path) as group:
        buffer = deep_gemm.SymmBuffer(group, experts, tokens, topk, hidden, intermediate,
                                     num_shared_experts=0, mma_type=mma, activation="swiglu")
        state.sym_buffer = buffer
        try:
            if fp8:
                from deep_gemm.utils import per_token_cast_to_fp8

                values, scales = per_token_cast_to_fp8(x, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
                buffer.x[:tokens].copy_(values)
                buffer.x_sf[:tokens].copy_(scales)
                hidden_input = (buffer.x[:tokens], buffer.x_sf[:tokens])
                unpacked = torch.exp2(scales.contiguous().view(torch.uint8).float() - 127)
                x_ref = values.float() * unpacked.repeat_interleave(32, -1)
            else:
                hidden_input, x_ref = x, x.float()
            reference = _moe_reference(torch, x_ref, first_ref, second_ref, indices, weights, clamp, fp8)
            candidate = adapter.mega_moe_forward(state, hidden_input, x, SimpleNamespace())
            env.check("moe", kernel, reference, candidate,
                      case=f"{mma}, 1 rank, 11 tokens, 4 experts, top2, clamp={clamp}, selected={selected}",
                      tolerance=TOLERANCES[("moe", kernel)])
            assert torch.equal(candidate[5], torch.zeros_like(candidate[5])), "masked token received expert output"
            expected_counts = torch.bincount(indices[indices >= 0], minlength=experts).to(torch.int32)
            assert torch.equal(counts, initial_counts + expected_counts), "expert receive counters differ from routing"
        finally:
            torch.cuda.synchronize()
            buffer.destroy()


@pytest.mark.kernel_role("deepseek_v4_1", "moe", "bf16_mega_moe")
def test_moe_dsv4_moe_bf16_mega_moe(env, monkeypatch, tmp_path):
    _run_mega_moe(env, monkeypatch, tmp_path, "bf16xbf16", "bf16_mega_moe")


@pytest.mark.kernel_role("deepseek_v4_1", "moe", "fp8_fp4_mega_moe")
@pytest.mark.parametrize("mma", ["fp8xfp4", "fp8xfp8"])
def test_moe_dsv4_moe_fp8_fp4_mega_moe(env, monkeypatch, tmp_path, mma):
    _run_mega_moe(env, monkeypatch, tmp_path, mma, "fp8_fp4_mega_moe")


@pytest.mark.kernel_role("deepseek_v4_1", "gate", "bf16_mega_gate")
def test_moe_dsv4_gate_bf16_mega_gate(env, monkeypatch):
    kernel = "bf16_mega_gate"
    deep_gemm = _require_mega(env, "gate", kernel)
    torch = env.torch
    tokens, hidden, experts, topk, scaling = 17, 1024, 128, 6, 2.5
    adapter = definitions(monkeypatch, MLP, {"DeepseekMoE.gate_forward"}, torch=torch,
                          deep_gemm=deep_gemm, envs=SimpleNamespace(DEEPINFER_FORCE_IMBALANCE_RATIO=0))
    x = env.randn((tokens, hidden), 311, torch.bfloat16)
    weight = env.randn((experts, hidden), 312, torch.bfloat16, scale=hidden**-0.5)
    bias = env.randn((experts,), 313, scale=0.1)
    image_bias = env.randn((experts,), 314, scale=0.25)
    valid = torch.arange(tokens, device=env.device) != 5
    images = torch.arange(tokens, device=env.device) % 3 == 0
    # A non-identity physical map exposes adapters that lose EPLB remapping.
    physical = torch.arange(experts - 1, -1, -1, dtype=torch.int32, device=env.device)[:, None].contiguous()
    eplb = SimpleNamespace(logical_to_physical_map=physical,
                           logical_count=torch.ones(experts, dtype=torch.int32, device=env.device))
    state = SimpleNamespace(ep_size=1, ep_rank=0, num_topk=topk, routed_scaling_factor=scaling,
                            scoring_func="sqrtsoftplus", e_score_correction_bias=bias,
                            e_score_correction_bias_vl=image_bias, use_mega_gate=True,
                            gate=SimpleNamespace(weight=weight), _eplb_layer=lambda: eplb)
    metadata = SimpleNamespace(is_prompt=False, gate_force_random=None,
                               valid_token_mask=valid, images_seq_mask=images)
    output = (torch.empty((tokens, topk), dtype=torch.int64, device=env.device),
              torch.empty((tokens, topk), dtype=torch.float32, device=env.device))
    indices, weights = adapter.gate_forward(state, x, metadata, out=output)
    scores = torch.nn.functional.softplus(x.float() @ weight.float().T).sqrt()
    ranking = scores + torch.where(images[:, None], image_bias, bias)
    logical = ranking.topk(topk, -1).indices
    reference_indices = physical[:, 0].long()[logical]
    reference = scores.gather(1, logical)
    reference = reference / reference.sum(-1, keepdim=True) * scaling
    assert torch.equal(indices[~valid], torch.full_like(indices[~valid], -1)), "masked token was routed"
    assert torch.equal(weights[~valid], torch.zeros_like(weights[~valid])), "masked token has nonzero weights"
    order, ref_order = indices[valid].argsort(-1), reference_indices[valid].argsort(-1)
    assert torch.equal(indices[valid].gather(1, order), reference_indices[valid].gather(1, ref_order)), \
        "mega gate selected different physical experts"
    env.check("gate", kernel, reference[valid].gather(1, ref_order), weights[valid].gather(1, order),
              case=f"17 tokens, top6/128, image bias, masked token, EPLB permutation; selected={env.kernel('gate')}",
              tolerance=TOLERANCES[("gate", kernel)])
