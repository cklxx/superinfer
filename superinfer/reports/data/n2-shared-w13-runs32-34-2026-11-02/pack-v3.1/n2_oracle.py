"""Untimed FP32 N2 oracle over original checkpoint-layout weights.

Inputs may be BF16, but projections, activation, routing and branch addition
remain FP32. This deliberately does NOT reproduce the kernels' BF16 rounding
points. Call outside graph capture/autocast, with TF32 disabled by the caller
(torch.set_float32_matmul_precision("highest") on CUDA). Do not pass Humming's
transformed/packed tensors. No router is run: supplied IDs/weights are fixed.
"""

import math

import torch

_KEYS = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _check_math(x):
    if x.ndim != 2 or not x.is_floating_point():
        raise ValueError("x must be floating [tokens, hidden]")
    if torch.is_autocast_enabled(x.device.type):
        raise ValueError("FP32 oracle must run outside autocast")
    if x.is_cuda and torch.backends.cuda.matmul.allow_tf32:
        raise ValueError("disable TF32 before calling the FP32 oracle")


def _scaled(values, scale):
    if scale.dtype != torch.uint8 or scale.device != values.device:
        raise ValueError("scales must be raw uint8 E8M0 on the weight device")
    if values.shape[-1] % 32 or scale.shape != (
        *values.shape[:-1],
        values.shape[-1] // 32,
    ):
        raise ValueError("expected one E8M0 scale per 32 K elements")
    if bool((scale == 255).any()):
        raise ValueError("E8M0 NaN scale is not a finite oracle weight")
    return values * torch.exp2(scale.float() - 127).repeat_interleave(32, -1)


def dequant_mxfp4(weight, scale):
    """Decode raw [..., K/2] E2M1 bytes, low nibble first, into FP32."""
    if weight.dtype != torch.uint8:
        raise ValueError("MXFP4 weights must be original uint8 checkpoint bytes")
    lut = torch.tensor(
        (*_E2M1, *(-v for v in _E2M1)), dtype=torch.float32, device=weight.device
    )
    values = torch.stack(
        (lut[(weight & 15).long()], lut[(weight >> 4).long()]), dim=-1
    ).flatten(-2)
    return _scaled(values, scale)


def dequant_mxfp8(weight, scale):
    """Decode original E4M3FN bytes with E8M0 scales, without repacking."""
    if weight.dtype not in (torch.uint8, torch.float8_e4m3fn):
        raise ValueError("MXFP8 weights must be uint8 or float8_e4m3fn")
    values = weight.view(torch.float8_e4m3fn).float()
    return _scaled(values, scale)


def clamped_swiglu(gate_up, *, limit=10.0):
    """Gate first, up second; upper-only gate clamp, symmetric up clamp."""
    if gate_up.dtype != torch.float32 or gate_up.shape[-1] % 2:
        raise ValueError("activation requires even-width FP32 gate/up values")
    if not math.isfinite(limit) or limit <= 0:
        raise ValueError("limit must be finite and positive")
    gate, up = gate_up.chunk(2, dim=-1)
    gate = gate.clamp(max=limit)
    up = up.clamp(min=-limit, max=limit)
    return gate / (1.0 + torch.exp(-gate)) * up


@torch.no_grad()
def shared_chain(x, w, s, w2, s2, *, limit=10.0):
    """FP32 shared W13 -> clamped SwiGLU -> W2, with no intermediate casts.

    Args:
        x: [tokens, hidden] actual layer input.
        w: Raw MXFP8 gate/up weights [2*intermediate, hidden].
        s: Raw E8M0 scales [2*intermediate, hidden/32].
        w2: Raw MXFP8 down weights [hidden, intermediate].
        s2: Raw E8M0 down scales [hidden, intermediate/32].
        limit: Gate/up clamp limit (N2 uses 10).

    Returns:
        FP32 [tokens, hidden] shared contribution, without router weighting.

    """
    _check_math(x)
    if w.ndim != 2 or w2.ndim != 2 or w.shape != (2 * w2.shape[1], x.shape[1]):
        raise ValueError("inconsistent shared gate/up/down shapes")
    if w2.shape[0] != x.shape[1] or w.device != x.device or w2.device != x.device:
        raise ValueError("shared output width/device must match x")
    up = x.float() @ dequant_mxfp8(w, s).T
    act = clamped_swiglu(up, limit=limit)
    return act @ dequant_mxfp8(w2, s2).T


@torch.no_grad()
def routed_chain(x, route_weights, route_ids, raw_routed, *, limit=10.0):
    """FP32 routed experts, summed in supplied top-k slot order.

    raw_routed uses make_random_weights' four keys: w13_weight [E,2I,H/2],
    w13_weight_scale [E,2I,H/32], w2_weight [E,H,I/2], and
    w2_weight_scale [E,H,I/32]. Only one selected expert is dequantized at a
    time. IDs may repeat; weights are neither normalized nor applied to x.
    """
    _check_math(x)
    if (
        route_ids.ndim != 2
        or route_ids.shape[0] != x.shape[0]
        or route_ids.shape[1] == 0
    ):
        raise ValueError("route_ids must be nonempty [tokens, top_k]")
    if route_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("route IDs must be int32/int64")
    if route_weights.shape != route_ids.shape or not route_weights.is_floating_point():
        raise ValueError("route_weights must be floating with the same shape as IDs")
    if route_weights.device != x.device or route_ids.device != x.device:
        raise ValueError("routes and x must be on the same device")
    w13, s13, w2, s2 = (raw_routed[key] for key in _KEYS)
    if w13.ndim != 3 or w2.ndim != 3:
        raise ValueError("routed weights must have an expert dimension")
    experts, _, packed_inter = w2.shape
    inter = 2 * packed_inter
    if w13.shape != (experts, 2 * inter, x.shape[1] // 2) or w2.shape[1] != x.shape[1]:
        raise ValueError("inconsistent routed gate/up/down shapes")
    if w13.device != x.device or w2.device != x.device:
        raise ValueError("routed weights and x must share a device")
    ids = route_ids.cpu().tolist()
    selected = {}
    for token, row in enumerate(ids):
        for slot, expert in enumerate(row):
            if not 0 <= expert < experts:
                raise ValueError("route ID outside raw expert weights")
            selected.setdefault(expert, []).append((token, slot))
    xf = x.float()
    partials = torch.empty(
        (*route_ids.shape, x.shape[1]), dtype=torch.float32, device=x.device
    )
    for expert, positions in selected.items():
        tokens, slots = zip(*positions)
        token_index = torch.tensor(tokens, dtype=torch.long, device=x.device)
        slot_index = torch.tensor(slots, dtype=torch.long, device=x.device)
        up = xf[token_index] @ dequant_mxfp4(w13[expert], s13[expert]).T
        act = clamped_swiglu(up, limit=limit)
        down = act @ dequant_mxfp4(w2[expert], s2[expert]).T
        partials[token_index, slot_index] = down
    out = torch.zeros_like(xf)
    weights = route_weights.float()
    for slot in range(route_ids.shape[1]):
        out.add_(partials[:, slot] * weights[:, slot, None])
    return out


@torch.no_grad()
def full_layer(x, route_weights, route_ids, raw_routed, shared_weights, *, limit=10.0):
    """FP32 routed + shared sum for one fixed layer input and actual routes.

    shared_weights is a mapping using the same four keys as raw_routed, but
    with 2-D raw MXFP8 matrices (no expert axis). Returns FP32 [tokens, hidden].
    This is rank-local: no TP all-reduce, residual, mHC or router recomputation.
    """
    routed = routed_chain(x, route_weights, route_ids, raw_routed, limit=limit)
    shared = shared_chain(x, *(shared_weights[key] for key in _KEYS), limit=limit)
    return routed + shared
