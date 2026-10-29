# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Our V4.1 routed-expert kernel (moe_gemm.cu) behind the bench's --ours hook.

    PYTHONPATH=superinfer/kernels/moe_gemm \
        python superinfer/bench/moe_gemm_bench.py --ours moe_gemm:make_ours

``make_ours`` repacks the rank-local checkpoint tensors once (fragment order,
see mxfp4_tile.cuh), JIT-builds the extension for sm_90a and sm_89, and
returns the bench's ``fn(hidden_states, topk_weights, topk_ids, out)``.

Env knobs: SI_MOE_CHUNK13 (W13 K chunk per CTA, 1280), SI_MOE_TILES2 (W2
16-row tiles per warp, 2), SI_MOE_W13_MINB / SI_MOE_W2_MINB (launch-bounds
min CTAs per SM, 2), SI_MOE_PDL=0 (launch W2 without programmatic dependency).

v2 (``make_ours_v2``, moe_gemm_v2.cu): one persistent launch. Knobs:
SI_MOE_STAGES (ring depth, 4), SI_MOE_GROUPS (consumer groups, 2),
SI_MOE_GRID (CTAs; default SMs x occupancy), SI_MOE_STAMPS=1 (per-CTA
counters for v2_stamps.py), SI_MOE_NOCOMPUTE=1 (diagnostic: stream and
sync only, outputs are wrong).
"""

import os

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
TILE_ROWS, STEP_K, WARPS = 16, 64, 8
# Build knobs, also passed to moe_gemm.cu as -D flags.
KNOBS = {
    name: int(os.environ.get(f"SI_MOE_{name[3:]}", default))
    for name, default in (
        ("SI_CHUNK13", 1280),
        ("SI_TILES2", 2),
        ("SI_W13_MINB", 2),
        ("SI_W2_MINB", 2),
        ("SI_STAMPS", 0),
    )
}
PDL = os.environ.get("SI_MOE_PDL", "1") != "0"
CHUNK13 = KNOBS["SI_CHUNK13"]
TILES2 = KNOBS["SI_TILES2"]
ROWS2 = WARPS * TILES2 * TILE_ROWS
MAX_SLOTS, MAX_TOKENS = 64, 8
# Bit of the sign and lowest magnitude bit of each A register a0..a3.
SIGN_BIT = (15, 12, 13, 14)
MAG_BIT = (9, 6, 3, 0)

_ext = None


def load_extension():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load

        _ext = load(
            name="superinfer_moe_gemm_" + "_".join(map(str, KNOBS.values())),
            sources=[os.path.join(HERE, "moe_gemm.cu")],
            extra_cuda_cflags=[
                "-O3",
                "-gencode=arch=compute_90a,code=sm_90a",
                "-gencode=arch=compute_89,code=sm_89",
                *(f"-D{k}={v}" for k, v in KNOBS.items() if v),
            ],
        )
    return _ext


def _codes(packed):
    return torch.stack([packed & 0xF, packed >> 4], -1).flatten(-2)


def _words(codes):
    """Codes [..., 4 registers, 2 halves] -> int32 fragment words."""
    codes = codes.to(torch.int32)
    word = torch.zeros(codes.shape[:-2], dtype=torch.int32, device=codes.device)
    for reg in range(4):
        for half in range(2):
            code = codes[..., reg, half]
            word |= ((code >> 3) & 1) << (SIGN_BIT[reg] + 16 * half)
            word |= (code & 7) << (MAG_BIT[reg] + 16 * half)
    return word


def repack_w13(weight, scale, chunk=8):
    """[E, 2I, H/2] u8 + [E, 2I, H/32] -> per (e, row block, K chunk, warp)."""
    num_experts, rows, _ = weight.shape
    hidden = 2 * weight.shape[-1]
    rb, s = rows // 2 // (4 * TILE_ROWS), hidden // CHUNK13
    steps = CHUNK13 // STEP_K
    words = []
    for e in range(0, num_experts, chunk):
        codes = _codes(weight[e : e + chunk])
        codes = codes.view(-1, 2, rb, 4, 2, 8, s, steps, 4, 2, 4, 2)
        codes = codes.permute(0, 2, 6, 1, 3, 7, 5, 10, 8, 9, 4, 11)
        words.append(_words(codes.reshape(*codes.shape[:-3], 4, 2)).flatten(1))
    scales = scale.view(num_experts, 2, rb, 4, 2, 8, s, steps, 2)
    scales = scales.permute(0, 2, 6, 1, 3, 7, 5, 8, 4).contiguous()
    return torch.cat(words), scales.view(num_experts, -1).view(torch.int32)


def repack_w2(weight, scale, chunk=8):
    """[E, H, I/2] u8 + [E, H, I/32] -> per (e, ROWS2 block, warp, tile)."""
    num_experts, hidden, _ = weight.shape
    steps = 2 * weight.shape[-1] // STEP_K
    rb = hidden // ROWS2
    words = []
    for e in range(0, num_experts, chunk):
        codes = _codes(weight[e : e + chunk])
        codes = codes.view(-1, rb, WARPS, TILES2, 2, 8, steps, 4, 2, 4, 2)
        codes = codes.permute(0, 1, 2, 3, 6, 5, 9, 7, 8, 4, 10)
        words.append(_words(codes.reshape(*codes.shape[:-3], 4, 2)).flatten(1))
    scales = scale.view(num_experts, rb, WARPS, TILES2, 2, 8, steps, 2)
    scales = scales.permute(0, 1, 2, 3, 6, 5, 7, 4).contiguous()
    return torch.cat(words), scales.view(num_experts, -1).view(torch.int32)


def make_ours(raw, *, hidden, intermediate, num_experts, top_k, swiglu_limit, device):
    ext = load_extension()
    w13, s13 = repack_w13(raw["w13_weight"], raw["w13_weight_scale"])
    w2, s2 = repack_w2(raw["w2_weight"], raw["w2_weight_scale"])
    rb13, chunks = intermediate // (4 * TILE_ROWS), hidden // CHUNK13
    part = torch.empty(
        MAX_SLOTS * rb13 * chunks * MAX_TOKENS * WARPS * TILE_ROWS,
        dtype=torch.float32,
        device=device,
    )
    h = torch.empty(
        MAX_SLOTS * MAX_TOKENS * intermediate, dtype=torch.bfloat16, device=device
    )
    y = torch.empty(
        MAX_SLOTS * MAX_TOKENS * hidden, dtype=torch.bfloat16, device=device
    )
    counters = torch.zeros(
        MAX_SLOTS * rb13 + hidden // ROWS2, dtype=torch.int32, device=device
    )

    def fn(hidden_states, topk_weights, topk_ids, out):
        ext.forward(
            hidden_states,
            topk_weights,
            topk_ids,
            w13,
            s13,
            w2,
            s2,
            part,
            h,
            y,
            counters,
            out,
            num_experts,
            intermediate,
            swiglu_limit,
            PDL,
        )

    return fn


# v2 (moe_gemm_v2.cu): one persistent launch, weights streamed in stages.
STAGE_STEPS13, STAGE_STEPS2, UNIT_ROWS = 4, 3, 128
V2_KNOBS = {
    name: int(os.environ.get(f"SI_MOE_{name[3:]}", default))
    for name, default in (
        ("SI_STAGES", 4),
        ("SI_GROUPS", 2),
        ("SI_STAMPS", 0),
        ("SI_NOCOMPUTE", 0),
    )
}

_ext_v2 = None


def load_extension_v2():
    global _ext_v2
    if _ext_v2 is None:
        from torch.utils.cpp_extension import load

        _ext_v2 = load(
            name="superinfer_moe_gemm_v2_" + "_".join(map(str, V2_KNOBS.values())),
            sources=[os.path.join(HERE, "moe_gemm_v2.cu")],
            extra_cuda_cflags=[
                "-O3",
                "-gencode=arch=compute_90a,code=sm_90a",
                "-gencode=arch=compute_89,code=sm_89",
                *(f"-D{k}={v}" for k, v in V2_KNOBS.items() if v),
            ],
        )
    return _ext_v2


def _stages(words, scales):
    """Per stage: fragment words, then that stage's scale words."""
    return torch.cat([words.view(torch.uint8), scales], -1)


def repack_w13_v2(weight, scale, chunk=8):
    """[E, 2I, H/2] + [E, 2I, H/32] -> [E, I/64, H/1280, 5 stages, 17408] u8."""
    num_experts, rows, _ = weight.shape
    hidden = 2 * weight.shape[-1]
    rb, s = rows // UNIT_ROWS, hidden // CHUNK13
    jb = CHUNK13 // STEP_K // STAGE_STEPS13
    out = []
    for e in range(0, num_experts, chunk):
        codes = _codes(weight[e : e + chunk])
        codes = codes.view(-1, 2, rb, 4, 2, 8, s, jb, STAGE_STEPS13, 4, 2, 4, 2)
        codes = codes.permute(0, 2, 6, 7, 1, 3, 8, 5, 11, 9, 10, 4, 12)
        words = _words(codes.reshape(*codes.shape[:-3], 4, 2))
        scales = scale[e : e + chunk].view(-1, 2, rb, 4, 2, 8, s, jb, STAGE_STEPS13, 2)
        scales = scales.permute(0, 2, 6, 7, 1, 3, 8, 5, 9, 4).contiguous()
        out.append(
            _stages(
                words.reshape(-1, rb, s, jb, 4096), scales.view(-1, rb, s, jb, 1024)
            )
        )
    return torch.cat(out).flatten()


def repack_w2_v2(weight, scale, chunk=8):
    """[E, H, I/2] + [E, H, I/32] -> [E, H/128, 3 stages, 13056] u8."""
    num_experts, hidden, _ = weight.shape
    steps = 2 * weight.shape[-1] // STEP_K
    rb, jb = hidden // UNIT_ROWS, steps // STAGE_STEPS2
    out = []
    for e in range(0, num_experts, chunk):
        codes = _codes(weight[e : e + chunk])
        codes = codes.view(-1, rb, 8, 2, 8, jb, STAGE_STEPS2, 4, 2, 4, 2)
        codes = codes.permute(0, 1, 5, 2, 6, 4, 9, 7, 8, 3, 10)
        words = _words(codes.reshape(*codes.shape[:-3], 4, 2))
        scales = scale[e : e + chunk].view(-1, rb, 8, 2, 8, jb, STAGE_STEPS2, 2)
        scales = scales.permute(0, 1, 5, 2, 6, 4, 7, 3).contiguous()
        out.append(
            _stages(words.reshape(-1, rb, jb, 3072), scales.view(-1, rb, jb, 768))
        )
    return torch.cat(out).flatten()


def make_ours_v2(
    raw, *, hidden, intermediate, num_experts, top_k, swiglu_limit, device
):
    ext = load_extension_v2()
    w13 = repack_w13_v2(raw["w13_weight"], raw["w13_weight_scale"])
    w2 = repack_w2_v2(raw["w2_weight"], raw["w2_weight_scale"])
    rb13, chunks, rb2 = intermediate // 64, hidden // CHUNK13, hidden // UNIT_ROWS
    part = torch.empty(
        MAX_SLOTS * rb13 * chunks * MAX_TOKENS * UNIT_ROWS,
        dtype=torch.float32,
        device=device,
    )
    h = torch.empty(
        MAX_SLOTS * MAX_TOKENS * intermediate, dtype=torch.bfloat16, device=device
    )
    y = torch.empty(
        MAX_SLOTS * MAX_TOKENS * hidden, dtype=torch.bfloat16, device=device
    )
    counters = torch.zeros(
        MAX_SLOTS * rb13 + rb2 + MAX_SLOTS + 1, dtype=torch.int32, device=device
    )
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    grid = int(os.environ.get("SI_MOE_GRID", 0)) or sms * ext.occupancy()

    def fn(hidden_states, topk_weights, topk_ids, out):
        ext.forward(
            hidden_states,
            topk_weights,
            topk_ids,
            w13,
            w2,
            part,
            h,
            y,
            counters,
            out,
            num_experts,
            intermediate,
            swiglu_limit,
            grid,
        )

    return fn
