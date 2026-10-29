# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Our V4.1 routed-expert kernel (moe_gemm.cu) behind the bench's --ours hook.

    PYTHONPATH=superinfer/kernels/moe_gemm \
        python superinfer/bench/moe_gemm_bench.py --ours moe_gemm:make_ours

The kernel reads Humming's packed weights in place (see mxfp4_tile.cuh), so
``make_ours`` converts the checkpoint tensors with vLLM's own Humming
conversion, JIT-builds the extension for sm_90a and sm_89, and returns the
bench's ``fn(hidden_states, topk_weights, topk_ids, out)``. ``routed`` binds
the kernel to any converted layer's tensors; ``dock.py`` is the vLLM hook.

Env knobs: SI_MOE_CHUNK13 (W13 K chunk per CTA, 1280), SI_MOE_W13_MINB /
SI_MOE_W2_MINB (launch-bounds min CTAs per SM, 2), SI_MOE_PDL=0 (launch W2
without programmatic dependency).
"""

import importlib.util
import os

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
FRAG_ROWS = 64
# Build knobs, also passed to moe_gemm.cu as -D flags.
KNOBS = {
    name: int(os.environ.get(f"SI_MOE_{name[3:]}", default))
    for name, default in (
        ("SI_CHUNK13", 1280),
        ("SI_W13_MINB", 2),
        ("SI_W2_MINB", 2),
    )
}
PDL = os.environ.get("SI_MOE_PDL", "1") != "0"
CHUNK13 = KNOBS["SI_CHUNK13"]
ROWS2 = 4 * FRAG_ROWS
INTERMEDIATE = 576
MAX_SLOTS, MAX_TOKENS = 64, 8

_ext = None


def load_extension():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load

        _ext = load(
            name="superinfer_moe_gemm_h_" + "_".join(map(str, KNOBS.values())),
            sources=[os.path.join(HERE, "moe_gemm.cu")],
            extra_cuda_cflags=[
                "-O3",
                "-gencode=arch=compute_90a,code=sm_90a",
                "-gencode=arch=compute_89,code=sm_89",
                *(f"-D{k}={v}" for k, v in KNOBS.items()),
            ],
        )
    return _ext


def make_scratch(hidden, intermediate, device):
    """Buffers shared by every layer of a device (calls run in stream order)."""
    rb13, chunks = intermediate // FRAG_ROWS, hidden // CHUNK13
    part = torch.empty(
        MAX_SLOTS * rb13 * chunks * MAX_TOKENS * 2 * FRAG_ROWS,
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
    return part, h, y, counters


def routed(w13, s13, w2, s2, scratch, *, num_experts, intermediate, swiglu_limit):
    """fn(hidden_states, topk_weights, topk_ids, out) over Humming's tensors."""
    ext = load_extension()
    part, h, y, counters = scratch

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


def make_ours(raw, *, hidden, intermediate, num_experts, top_k, swiglu_limit, device):
    spec = importlib.util.spec_from_file_location(
        "moe_gemm_bench", os.path.join(HERE, "../../bench/moe_gemm_bench.py")
    )
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    raw = {k: v.clone() for k, v in raw.items()}
    _, layer = bench.build_humming(raw, num_experts, hidden, intermediate, device)
    return routed(
        layer.w13_weight,
        layer.w13_weight_scale,
        layer.w2_weight,
        layer.w2_weight_scale,
        make_scratch(hidden, intermediate, device),
        num_experts=num_experts,
        intermediate=intermediate,
        swiglu_limit=swiglu_limit,
    )
