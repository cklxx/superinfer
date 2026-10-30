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
``make_ours_stream`` / ``routed_stream`` do the same for stream.cu, the ring
variant the dock uses for calls of 6+ tokens.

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


def event_handle(event):
    """cudaEvent_t of a torch.cuda.Event as int (0 for None), created if new."""
    if event is None:
        return 0
    if event.cuda_event == 0:
        event.record()
    return event.cuda_event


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
    """fn(hidden_states, topk_weights, topk_ids, out, w13_done=None) over
    Humming's tensors; w13_done (torch.cuda.Event) is recorded after W13."""
    ext = load_extension()
    part, h, y, counters = scratch

    def fn(hidden_states, topk_weights, topk_ids, out, w13_done=None):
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
            event_handle(w13_done),
        )

    return fn


def _humming_layer(raw, hidden, intermediate, num_experts, device):
    spec = importlib.util.spec_from_file_location(
        "moe_gemm_bench", os.path.join(HERE, "../../bench/moe_gemm_bench.py")
    )
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    raw = {k: v.clone() for k, v in raw.items()}
    return bench.build_humming(raw, num_experts, hidden, intermediate, device)[1]


def make_ours(raw, *, hidden, intermediate, num_experts, top_k, swiglu_limit, device):
    layer = _humming_layer(raw, hidden, intermediate, num_experts, device)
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


# Ring variant (stream.cu): SI_MOE_STAGES / SI_MOE_STAGES2 (per-warp cp.async
# ring depth in W13 / W2, 8 / 7: two CTAs per H200 SM; the 4070 needs 5 / 5),
# SI_MOE_MINB (launch-bounds min CTAs per SM, 2), SI_MOE_SMS (SMs the grids
# are sized for), SI_MOE_GRID13 / SI_MOE_GRID2 (override the grids).
STREAM_KNOBS = {
    name: int(os.environ.get(f"SI_MOE_{name[3:]}", default))
    for name, default in (("SI_STAGES", 8), ("SI_STAGES2", 7), ("SI_MINB", 2))
}
# Diagnostics only: SI_MOE_DIAG=SI_NOCOMPUTE (wrong outputs), SI_STAMPS,
# SI_FOLD_DROP_HALF (mutant: the folded shared expert loses a K half).
DIAG = [d for d in os.environ.get("SI_MOE_DIAG", "").split(",") if d]
STREAM_THREADS, STREAM_CHUNKS, STREAM_PARTIAL = 256, 4, MAX_TOKENS * FRAG_ROWS
STREAM_HIDDEN = STREAM_CHUNKS * 1280

_stream_ext = None


def load_stream_extension():
    global _stream_ext
    if _stream_ext is None:
        from torch.utils.cpp_extension import load

        _stream_ext = load(
            name="superinfer_moe_stream_"
            + "_".join(map(str, [*STREAM_KNOBS.values(), *DIAG])),
            sources=[os.path.join(HERE, "stream.cu")],
            extra_cuda_cflags=[
                "-O3",
                "-gencode=arch=compute_90a,code=sm_90a",
                "-gencode=arch=compute_89,code=sm_89",
                *(f"-D{k}={v}" for k, v in STREAM_KNOBS.items()),
                *(f"-D{d}" for d in DIAG),
            ],
        )
    return _stream_ext


def stream_grids(device):
    ext = load_stream_extension()
    sms = int(
        os.environ.get(
            "SI_MOE_SMS", torch.cuda.get_device_properties(device).multi_processor_count
        )
    )
    blocks13, blocks2 = ext.occupancy()
    grid13 = sms * blocks13 // STREAM_CHUNKS * STREAM_CHUNKS
    grid13 = int(os.environ.get("SI_MOE_GRID13", grid13))
    grid2 = int(os.environ.get("SI_MOE_GRID2", sms * blocks2))
    return grid13, grid2


def _unit_slots(total_max, warps, unit_len):
    length = -(-total_max // warps)
    return -(-length // unit_len) + 1


def make_stream_scratch(hidden, intermediate, num_experts, device):
    """Sized for a folded shared expert too (two more virtual experts)."""
    grid13, grid2 = stream_grids(device)
    max_union = min(MAX_SLOTS, num_experts) + 2
    warps13 = grid13 // STREAM_CHUNKS * 8
    warps2 = grid2 * 8
    groups13 = hidden // STREAM_CHUNKS // 32
    slots13 = _unit_slots(
        max_union * 2 * intermediate // FRAG_ROWS * groups13, warps13, groups13
    )
    groups2 = intermediate // 32
    slots2 = _unit_slots(max_union * hidden // FRAG_ROWS * groups2, warps2, groups2)
    part13 = torch.empty(
        STREAM_CHUNKS * warps13 * slots13 * STREAM_PARTIAL,
        dtype=torch.float32,
        device=device,
    )
    part2 = torch.empty(
        warps2 * slots2 * STREAM_PARTIAL, dtype=torch.float32, device=device
    )
    hfrag = torch.empty(
        (MAX_SLOTS + 1) * groups2 * 32 * 8, dtype=torch.float16, device=device
    )
    return part13, part2, hfrag, grid13, grid2


def routed_stream(
    w13,
    s13,
    w2,
    s2,
    scratch,
    *,
    num_experts,
    intermediate,
    swiglu_limit,
    shared=None,
):
    """stream.cu's fn(hidden_states, topk_weights, topk_ids, out, w13_done=None);
    w13_done (torch.cuda.Event) is recorded after w13_ring. shared: the shared
    expert's Humming MXFP8 linears (gate_up, down) to fold into out."""
    ext = load_stream_extension()
    part13, part2, hfrag, grid13, grid2 = scratch
    folded = []
    if shared is not None:
        folded = [
            t.data.view(torch.uint8) if t.element_size() == 1 else t.data
            for lin in shared
            for t in (lin.weight, lin.weight_scale)
        ]

    def fn(hidden_states, topk_weights, topk_ids, out, w13_done=None):
        ext.forward(
            hidden_states,
            topk_weights,
            topk_ids,
            w13,
            s13,
            w2,
            s2,
            part13,
            part2,
            hfrag,
            out,
            num_experts,
            intermediate,
            swiglu_limit,
            grid13,
            grid2,
            PDL,
            event_handle(w13_done),
            folded,
        )

    return fn


def make_ours_stream(
    raw, *, hidden, intermediate, num_experts, top_k, swiglu_limit, device
):
    layer = _humming_layer(raw, hidden, intermediate, num_experts, device)
    return routed_stream(
        layer.w13_weight,
        layer.w13_weight_scale,
        layer.w2_weight,
        layer.w2_weight_scale,
        make_stream_scratch(hidden, intermediate, num_experts, device),
        num_experts=num_experts,
        intermediate=intermediate,
        swiglu_limit=swiglu_limit,
    )
