# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Loader for pipeline.cu, the one-launch pipelined MoE prototype (P0).

The sm_90a build is the H200 kernel. The sm_89 build (SI_PIPE_REDUCED, smaller
claims and ring) exists for correctness checks only and is never timed.
"""

import os

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
MUTANT = int(os.environ.get("SI_PIPE_MUTANT", "0"))
_ext = {}


def load_extension(device=None):
    major, _ = torch.cuda.get_device_capability(device)
    reduced = int(major < 9)
    key = (reduced, MUTANT)
    if key not in _ext:
        from torch.utils.cpp_extension import load

        arch = "-gencode=arch=compute_89,code=sm_89"
        if not reduced:
            arch = "-gencode=arch=compute_90a,code=sm_90a"
        _ext[key] = load(
            name=f"superinfer_moe_pipeline_r{reduced}_m{MUTANT}",
            sources=[os.path.join(HERE, "pipeline.cu")],
            extra_cuda_cflags=[
                "-O3",
                arch,
                f"-DSI_PIPE_REDUCED={reduced}",
                f"-DSI_PIPE_MUTANT={MUTANT}",
            ],
        )
    return _ext[key]


def make_scratch(device):
    ext = load_extension(device)
    scratch = torch.empty(ext.scratch_bytes(), dtype=torch.uint8, device=device)
    sync = torch.zeros(ext.sync_bytes(), dtype=torch.uint8, device=device)
    return scratch, sync


def make_stamps(device, layers=1, grid=None):
    """Zeroed int64 stamp banks, one row of stamp_words(grid) per layer."""
    ext = load_extension(device)
    if grid is None:
        grid = torch.cuda.get_device_properties(device).multi_processor_count
    return torch.zeros(layers, ext.stamp_words(grid), dtype=torch.int64, device=device)


def pipelined(
    routed,
    stand_in,
    scratch,
    *,
    num_experts,
    swiglu_limit,
    policy=0,
    ahead=1,
    grid=None,
    pdl=True,
    stamps=None,
):
    """fn(hidden_states, topk_weights, topk_ids, out) for one MoE layer.

    routed / stand_in: (w13, s13, w2, s2) in Humming's MXFP4 layouts; the
    stand-in's two experts replace the shared expert in P0. out receives
    bf16(bf16(routed) + bf16(stand-in sum)).
    """
    device = routed[0].device
    ext = load_extension(device)
    if grid is None:
        grid = torch.cuda.get_device_properties(device).multi_processor_count
    buf, sync = scratch
    no_stamps = torch.empty(0, dtype=torch.int64, device=device)

    def fn(hidden_states, topk_weights, topk_ids, out):
        ext.forward(
            hidden_states,
            topk_weights,
            topk_ids,
            *routed,
            *stand_in,
            buf,
            sync,
            out,
            no_stamps if stamps is None else stamps,
            num_experts,
            swiglu_limit,
            grid,
            policy,
            ahead,
            pdl,
        )

    return fn
