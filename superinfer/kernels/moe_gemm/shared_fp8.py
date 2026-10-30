# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The V4.1 shared expert (per TP4 rank: gate_up [1152, 5120], clamped
SiLU-and-mul, down [5120, 576], MXFP8) in two kernels that read the tensors
of vLLM's two Humming MXFP8 linears in place.

    PYTHONPATH=superinfer/bench python superinfer/kernels/moe_gemm/shared_fp8.py

checks it against Humming's shared expert (Humming gate_up, vLLM's
silu_and_mul_with_clamp, Humming down) and against the same chain with fp64
GEMMs on the exactly dequantized weights, for M = 1..8, with the wrong-scale
mutant; then times both, L2 flushed before each sample. Exit 1 on a failed
check.
"""

import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
HIDDEN, INTER = 5120, 576
_ext = None


def load_extension():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load

        _ext = load(
            name="superinfer_shared_fp8",
            sources=[os.path.join(HERE, "shared_fp8.cu")],
            extra_cuda_cflags=[
                "-O3",
                "-gencode=arch=compute_90a,code=sm_90a",
                "-gencode=arch=compute_89,code=sm_89",
            ],
        )
    return _ext


def shared_expert(gate_up, down, limit, device, mutant=0):
    """``fn(x) -> out`` over Humming-processed layers ``gate_up`` (partitions
    [576, 576]) and ``down``; ``out`` is allocated once and reused.
    SI_SFP8_PDL=0 launches down without PDL."""
    ext = load_extension()
    pdl = os.environ.get("SI_SFP8_PDL", "1") != "0"
    pairs, splits, tile = INTER // 64, 10, 8 * 64
    part = torch.empty(pairs * splits * 2 * tile, dtype=torch.float32, device=device)
    counters = torch.zeros(pairs, dtype=torch.int32, device=device)
    h = torch.empty(8, INTER, dtype=torch.bfloat16, device=device)
    tensors = [
        t.data.view(torch.uint8) if t.element_size() == 1 else t.data
        for t in (gate_up.weight, gate_up.weight_scale, down.weight, down.weight_scale)
    ]
    outs = {}

    def fn(x):
        out = outs.get(x.shape[0])
        if out is None:
            out = outs[x.shape[0]] = torch.empty_like(x)
        ext.forward(x, *tensors, part, counters, h, out, limit, pdl, mutant)
        return out

    return fn


def build_humming(weight, scale, sizes):
    """VLLM's MXFP8 linear as serving builds it on SM90 (W8A16 Humming)."""
    from vllm.model_executor.kernels.linear.mxfp8 import Mxfp8LinearLayerConfig
    from vllm.model_executor.kernels.linear.mxfp8.humming import (
        HummingMxfp8LinearKernel,
    )

    n, k = weight.shape
    layer = torch.nn.Module()
    layer.input_size_per_partition = k
    layer.output_partition_sizes = sizes
    layer.params_dtype = torch.bfloat16
    layer.has_bias = False
    layer.weight = torch.nn.Parameter(
        weight.clone().view(torch.float8_e4m3fn), requires_grad=False
    )
    layer.weight_scale = torch.nn.Parameter(scale.clone(), requires_grad=False)
    kernel = HummingMxfp8LinearKernel(Mxfp8LinearLayerConfig(weight_shape=(n, k)))
    kernel.process_weights_after_loading(layer)
    return layer, lambda x: kernel.apply_weights(layer, x)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--tokens", default="1,2,6,8")
    parser.add_argument("--limit", type=float, default=10.0)
    parser.add_argument("--samples", type=int, default=200)
    args = parser.parse_args()
    from dense_gemm_bench import dequant_mxfp8, make_weight
    from moe_gemm_bench import ColdTimer, compare, stats

    device = torch.device("cuda")
    torch.manual_seed(0)
    w13, s13 = make_weight(2 * INTER, HIDDEN, 0, device)
    w2, s2 = make_weight(HIDDEN, INTER, 1, device)
    gate_up, humming_gate_up = build_humming(w13, s13, [INTER, INTER])
    down, humming_down = build_humming(w2, s2, [HIDDEN])
    ref13 = dequant_mxfp8(w13, s13).double()
    ref2 = dequant_mxfp8(w2, s2).double()
    # Scale x so gate/up straddle the clamp limit, as in the checkpoint.
    probe = torch.randn(8, HIDDEN, device=device).double()
    x_scale = args.limit / (probe @ ref13.T).std().item()

    def act(gu):
        h = torch.empty(gu.shape[0], INTER, dtype=torch.bfloat16, device=device)
        torch.ops._C.silu_and_mul_with_clamp(h, gu, args.limit, 1.0, 0.0)
        return h

    def humming(x):
        return humming_down(act(humming_gate_up(x)))

    def reference(x):
        h = act((x.double() @ ref13.T).bfloat16())
        return (h.double() @ ref2.T).bfloat16()

    ours = shared_expert(gate_up, down, args.limit, device)
    mutant = shared_expert(gate_up, down, args.limit, device, mutant=1)
    timer = ColdTimer(256, 20000, device)
    ok = True
    for m in map(int, args.tokens.split(",")):
        x = (torch.randn(m, HIDDEN, device=device) * x_scale).bfloat16()
        ref = reference(x)
        hum = humming(x)
        noise = compare(humming(x), hum)["rel_l2"]
        hum_ref = compare(hum, ref)["rel_l2"]
        our = ours(x).clone()
        rerun = compare(ours(x), our)["rel_l2"]
        our_ref = compare(our, ref)["rel_l2"]
        our_hum = compare(our, hum)["rel_l2"]
        mut_ref = compare(mutant(x), ref)["rel_l2"]
        # Tolerance: 3x Humming's own distance from the exact reference.
        tol = 3 * max(hum_ref, noise)
        good = our_ref <= tol and our_hum <= tol and rerun == 0 and mut_ref > tol
        ok &= good
        clamped = (reference_gu := (x.double() @ ref13.T)).abs().gt(args.limit)
        print(
            f"M={m}: rel L2 ours-ref {our_ref:.3e} humming-ref {hum_ref:.3e} "
            f"ours-humming {our_hum:.3e} humming rerun {noise:.3e} "
            f"ours rerun {rerun:.1e} mutant-ref {mut_ref:.3e} "
            f"(clamped {clamped.float().mean().item():.0%}, "
            f"max |gate_up| {reference_gu.abs().max().item():.1f}) "
            f"{'ok' if good else 'FAIL'}"
        )
        mb = (w13.numel() + s13.numel() + w2.numel() + s2.numel()) / 1e6
        # The same bytes as one plain read: the one-shot cold rate of this GPU.
        plain = torch.ones(int(mb * 1e6) // 4, device=device)
        peak = torch.empty((), device=device)
        graphs = {}
        for name, fn in (
            ("ours", ours),
            ("humming", humming),
            ("plain read", lambda _, a=plain, o=peak: torch.amax(a, dim=0, out=o)),
        ):
            fn(x)
            torch.accelerator.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                fn(x)
            graphs[name] = graph
        # The idle SM clock needs about a second of work to ramp.
        for _ in range(4000):
            for graph in graphs.values():
                graph.replay()
        torch.accelerator.synchronize()
        times = {k: stats(v) for k, v in timer.time(graphs, args.samples).items()}
        print(
            f"MEASURED {torch.cuda.get_device_name()} M={m} cold: "
            + ", ".join(
                f"{k} median {t['median']:.1f} us p90 {t['p90']:.1f} "
                f"({mb / t['median']:.2f} TB/s of {mb:.2f} MB)"
                for k, t in times.items()
            )
        )
    print(f"SHARED-FP8 {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
