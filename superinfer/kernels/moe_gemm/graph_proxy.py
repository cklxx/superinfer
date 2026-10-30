# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Routed-expert time per layer inside a CUDA graph on one GPU, as serving
sees it: L layers with their own weights (cold in L2), each layer's x copied
from the previous layer's output and its topk ids/weights written by small
kernels just before the call (hot in L2).

    python superinfer/kernels/moe_gemm/graph_proxy.py --case 36:21 --impl ring

Prints the graph replay time per layer minus that of a copies-only graph.
``--save FILE`` / ``--compare FILE`` store / bitwise-compare every layer's
output of one replay (exit 1 on a mismatch): layers have their own inputs
and share the scratch, so a reduction that reads a partial too early or a
stale one shows up. For per-kernel durations and gaps, run it under
``nsys profile -t cuda --cuda-graph-trace=node`` and read the export with a
dock_calls-style readout (kernel names as in the dock).
"""

import argparse
import importlib.util
import os
import statistics
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import moe_gemm  # noqa: E402

INTER, TOP_K = 576, 6


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", default="36:21", help="rows:distinct experts")
    parser.add_argument("--impl", choices=("ring", "v1", "humming"), required=True)
    parser.add_argument("--layers", type=int, default=40)
    parser.add_argument("--num-experts", type=int, default=64)
    parser.add_argument("--replays", type=int, default=50)
    parser.add_argument("--save")
    parser.add_argument("--compare")
    parser.add_argument(
        "--shared",
        action="store_true",
        help="run each layer's shared expert (Humming MXFP8 W13, silu_and_mul, "
        "W2; per-rank V4.1 shapes) on a side stream beside the routed call, "
        "joined by the add, as serving does; the copies-only graph runs it too",
    )
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location(
        "moe_gemm_bench", os.path.join(HERE, "../../bench/moe_gemm_bench.py")
    )
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    from vllm.config import VllmConfig
    from vllm.forward_context import set_forward_context

    device = torch.device("cuda")
    torch.manual_seed(0)
    rows, distinct = map(int, args.case.split(":"))
    tokens, E = rows // TOP_K, args.num_experts
    stream_scratch = scratch = None
    fns, shared = [], []
    if args.shared:
        dense_spec = importlib.util.spec_from_file_location(
            "dense_gemm_bench", os.path.join(HERE, "../../bench/dense_gemm_bench.py")
        )
        sys.modules["moe_gemm_bench"] = bench
        dense = importlib.util.module_from_spec(dense_spec)
        dense_spec.loader.exec_module(dense)
    for layer_idx in range(args.layers):
        raw = bench.make_random_weights(E, bench.HIDDEN, INTER, layer_idx, device)
        experts, layer = bench.build_humming(raw, E, bench.HIDDEN, INTER, device)
        del raw
        if args.shared:
            w13s = dense.build_humming(
                *dense.make_weight(2 * INTER, bench.HIDDEN, 2 * layer_idx, device)
            )
            w2s = dense.build_humming(
                *dense.make_weight(bench.HIDDEN, INTER, 2 * layer_idx + 1, device)
            )
            shared.append((w13s, w2s))
        tensors = (
            layer.w13_weight,
            layer.w13_weight_scale,
            layer.w2_weight,
            layer.w2_weight_scale,
        )
        sizes = dict(num_experts=E, intermediate=INTER, swiglu_limit=10.0)
        if args.impl == "ring":
            stream_scratch = stream_scratch or moe_gemm.make_stream_scratch(
                bench.HIDDEN, INTER, E, device
            )
            fns.append(moe_gemm.routed_stream(*tensors, stream_scratch, **sizes))
        elif args.impl == "v1":
            scratch = scratch or moe_gemm.make_scratch(bench.HIDDEN, INTER, device)
            fns.append(moe_gemm.routed(*tensors, scratch, **sizes))
        else:
            fns.append(bench.humming_impl(experts, layer, device))
    routes = [
        bench.make_routing(tokens, distinct, E, 1000 + i, device)
        for i in range(args.layers)
    ]
    ids = torch.empty_like(routes[0][0])
    weights = torch.empty_like(routes[0][1])
    x = torch.randn(tokens, bench.HIDDEN, device=device).bfloat16()
    bufs = [torch.empty_like(x) for _ in range(args.layers)]
    side = torch.cuda.Stream()
    act = torch.empty(tokens, INTER, dtype=torch.bfloat16, device=device)

    def run(with_moe):
        cur = x
        main = torch.cuda.current_stream()
        for i, fn in enumerate(fns):
            nxt = bufs[i]
            # Kernels, not memcpy nodes, like the router before a real call.
            torch.add(routes[i][0], 0, out=ids)
            torch.add(routes[i][1], 0, out=weights)
            if args.shared:
                side.wait_stream(main)
                with torch.cuda.stream(side):
                    w13s, w2s = shared[i]
                    torch.ops._C.silu_and_mul(act, w13s(cur))
                    shared_out = w2s(act)
            if with_moe:
                fn(cur, weights, ids, nxt)
            else:
                torch.add(cur, 0, out=nxt)
            if args.shared:
                main.wait_stream(side)
                nxt.add_(shared_out)
            cur = nxt

    times = {}
    with set_forward_context(None, VllmConfig(), num_tokens=tokens):
        for with_moe in (True, False):
            run(with_moe)  # build extensions and workspaces outside capture
            torch.accelerator.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run(with_moe)
            start, end = (torch.Event(enable_timing=True) for _ in range(2))
            samples = []
            for _ in range(args.replays):
                start.record()
                graph.replay()
                end.record()
                torch.accelerator.synchronize()
                samples.append(start.elapsed_time(end) * 1e3 / args.layers)
            times[with_moe] = statistics.median(samples)
            if with_moe:
                outs = torch.stack(bufs).cpu()
    print(
        f"MEASURED {torch.cuda.get_device_name()}: {args.impl} {args.case} "
        f"{args.layers} layers, E={E}{' +shared' if args.shared else ''}: "
        f"{times[True] - times[False]:.1f} us/layer "
        f"in-graph (graph {times[True]:.1f}, copies-only {times[False]:.1f})"
    )
    if args.save:
        torch.save(outs, args.save)
    if args.compare:
        same = torch.equal(outs, torch.load(args.compare))
        print(
            f"GRAPH-PROXY-COMPARE {'PASS' if same else 'FAIL'}: {args.layers} "
            f"layers bitwise {'equal' if same else 'different'}"
        )
        sys.exit(0 if same else 1)


if __name__ == "__main__":
    main()
