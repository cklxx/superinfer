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

import regex as re
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import moe_gemm  # noqa: E402
import shared_fp8  # noqa: E402

INTER, TOP_K = 576, 6
ROUTER_EXPERTS, SWIGLU_LIMIT = 384, 10.0


def check_deps(path, layers, after):
    """Shared-expert kernels (humming / act_and_mul) of layer i must have
    i + 1 w13_ring ancestors after w13 (their own layer's ring), i on fork."""
    names, parents = {}, {}
    with open(path) as f:
        text = f.read()
    for node, body in re.findall(r'"(graph_\d+_node_\d+)"\[(.*?)\];\n', text, re.S):
        m = re.search(r"\| \{ID \| \d+ \(topoId: \d+\) \| (\S+?)\\<", body)
        names[node] = m.group(1) if m else body[:20]
    edges = re.findall(r'"(graph_\d+_node_\d+)" -> "(graph_\d+_node_\d+)"(.*?);', text)
    for a, b, _ in edges:
        parents.setdefault(b, set()).add(a)
    memo = {}

    def rings_above(node):
        if node not in memo:
            seen, stack = set(), list(parents.get(node, ()))
            while stack:
                n = stack.pop()
                if n not in seen:
                    seen.add(n)
                    stack.extend(parents.get(n, ()))
            memo[node] = sum("w13_ring" in names.get(n, "") for n in seen)
        return memo[node]

    shared = [n for n, k in names.items() if "humming" in k or "act_and_mul" in k]
    counts = sorted({rings_above(n) for n in shared})
    want = list(range(1, layers + 1)) if after else list(range(layers))
    ok = counts == want
    ring_edges = sorted(
        {
            (
                names[a].split("stream")[-1][:12],
                names[b].split("stream")[-1][:12],
                attr.strip(),
            )
            for a, b, attr in edges
            if "w13_ring" in names.get(a, "")
        }
    )
    print(
        f"SHARED-DEPS {'PASS' if ok else 'FAIL'}: {len(shared)} shared-expert "
        f"kernels, w13_ring ancestors per kernel {counts[:3]}..{counts[-3:]}, "
        f"want {want[0]}..{want[-1]} ({'after w13' if after else 'fork'})"
    )
    for a, b, attr in ring_edges:
        print(f"  edge {a} -> {b} {attr}")
    return ok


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
        help="run each layer's shared expert (Humming MXFP8 W13, clamped "
        "silu_and_mul, "
        "W2; per-rank V4.1 shapes) on a side stream beside the routed call, "
        "joined by the add, as serving does; the copies-only graph runs it too",
    )
    parser.add_argument(
        "--shared-after-w13",
        action="store_true",
        help="with --shared: the side stream waits on the w13_done event the "
        "routed call records after its W13 kernel instead of forking before it",
    )
    parser.add_argument(
        "--mutant",
        choices=("no-record", "no-wait", "wrong-scale"),
        help="with --shared-after-w13: the routed call records no event, or the "
        "side stream waits on nothing; with --shared-fp8: wrong-scale reads the "
        "next K group's scales; the run must fail or its outputs differ",
    )
    parser.add_argument(
        "--shared-fp8",
        action="store_true",
        help="with --shared: our shared-expert FP8 kernels (shared_fp8.py) on "
        "the same Humming tensors instead of Humming + silu_and_mul + Humming",
    )
    parser.add_argument(
        "--shared-fold",
        action="store_true",
        help="the shared expert folded into the ring (stream.cu, --impl ring): "
        "its MXFP8 tensors join W13/W2 and w2_sum adds it; no side stream",
    )
    parser.add_argument(
        "--shared-ref",
        action="store_true",
        help="with --shared: the shared expert as fp64 matmuls on the exactly "
        "dequantized weights (bf16 at Humming's rounding points), the reference "
        "for --compare of the Humming and --shared-fp8 arms; not for timing",
    )
    parser.add_argument(
        "--router",
        action="store_true",
        help="a router on the main stream after the fork: vLLM's GateLinear as "
        "DeepSeek V4 builds it (bf16 [384, 5120], fp32 out; own weights per "
        "layer) + topk_softplus_sqrt into unused outputs; both graphs run it",
    )
    parser.add_argument(
        "--deps",
        metavar="FILE.dot",
        help="dump the routed graph as DOT and check that each layer's shared "
        "expert depends on that layer's w13_ring (with --shared-after-w13) or "
        "on no w13_ring of its layer (fork), and list the w13_ring edges",
    )
    parser.add_argument(
        "--compare-tol",
        type=float,
        help="--compare passes at layer 0 rel L2 <= this instead of bitwise "
        "(Humming's shared expert is not bitwise reproducible); later layers "
        "amplify any difference about 20x per layer on these random weights",
    )
    args = parser.parse_args()
    args.shared |= args.shared_after_w13 | args.shared_fp8 | args.shared_ref
    if args.shared_fold and (args.shared or args.impl != "ring"):
        parser.error("--shared-fold needs --impl ring and no other shared arm")
    if args.shared_after_w13 and args.impl == "humming":
        parser.error("--shared-after-w13 needs our routed kernels (ring / v1)")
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
    if args.shared or args.shared_fold:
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
            w13_raw = dense.make_weight(2 * INTER, bench.HIDDEN, 2 * layer_idx, device)
            w2_raw = dense.make_weight(bench.HIDDEN, INTER, 2 * layer_idx + 1, device)
            if args.shared_fp8:
                gate_up, _ = shared_fp8.build_humming(*w13_raw, [INTER, INTER])
                down, _ = shared_fp8.build_humming(*w2_raw, [bench.HIDDEN])
                w13s = shared_fp8.shared_expert(
                    gate_up,
                    down,
                    SWIGLU_LIMIT,
                    device,
                    mutant=int(args.mutant == "wrong-scale"),
                )
                w2s = None
            elif args.shared_ref:
                ref13 = dense.dequant_mxfp8(*w13_raw).double()
                ref2 = dense.dequant_mxfp8(*w2_raw).double()
                w13s = lambda x, w=ref13: (x.double() @ w.T).bfloat16()  # noqa: E731
                w2s = lambda x, w=ref2: (x.double() @ w.T).bfloat16()  # noqa: E731
            else:
                w13s = dense.build_humming(*w13_raw)
                w2s = dense.build_humming(*w2_raw)
            shared.append((w13s, w2s))
        folded = None
        if args.shared_fold:
            folded = (
                shared_fp8.build_humming(
                    *dense.make_weight(2 * INTER, bench.HIDDEN, 2 * layer_idx, device),
                    [INTER, INTER],
                )[0],
                shared_fp8.build_humming(
                    *dense.make_weight(bench.HIDDEN, INTER, 2 * layer_idx + 1, device),
                    [bench.HIDDEN],
                )[0],
            )
        tensors = (
            layer.w13_weight,
            layer.w13_weight_scale,
            layer.w2_weight,
            layer.w2_weight_scale,
        )
        sizes = dict(num_experts=E, intermediate=INTER, swiglu_limit=SWIGLU_LIMIT)
        if args.impl == "ring":
            stream_scratch = stream_scratch or moe_gemm.make_stream_scratch(
                bench.HIDDEN, INTER, E, device
            )
            fns.append(
                moe_gemm.routed_stream(*tensors, stream_scratch, **sizes, shared=folded)
            )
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
    events = [torch.cuda.Event() for _ in range(args.layers)]
    gates = []
    if args.router:
        import socket

        from vllm.config import set_current_vllm_config
        from vllm.distributed import (
            init_distributed_environment,
            initialize_model_parallel,
        )
        from vllm.model_executor.layers.fused_moe.router.gate_linear import (
            GateLinear,
        )

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        with set_current_vllm_config(VllmConfig()), device:
            init_distributed_environment(1, 0, f"tcp://127.0.0.1:{port}", 0)
            initialize_model_parallel(1)
            for _ in range(args.layers):
                gate = GateLinear(
                    bench.HIDDEN,
                    ROUTER_EXPERTS,
                    out_dtype=torch.float32,
                    params_dtype=torch.bfloat16,
                )
                gate.weight.data.normal_(0, 0.02)
                gates.append(gate)
        tier = "ll_bf16" if gates[0].allow_ll_bf16_gemm else "other"
        if tier == "other" and gates[0].allow_cublas_router_gemm:
            tier = "cublas bf16->fp32"
        print(f"router GateLinear tier: {tier}")
    gate_bias = torch.zeros(ROUTER_EXPERTS, device=device)
    router_out = (
        torch.empty(tokens, TOP_K, device=device),
        torch.empty(tokens, TOP_K, dtype=torch.int32, device=device),
        torch.empty(tokens, TOP_K, dtype=torch.int32, device=device),
    )

    def run_router(i, cur):
        logits, _ = gates[i](cur)
        torch.ops._moe_C.topk_softplus_sqrt(
            *router_out, logits, True, 1.5, gate_bias, None, None, None
        )

    after = args.shared_after_w13

    def run_shared(i, cur):
        with torch.cuda.stream(side):
            w13s, w2s = shared[i]
            if w2s is None:
                return w13s(cur)
            torch.ops._C.silu_and_mul_with_clamp(act, w13s(cur), SWIGLU_LIMIT, 1.0, 0.0)
            return w2s(act)

    def run(with_moe):
        cur = x
        main = torch.cuda.current_stream()
        for i, fn in enumerate(fns):
            nxt = bufs[i]
            # Kernels, not memcpy nodes, like the router before a real call.
            torch.add(routes[i][0], 0, out=ids)
            torch.add(routes[i][1], 0, out=weights)
            if args.shared and not after:
                side.wait_stream(main)
                shared_out = run_shared(i, cur)
            if args.router:
                run_router(i, cur)
            if with_moe:
                if after:
                    done = None if args.mutant == "no-record" else events[i]
                    fn(cur, weights, ids, nxt, w13_done=done)
                else:
                    fn(cur, weights, ids, nxt)
            else:
                torch.add(cur, 0, out=nxt)
                if after:
                    events[i].record()
            if after:
                if args.mutant != "no-wait":
                    side.wait_event(events[i])
                shared_out = run_shared(i, cur)
            if args.shared:
                main.wait_stream(side)
                nxt.add_(shared_out)
            cur = nxt

    times = {}
    with set_forward_context(None, VllmConfig(), num_tokens=tokens):
        for with_moe in (True, False):
            run(with_moe)  # build extensions and workspaces outside capture
            torch.accelerator.synchronize()
            dump = with_moe and args.deps
            graph = torch.cuda.CUDAGraph(keep_graph=bool(dump))
            if dump:
                graph.enable_debug_mode()
            with torch.cuda.graph(graph):
                run(with_moe)
            if dump:
                graph.debug_dump(args.deps)
                deps_ok = check_deps(args.deps, args.layers, after)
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
        f"{args.layers} layers, E={E}"
        f"{' +shared' if args.shared else ''}{' fp8' if args.shared_fp8 else ''}"
        f"{' +shared folded' if args.shared_fold else ''}"
        f"{' ref' if args.shared_ref else ''}"
        f"{' +router' if args.router else ''}{' after w13' if after else ''}"
        f"{f' mutant {args.mutant}' if args.mutant else ''}: "
        f"{times[True] - times[False]:.1f} us/layer "
        f"in-graph (graph {times[True]:.1f}, copies-only {times[False]:.1f})"
    )
    if args.save:
        torch.save(outs, args.save)
    if args.compare:
        ref = torch.load(args.compare)
        rels = [
            float((a.float() - b.float()).norm() / b.float().norm())
            for a, b in zip(outs, ref)
        ]
        if args.compare_tol is None:
            same = torch.equal(outs, ref)
            how = "bitwise " + ("equal" if same else "different")
        else:
            same = rels[0] <= args.compare_tol
            how = f"layer 0 rel L2 {rels[0]:.2e} vs tol {args.compare_tol:.1e}"
        print(
            f"GRAPH-PROXY-COMPARE {'PASS' if same else 'FAIL'}: {args.layers} "
            f"layers {how} (rel L2 by layer "
            f"{' '.join(f'{r:.1e}' for r in rels[:4])} ..)"
        )
        sys.exit(0 if same else 1)
    if args.deps and not deps_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
