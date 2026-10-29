# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Time vLLM's Humming MXFP8 linear (an attention projection) at decode M, cold L2.

The FP8-weight counterpart of moe_gemm_bench.py, sharing its timer and
checks. Builds ``HummingMxfp8LinearKernel`` on random e4m3 weights with E8M0
scales per 32 (the V4.1 attention linears) and times ``apply_weights`` as one
CUDA graph replay per sample, L2 flushed before each. On H200 Humming runs
these W8A16: the bf16 activation is not quantized below SM120
(``check_and_fallback_input_schema``), so the reference is bf16 x times the
exactly dequantized weight in fp32, rounded to bf16.

``--ours module:factory`` adds our kernel: ``factory(weight, weight_scale,
device=)`` gets the checkpoint tensors (e4m3 [N, K] as uint8, E8M0 [N, K/32])
and returns a CUDA-graph-capturable ``fn(x) -> out``. Each graph keeps the output
its capture allocated, so no copy is timed.

It imports moe_gemm_bench as a sibling module: with PYTHONSAFEPATH=1 set,
run it with PYTHONPATH=superinfer/bench.
"""

import argparse
import json

import torch
from moe_gemm_bench import (
    ColdTimer,
    compare,
    humming_spread,
    load_ours,
    stats,
)

# Per-rank (TP4) [N, K] of the V4.1 attention linears.
SHAPES = {"wq_b": (8192, 1280), "wo_b": (5120, 2048)}


def make_weight(n, k, seed, device):
    gen = torch.Generator(device=device).manual_seed(seed)
    weight = torch.randint(
        0, 256, (n, k), generator=gen, dtype=torch.uint8, device=device
    )
    # 0x7F/0xFF are e4m3 NaN.
    weight[(weight & 0x7F) == 0x7F] -= 1
    scale = torch.randint(
        117, 121, (n, k // 32), generator=gen, dtype=torch.uint8, device=device
    )
    return weight, scale


def dequant_mxfp8(weight, scale):
    values = weight.view(torch.float8_e4m3fn).float()
    return values * torch.exp2(scale.float() - 127).repeat_interleave(32, -1)


def build_humming(weight, scale):
    from vllm.model_executor.kernels.linear.mxfp8 import Mxfp8LinearLayerConfig
    from vllm.model_executor.kernels.linear.mxfp8.humming import (
        HummingMxfp8LinearKernel,
    )

    n, k = weight.shape
    layer = torch.nn.Module()
    layer.input_size_per_partition = k
    layer.output_partition_sizes = [n]
    layer.params_dtype = torch.bfloat16
    layer.has_bias = False
    layer.weight = torch.nn.Parameter(
        weight.clone().view(torch.float8_e4m3fn), requires_grad=False
    )
    layer.weight_scale = torch.nn.Parameter(scale.clone(), requires_grad=False)
    kernel = HummingMxfp8LinearKernel(Mxfp8LinearLayerConfig(weight_shape=(n, k)))
    kernel.process_weights_after_loading(layer)

    return lambda x: kernel.apply_weights(layer, x)


def capture(fn, x):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            fn(x)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn(x)
    return graph, out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--shape", default="wq_b", help=f"{list(SHAPES)} or N:K")
    parser.add_argument("--tokens", default="1,2,6,8")
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--warmup-samples", type=int, default=50)
    parser.add_argument("--profile-samples", type=int, default=100)
    parser.add_argument("--flush-mb", type=int, default=128)
    parser.add_argument("--sleep-cycles", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tolerance", type=float, default=1e-2)
    parser.add_argument("--spread-replays", type=int, default=16)
    parser.add_argument("--ours", help="module:factory for our kernel")
    parser.add_argument("--out", help="write the JSON report here")
    args = parser.parse_args()
    if args.samples < 100:
        parser.error("--samples must be >= 100")
    if args.shape in SHAPES:
        n, k = SHAPES[args.shape]
    else:
        n, k = map(int, args.shape.split(":"))

    device = torch.device("cuda")
    weight, scale = make_weight(n, k, args.seed, device)
    dense = dequant_mxfp8(weight, scale)
    impls = {"humming": build_humming(weight, scale)}
    if args.ours:
        impls["ours"] = load_ours(args.ours)(weight, scale, device=device)

    import humming

    import vllm

    logical = weight.numel() + scale.numel()
    report = {
        "device": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
        "vllm": vllm.__version__,
        "humming": humming.__version__,
        "weights": "random",
        "shape": args.shape,
        "n": n,
        "k": k,
        "weight_bytes": logical,
        "flush_mb": args.flush_mb,
        "min_tolerance_rel_l2": args.tolerance,
        "cases": [],
    }
    timer = ColdTimer(args.flush_mb, args.sleep_cycles, device)
    failed = set()
    for tokens in map(int, args.tokens.split(",")):
        gen = torch.Generator(device=device).manual_seed(args.seed + tokens)
        x = torch.randn(tokens, k, generator=gen, device=device, dtype=torch.bfloat16)
        expected = (x.float() @ dense.T).bfloat16()
        case = {"tokens": tokens}
        graphs, graph_outputs, outputs = {}, {}, {}
        for name, fn in impls.items():
            graphs[name], graph_outputs[name] = capture(fn, x)
            graphs[name].replay()
            torch.accelerator.synchronize()
            outputs[name] = graph_outputs[name].clone()
        spread = humming_spread(graphs["humming"], graph_outputs["humming"], args)
        tolerance = max(args.tolerance, 3 * spread)
        timer.time(graphs, args.warmup_samples)
        for name, samples in timer.time(graphs, args.samples).items():
            total = stats(samples)
            case[name] = {
                "total_us": total,
                "samples_us": [round(v, 2) for v in samples],
                "kernels": timer.kernels(graphs[name], args.profile_samples),
                "tb_per_s": logical / total["median"] / 1e6,
            }
        case["humming_spread_rel_l2"] = spread
        case["tolerance_rel_l2"] = tolerance
        line = [f"{args.shape} [{n}, {k}] M={tokens}"]
        for name in impls:
            t = case[name]["total_us"]
            line.append(f"{name} {t['median']:.1f}/{t['p90']:.1f} us")
        line.append(f"humming spread {spread:.1e} tol {tolerance:.1e}")
        for name in impls:
            check = compare(outputs[name], expected)
            check["pass"] = check["rel_l2"] <= tolerance
            if not check["pass"]:
                failed.add(name)
            case[f"{name}_vs_reference"] = check
            line.append(f"{name}~ref {check['rel_l2']:.2e}")
        report["cases"].append(case)
        print(f"MEASURED {report['device']}: " + " | ".join(line), flush=True)

    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)
    if failed:
        raise SystemExit(f"{sorted(failed)} exceed the tolerance vs the reference")


if __name__ == "__main__":
    main()
