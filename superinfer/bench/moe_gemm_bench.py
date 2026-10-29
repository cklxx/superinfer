# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Time vLLM's Humming expert path against ours on identical inputs, cold L2.

Runs inside the pinned image on one GPU. Builds the V4.1 routed experts of one
TP rank the way the MXFP4 oracle does (``HummingIndexedExperts``, bf16
activations, clamped SiLU) and times ``experts.apply`` (align, W13, act, W2,
weighted sum) as one CUDA graph replay. Every sample flushes L2 with a memset
first, then a sleep kernel lets the CPU queue the replay so launch gaps are not
timed. Implementations are timed round-robin after warm-up samples, so clock
drift hits all of them alike. Per-kernel times come from the profiler over the
same sequence.

Output check: every implementation, Humming included, must be within
max(1e-2, 3 x Humming's replay-to-replay spread) rel L2 of an fp32 reference
with Humming's bf16 rounding points. Humming is not deterministic: its
stream-K epilogue adds bf16x2 partials with atomicAdd, so the spread is
measured in the same run. Locally Humming sits 3-6e-3 from the reference.

Weights are random bytes in the rank-local checkpoint layout (w1 rows then w3
rows, low nibble first, E8M0 per 32). Cases are ``M:D`` with M = tokens x top-k
rows and D distinct experts.

``--ours module:factory`` adds our kernel. The factory gets the raw checkpoint
layout tensors and returns ``fn(hidden_states, topk_weights, topk_ids, out)``,
which must be CUDA-graph capturable.
"""

import argparse
import importlib
import json
import statistics

import torch

HIDDEN = 5120
INTERMEDIATE = 2304
NUM_EXPERTS = 384
TOP_K = 6
SWIGLU_LIMIT = 10.0
LAYER_NAME = "model.layers.3.ffn.experts"
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def make_random_weights(num_experts, hidden, inter, seed, device):
    gen = torch.Generator(device=device).manual_seed(seed)

    def rand_u8(*shape, low=0, high=256):
        return torch.randint(
            low, high, shape, generator=gen, dtype=torch.uint8, device=device
        )

    # Scale exponents 2^-8..2^-5 keep W13 outputs near the clamp limit.
    return {
        "w13_weight": rand_u8(num_experts, 2 * inter, hidden // 2),
        "w13_weight_scale": rand_u8(
            num_experts, 2 * inter, hidden // 32, low=119, high=123
        ),
        "w2_weight": rand_u8(num_experts, hidden, inter // 2),
        "w2_weight_scale": rand_u8(num_experts, hidden, inter // 32, low=119, high=123),
    }


def make_routing(tokens, distinct, num_experts, seed, device):
    if not TOP_K <= distinct <= tokens * TOP_K:
        raise ValueError(f"need {TOP_K} <= D <= {tokens * TOP_K}, got {distinct}")
    gen = torch.Generator().manual_seed(seed)
    experts = torch.randperm(num_experts, generator=gen)[:distinct]
    # Consecutive slots cycle through the D experts: distinct within a token.
    slots = torch.arange(tokens * TOP_K) % distinct
    topk_ids = experts[slots].view(tokens, TOP_K).to(torch.int32)
    topk_weights = torch.rand(tokens, TOP_K, generator=gen) + 0.1
    topk_weights /= topk_weights.sum(-1, keepdim=True)
    return topk_ids.to(device), topk_weights.to(device)


def build_humming(raw, num_experts, hidden, inter, device):
    """HummingIndexedExperts as fused_moe/oracle/mxfp4.py:1540-1559 builds it."""
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
    )
    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
        HummingIndexedExperts,
    )
    from vllm.model_executor.layers.quantization.utils.humming import (
        convert_to_humming_moe_kernel_format,
        get_humming_moe_quant_config,
    )

    moe_config = FusedMoEConfig(
        num_experts=num_experts,
        experts_per_token=TOP_K,
        hidden_dim=hidden,
        intermediate_size=inter,
        num_local_experts=num_experts,
        num_logical_experts=num_experts,
        activation=MoEActivation.SILU,
        device=device,
        routing_method=RoutingMethodType.TopK,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        in_dtype=torch.bfloat16,
        swiglu_limit=SWIGLU_LIMIT,
    )
    layer = torch.nn.Module()
    layer.moe_config = moe_config
    layer.params_dtype = torch.bfloat16
    layer.layer_name = LAYER_NAME
    for name, tensor in raw.items():
        param = torch.nn.Parameter(tensor.clone(), requires_grad=False)
        layer.register_parameter(name, param)
    convert_to_humming_moe_kernel_format(
        layer,
        quant_config={"quant_method": "mxfp4"},
        input_schema=None,
        allow_input_schema_fallback=False,
    )
    quant_config = get_humming_moe_quant_config(layer, gemm1_clamp_limit=SWIGLU_LIMIT)
    experts = HummingIndexedExperts(moe_config=moe_config, quant_config=quant_config)
    return experts, layer


def humming_impl(experts, layer, device):
    """experts.apply as the modular kernel calls it, workspaces per token count."""
    per_tokens = {}

    def fn(hidden_states, topk_weights, topk_ids, out):
        tokens = hidden_states.size(0)
        if tokens not in per_tokens:
            per_tokens[tokens] = humming_apply(experts, layer, tokens, device)
        per_tokens[tokens](hidden_states, topk_weights, topk_ids, out)

    return fn


def humming_apply(experts, layer, tokens, device):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    moe_config = experts.moe_config
    ws13_shape, ws2_shape, _ = experts.workspace_shapes(
        M=tokens,
        N=moe_config.intermediate_size,
        K=moe_config.hidden_dim,
        topk=TOP_K,
        global_num_experts=moe_config.num_experts,
        local_num_experts=moe_config.num_experts,
        expert_tokens_meta=None,
        activation=MoEActivation.SILU,
    )
    ws13 = torch.empty(ws13_shape, dtype=torch.bfloat16, device=device)
    ws2 = torch.empty(ws2_shape, dtype=torch.bfloat16, device=device)

    def fn(hidden_states, topk_weights, topk_ids, out):
        experts.apply(
            output=out,
            hidden_states=hidden_states,
            w1=layer.w13_weight,
            w2=layer.w2_weight,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=moe_config.num_experts,
            expert_map=None,
            a1q_scale=None,
            a2_scale=None,
            workspace13=ws13,
            workspace2=ws2,
            expert_tokens_meta=None,
            apply_router_weight_on_input=False,
        )

    return fn


def dequant_mxfp4(weight, scale):
    lut = torch.tensor(E2M1, device=weight.device)
    lut = torch.cat([lut, -lut])
    values = torch.stack([lut[(weight & 0xF).long()], lut[(weight >> 4).long()]], -1)
    values = values.flatten(-2)
    return values * torch.exp2(scale.float() - 127).repeat_interleave(32, -1)


def reference(raw, hidden_states, topk_weights, topk_ids, inter):
    """fp32 math with bf16 rounding at Humming's buffer boundaries."""
    x = hidden_states.float()
    out = torch.zeros_like(x)
    weights = {}
    for e in topk_ids.unique().tolist():
        weights[e] = (
            dequant_mxfp4(raw["w13_weight"][e], raw["w13_weight_scale"][e]),
            dequant_mxfp4(raw["w2_weight"][e], raw["w2_weight_scale"][e]),
        )
    for t in range(topk_ids.size(0)):
        for j in range(TOP_K):
            w13, w2 = weights[topk_ids[t, j].item()]
            gate_up = (x[t] @ w13.T).bfloat16().float()
            gate = gate_up[:inter].clamp(max=SWIGLU_LIMIT)
            up = gate_up[inter:].clamp(-SWIGLU_LIMIT, SWIGLU_LIMIT)
            act = (torch.nn.functional.silu(gate) * up).bfloat16().float()
            down = (act @ w2.T).bfloat16().float()
            out[t] += topk_weights[t, j] * down
    return out.bfloat16()


def compare(actual, expected):
    diff = (actual.float() - expected.float()).norm()
    return {
        "rel_l2": (diff / expected.float().norm()).item(),
        "max_abs": (actual.float() - expected.float()).abs().max().item(),
        "max_ref": expected.float().abs().max().item(),
    }


class ColdTimer:
    def __init__(self, flush_mb, sleep_cycles, device):
        self.flush = torch.empty(flush_mb << 20, dtype=torch.uint8, device=device)
        self.sleep_cycles = sleep_cycles

    def prologue(self):
        self.flush.zero_()
        torch.cuda._sleep(self.sleep_cycles)

    def time(self, graphs, samples):
        """Round-robin over graphs so clock drift hits every one alike."""
        events = {
            name: [
                (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                for _ in range(samples)
            ]
            for name in graphs
        }
        for i in range(samples):
            for name, graph in graphs.items():
                start, end = events[name][i]
                self.prologue()
                start.record()
                graph.replay()
                end.record()
        torch.accelerator.synchronize()
        return {
            name: [1e3 * s.elapsed_time(e) for s, e in pairs]
            for name, pairs in events.items()
        }

    def kernels(self, graph, samples):
        """Per-position kernel durations in us, prologue kernels removed."""
        from torch.profiler import ProfilerActivity, profile

        def cuda_kernels(prof):
            return sorted(
                (e.time_range.start, e.name, e.time_range.elapsed_us())
                for e in prof.events()
                if e.device_type == torch.autograd.DeviceType.CUDA
            )

        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            self.prologue()
            torch.accelerator.synchronize()
        prologue = {name for _, name, _ in cuda_kernels(prof)}
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(samples):
                self.prologue()
                graph.replay()
            torch.accelerator.synchronize()
        seq = [k for k in cuda_kernels(prof) if k[1] not in prologue]
        if not seq or len(seq) % samples:
            return [{"error": f"{len(seq)} kernels for {samples} samples"}]
        per = len(seq) // samples
        rows = []
        for i in range(per):
            durations = [seq[s * per + i][2] for s in range(samples)]
            rows.append({"name": seq[i][1][:120], **stats(durations)})
        return rows


def humming_spread(graph, out, args):
    """Max rel L2 between repeated replays: Humming's stream-K epilogue adds
    bf16x2 partials with atomicAdd (epilogue/gmem_writer.cuh:20-26,169)."""
    first = out.clone()
    worst = 0.0
    for _ in range(args.spread_replays):
        graph.replay()
        torch.accelerator.synchronize()
        worst = max(worst, compare(out, first)["rel_l2"])
    return worst


def stats(values):
    ordered = sorted(values)
    return {
        "median": statistics.median(ordered),
        "p90": ordered[min(len(ordered) - 1, int(0.9 * len(ordered)))],
        "min": ordered[0],
        "mean": statistics.fmean(ordered),
        "n": len(ordered),
    }


def capture(fn, args, out):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            fn(*args, out)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn(*args, out)
    return graph


def weight_bytes(raw, distinct, padded_n13, padded_k2):
    """Expert bytes one step reads: logical and as Humming stores them."""
    k13_bytes = raw["w13_weight"].shape[-1]
    n2 = raw["w2_weight"].shape[1]
    logical = sum(t[0].numel() * t.element_size() for t in raw.values())
    hidden = 2 * k13_bytes
    stored = (padded_n13 * (hidden // 2 + hidden // 32)) + (
        n2 * (padded_k2 // 2 + padded_k2 // 32)
    )
    return {"logical": logical * distinct, "humming": stored * distinct}


def load_ours(spec):
    module_name, _, attr = spec.partition(":")
    return getattr(importlib.import_module(module_name), attr)


def parse_cases(text):
    cases = []
    for item in text.split(","):
        rows, _, distinct = item.partition(":")
        if int(rows) % TOP_K:
            raise ValueError(f"M={rows} is not a multiple of top-k {TOP_K}")
        cases.append((int(rows) // TOP_K, int(distinct)))
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cases", default="6:6,12:12,36:21,36:36")
    parser.add_argument("--tp", type=int, default=4)
    parser.add_argument("--num-experts", type=int, default=NUM_EXPERTS)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--warmup-samples", type=int, default=50)
    parser.add_argument("--profile-samples", type=int, default=100)
    parser.add_argument("--flush-mb", type=int, default=128)
    parser.add_argument("--sleep-cycles", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tolerance", type=float, default=1e-2)
    parser.add_argument("--spread-replays", type=int, default=16)
    parser.add_argument("--ours", help="module:factory for our kernel")
    parser.add_argument(
        "--aa", action="store_true", help="also time a second Humming instance"
    )
    parser.add_argument("--out", help="write the JSON report here")
    args = parser.parse_args()
    if args.samples < 100:
        parser.error("--samples must be >= 100")

    from vllm.config import VllmConfig
    from vllm.forward_context import set_forward_context

    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    inter = INTERMEDIATE // args.tp
    raw = make_random_weights(args.num_experts, HIDDEN, inter, args.seed, device)
    experts, layer = build_humming(raw, args.num_experts, HIDDEN, inter, device)
    w13_config, w2_config = (experts.humming_configs[k] for k in ("w13", "w2"))
    impls = {"humming": humming_impl(experts, layer, device)}
    if args.aa:
        copy = build_humming(raw, args.num_experts, HIDDEN, inter, device)
        impls["humming_aa"] = humming_impl(*copy, device)
    if args.ours:
        factory = load_ours(args.ours)
        impls["ours"] = factory(
            raw,
            hidden=HIDDEN,
            intermediate=inter,
            num_experts=args.num_experts,
            top_k=TOP_K,
            swiglu_limit=SWIGLU_LIMIT,
            device=device,
        )

    import humming

    import vllm

    report = {
        "device": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
        "vllm": vllm.__version__,
        "humming": humming.__version__,
        "weights": "random",
        "tp": args.tp,
        "num_experts": args.num_experts,
        "flush_mb": args.flush_mb,
        "min_tolerance_rel_l2": args.tolerance,
        "cases": [],
    }
    timer = ColdTimer(args.flush_mb, args.sleep_cycles, device)
    vllm_config = VllmConfig()
    failed = set()
    for tokens, distinct in parse_cases(args.cases):
        rows = tokens * TOP_K
        seed = args.seed + 1000 * rows + distinct
        topk_ids, topk_weights = make_routing(
            tokens, distinct, args.num_experts, seed, device
        )
        gen = torch.Generator(device=device).manual_seed(seed)
        hidden_states = torch.randn(
            tokens, HIDDEN, generator=gen, device=device, dtype=torch.bfloat16
        )
        inputs = (hidden_states, topk_weights, topk_ids)
        case = {
            "rows": rows,
            "tokens": tokens,
            "distinct_experts": distinct,
            "weight_bytes": weight_bytes(
                raw, distinct, w13_config.shape_n, w2_config.shape_k
            ),
        }
        expected = reference(raw, *inputs, inter)
        outputs = {}
        # A graph holds no reference to the tensors it writes: keep every
        # output alive while its graph can replay, or the allocator hands
        # the memory to another graph's buffers.
        graphs, graph_outputs = {}, {}
        with set_forward_context(None, vllm_config, num_tokens=tokens):
            for name, fn in impls.items():
                graph_outputs[name] = torch.empty_like(hidden_states)
                graphs[name] = capture(fn, inputs, graph_outputs[name])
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
                "tb_per_s": {
                    k: v / total["median"] / 1e6
                    for k, v in case["weight_bytes"].items()
                },
            }
        case["humming_spread_rel_l2"] = spread
        case["tolerance_rel_l2"] = tolerance
        line = [f"M={rows} D={distinct}"]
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
            if name != "humming":
                case[f"{name}_vs_humming"] = compare(outputs[name], outputs["humming"])
        report["cases"].append(case)
        print(f"MEASURED {report['device']}: " + " | ".join(line), flush=True)

    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)
    if failed:
        raise SystemExit(f"{sorted(failed)} exceed the tolerance vs the reference")


if __name__ == "__main__":
    main()
