# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DSpark fused Markov sampling loop with the bias GEMM per position (off)
against SUPERINFER_DSPARK_MARKOV_FUSED_BIAS's in-kernel bias (on), each
captured in its own CUDA graph at DeepSeek-V4.1 shapes (replicated
[129280, 256] BF16 head, 5 draft positions).

The off/on difference is what the drafter graph should lose per step. Before
timing, both arms must agree bitwise on exact-sum weights; the agreement on
random weights (last-bit bias differences) is printed for information.

Run: python benchmarks/kernels/benchmark_dspark_markov_fused_bias.py [--sweep]
(--sweep also times other in-kernel bias launches: rank chunk, stages, warps;
--profile-arm off|on replays one arm 3 times inside an NVTX range "ks", for ncu).
"""

import argparse
import statistics

import torch
import torch.nn.functional as F

from vllm.v1.worker.gpu.spec_decode.dspark import fused_sample
from vllm.v1.worker.gpu.spec_decode.dspark.fused_sample import (
    DSparkFusedMarkovSampler,
)

DEVICE = torch.device("cuda")
QUERY = 6  # draft query rows per request; the anchor token is the first


def make_case(args, exact: bool, seed: int):
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    v, r, n, reqs = args.vocab, args.rank, args.steps, args.reqs

    def weight():
        if exact:
            w = torch.randint(-1, 2, (v, r), generator=g, device=DEVICE)
            return w.to(torch.bfloat16)
        w = torch.randn(v, r, generator=g, device=DEVICE) * 0.05
        return w.to(torch.bfloat16)

    dtype = getattr(torch, args.base_dtype)
    states = torch.arange(reqs, device=DEVICE)
    temperature = torch.full((reqs,), args.temperature, device=DEVICE)
    return dict(
        embed=weight(),
        head=weight() / 16 if exact else weight(),
        base=(torch.randn(reqs, n, v, generator=g, device=DEVICE) * 4).to(dtype),
        input_ids=torch.randint(
            0, v, (reqs * QUERY,), generator=g, device=DEVICE, dtype=torch.int32
        ),
        idx_mapping=states.repeat_interleave(n),
        sample_pos=torch.arange(reqs * n, device=DEVICE) + 100,
        temperature=temperature,
        seeds=torch.randint(0, 2**62, (reqs,), generator=g, device=DEVICE),
    )


def make_arm(args, case, fused: bool):
    sampler = DSparkFusedMarkovSampler(
        args.reqs, args.vocab, case["embed"], use_fp64=False
    )
    cache = torch.zeros(
        args.reqs, args.steps, args.vocab, dtype=case["base"].dtype, device=DEVICE
    )
    tokens = torch.zeros(args.reqs, args.steps, dtype=torch.int64, device=DEVICE)
    head = case["head"]

    def run():
        embed = sampler.embed_anchor(case["input_ids"], QUERY, args.reqs)
        for i in range(args.steps):
            sampler.sample_step(
                case["base"],
                None if fused else F.linear(embed, head),
                i,
                case["idx_mapping"],
                case["sample_pos"],
                case["temperature"],
                case["seeds"],
                cache,
                tokens,
                head=head if fused else None,
            )

    run()
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    graph.replay()
    torch.accelerator.synchronize()
    return graph, cache, tokens


def check(args) -> None:
    case = make_case(args, exact=True, seed=0)
    _, off_cache, off_tokens = make_arm(args, case, fused=False)
    _, on_cache, on_tokens = make_arm(args, case, fused=True)
    assert torch.equal(on_tokens, off_tokens), (on_tokens, off_tokens)
    assert torch.equal(on_cache, off_cache)
    print("exact-sum weights: tokens and logits cache bitwise equal: PASS")
    agree, total, max_diff = 0, 0, 0.0
    for seed in range(1, 21):
        case = make_case(args, exact=False, seed=seed)
        _, off_cache, off_tokens = make_arm(args, case, fused=False)
        _, on_cache, on_tokens = make_arm(args, case, fused=True)
        agree += int((on_tokens == off_tokens).sum())
        total += on_tokens.numel()
        diff = (on_cache.float() - off_cache.float()).abs().max().item()
        max_diff = max(max_diff, diff)
    print(
        f"random weights (20 seeds): draft tokens equal {agree}/{total}, "
        f"max |logits cache diff| {max_diff:.3g} (info only)"
    )


SWEEP = ((16, 1, 8), (32, 2, 4), (32, 2, 8), (32, 3, 8), (64, 2, 8), (64, 3, 16))


def bench(args) -> None:
    case = make_case(args, exact=False, seed=1)
    graphs = {"off": make_arm(args, case, fused=False)[0]}
    default = (
        fused_sample._RANK_CHUNK,
        fused_sample._RANK_STAGES,
        fused_sample._FUSED_BIAS_WARPS,
    )
    for launch in SWEEP if args.sweep else (default,):
        (
            fused_sample._RANK_CHUNK,
            fused_sample._RANK_STAGES,
            fused_sample._FUSED_BIAS_WARPS,
        ) = launch
        name = (
            "on"
            if launch == default
            else "on chunk {} stages {} warps {}".format(*launch)
        )
        try:
            graphs[name] = make_arm(args, case, fused=True)[0]
        except Exception as e:  # e.g. out of shared memory on this GPU
            print(f"{name}: skipped ({type(e).__name__})")
    (
        fused_sample._RANK_CHUNK,
        fused_sample._RANK_STAGES,
        fused_sample._FUSED_BIAS_WARPS,
    ) = default
    # Larger than the H200's 50 MB L2: each replay starts cold, as after the
    # draft LM head in the drafter graph.
    flush = torch.empty(256 << 20, dtype=torch.uint8, device=DEVICE)
    times: dict[str, list[float]] = {name: [] for name in graphs}
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    for it in range(args.warmup + args.iters):
        names = list(graphs)
        for name in names if it % 2 == 0 else reversed(names):
            flush.zero_()
            start.record()
            graphs[name].replay()
            end.record()
            end.synchronize()
            if it >= args.warmup:
                times[name].append(start.elapsed_time(end) * 1e3)
    head_bytes = args.steps * args.vocab * args.rank * 2
    print(
        f"vocab {args.vocab} rank {args.rank} steps {args.steps} reqs {args.reqs} "
        f"base {args.base_dtype} T {args.temperature} "
        f"GPU {torch.cuda.get_device_name()} iters {args.iters}"
    )
    med = {}
    for name, ts in times.items():
        ts.sort()
        med[name] = statistics.median(ts)
        p10, p90 = ts[len(ts) // 10], ts[len(ts) * 9 // 10]
        print(
            f"{name}: median {med[name]:7.1f} us  p10 {p10:7.1f}  p90 {p90:7.1f}  "
            f"head stream {head_bytes / med[name] / 1e6:5.2f} TB/s"
        )
    for name in med:
        if name != "off":
            print(f"{name} - off: {med[name] - med['off']:+.1f} us per step (median)")


def profile(args) -> None:
    case = make_case(args, exact=False, seed=1)
    graph = make_arm(args, case, fused=args.profile_arm == "on")[0]
    torch.cuda.nvtx.range_push("ks")
    for _ in range(3):
        graph.replay()
    torch.accelerator.synchronize()
    torch.cuda.nvtx.range_pop()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--vocab", type=int, default=129280)
    parser.add_argument("--rank", type=int, default=256)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--reqs", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--base-dtype", default="float32")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--skip-check", action="store_true")
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--profile-arm", choices=("off", "on"))
    args = parser.parse_args()
    if args.profile_arm:
        profile(args)
        return
    if not args.skip_check:
        check(args)
    bench(args)


if __name__ == "__main__":
    main()
