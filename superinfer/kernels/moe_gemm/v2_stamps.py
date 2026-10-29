# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Where moe_gemm_v2's time goes, per CTA, from an SI_MOE_STAMPS=1 build.

    SI_MOE_STAMPS=1 PYTHONPATH=superinfer/bench:superinfer/kernels/moe_gemm \
        python superinfer/kernels/moe_gemm/v2_stamps.py --cases 36:21,36:36

Same random weights and routing as moe_gemm_bench.py. Each sample flushes L2
and replays the CUDA graph once. Medians over samples of per-CTA medians:
consumer warp 0's share of time waiting for a full stage, the producer's share
waiting for an empty slot, when W13 ends, and how long W2 waits for h.
"""

import argparse
import statistics

import moe_gemm
import moe_gemm_bench as bench
import torch


def summarize(stamps):
    s = stamps[stamps[:, 7] != 0].double()
    t0 = s[:, 0].min()
    return {
        "window_us": (s[:, 7].max() - t0).item() / 1e3,
        "consumer_wait": (s[:, 2] / s[:, 3]).median().item(),
        "producer_wait": (s[:, 4] / s[:, 3]).median().item(),
        "w13_end_us": (s[:, 5] - t0).median().item() / 1e3,
        "w13_end_max_us": (s[:, 5] - t0).max().item() / 1e3,
        "h_wait_us": (s[:, 6] - s[:, 5]).clamp(min=0).median().item() / 1e3,
        "ctas": len(s),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--cases", default="36:21,36:36")
    parser.add_argument("--num-experts", type=int, default=bench.NUM_EXPERTS)
    parser.add_argument("--tp", type=int, default=4)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not moe_gemm.V2_KNOBS["SI_STAMPS"]:
        parser.error("build with SI_MOE_STAMPS=1")

    device = torch.device("cuda")
    inter = bench.INTERMEDIATE // args.tp
    raw = bench.make_random_weights(
        args.num_experts, bench.HIDDEN, inter, args.seed, device
    )
    fn = moe_gemm.make_ours_v2(
        raw,
        hidden=bench.HIDDEN,
        intermediate=inter,
        num_experts=args.num_experts,
        top_k=bench.TOP_K,
        swiglu_limit=bench.SWIGLU_LIMIT,
        device=device,
    )
    ext = moe_gemm.load_extension_v2()
    timer = bench.ColdTimer(128, 200_000, device)
    for tokens, distinct in bench.parse_cases(args.cases):
        seed = args.seed + 1000 * tokens * bench.TOP_K + distinct
        topk_ids, topk_weights = bench.make_routing(
            tokens, distinct, args.num_experts, seed, device
        )
        x = torch.randn(tokens, bench.HIDDEN, device=device, dtype=torch.bfloat16)
        out = torch.empty_like(x)
        graph = bench.capture(fn, (x, topk_weights, topk_ids), out)
        for _ in range(50):  # clocks up
            timer.prologue()
            graph.replay()
        rows = []
        for _ in range(args.samples):
            ext.take_stamps()
            timer.prologue()
            graph.replay()
            torch.accelerator.synchronize()
            rows.append(summarize(ext.take_stamps()))
        medians = {k: statistics.median(r[k] for r in rows) for k in rows[0]}
        print(
            f"MEASURED {torch.cuda.get_device_name(device)} "
            f"M={tokens * bench.TOP_K} D={distinct}: "
            + ", ".join(f"{k} {v:.3g}" for k, v in medians.items()),
            flush=True,
        )


if __name__ == "__main__":
    main()
