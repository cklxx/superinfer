# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Time our routed-expert kernels with all but N SMs parked (sm_starve.cu), cold
L2, so a small GPU sees a large one's per-SM bandwidth demand. Humming is left
out: it sizes its grids from the device's SM count.

    python superinfer/kernels/moe_gemm/proxy_time.py --free-sms 10 \
        --impls make_ours make_ours_stream

Prints the median and min microseconds per case and implementation.
"""

import argparse
import importlib.util
import os
import statistics
import sys
import time

import torch
from torch.utils.cpp_extension import load

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import moe_gemm  # noqa: E402

NUM_EXPERTS, INTER, TOP_K = 384, 576, 6


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--free-sms", type=int, required=True)
    parser.add_argument("--cases", default="6:6,12:12,36:21,36:36")
    parser.add_argument("--impls", nargs="+", required=True, help="moe_gemm factories")
    parser.add_argument("--samples", type=int, default=30)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location(
        "moe_gemm_bench", os.path.join(HERE, "../../bench/moe_gemm_bench.py")
    )
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    device = torch.device("cuda")
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    os.environ["SI_MOE_SMS"] = str(args.free_sms)
    starve = load(
        name="superinfer_sm_starve",
        sources=[os.path.join(HERE, "sm_starve.cu")],
        extra_cuda_cflags=["-O3"],
    )
    flags = torch.zeros(2, dtype=torch.int32, device=device)
    raw = bench.make_random_weights(NUM_EXPERTS, bench.HIDDEN, INTER, 0, device)
    impls = {}
    for name in args.impls:
        impls[name] = getattr(moe_gemm, name)(
            raw,
            hidden=bench.HIDDEN,
            intermediate=INTER,
            num_experts=NUM_EXPERTS,
            top_k=TOP_K,
            swiglu_limit=10.0,
            device=device,
        )
    flush = torch.empty(256 << 20, dtype=torch.uint8, device=device)
    start, end = (torch.Event(enable_timing=True) for _ in range(2))
    print(f"free SMs {args.free_sms} of {sms}, samples {args.samples}")
    for case in args.cases.split(","):
        rows, distinct = map(int, case.split(":"))
        tokens = rows // TOP_K
        ids, weights = bench.make_routing(tokens, distinct, NUM_EXPERTS, 7, device)
        x = torch.randn(tokens, bench.HIDDEN, device=device).bfloat16()
        out = torch.empty_like(x)
        line = [f"{rows}:{distinct}"]
        for name, fn in impls.items():
            deadline = time.time() + 1.0  # leave the idle clock state
            while time.time() < deadline:
                fn(x, weights, ids, out)
            samples = []
            for _ in range(args.samples):
                flush.zero_()
                starve.occupy(flags, sms - args.free_sms)
                start.record()
                fn(x, weights, ids, out)
                end.record()
                starve.release(flags)
                torch.accelerator.synchronize()
                samples.append(start.elapsed_time(end) * 1e3)
            line.append(
                f"{name} {statistics.median(samples):.1f} (min {min(samples):.1f})"
            )
        print("  ".join(line) + " us")


if __name__ == "__main__":
    main()
