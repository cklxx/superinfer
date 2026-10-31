# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-warp timeline of stream.cu's two streaming kernels at one case, cold L2.

    SI_MOE_DIAG=SI_STAMPS python superinfer/kernels/moe_gemm/stream_stamps.py 36:21

Add SI_NOCOMPUTE to SI_MOE_DIAG to time the loads alone (outputs are wrong).
``--free-sms N`` parks a spinner on all but N SMs (sm_starve.cu) and sizes the
grids for N, so a small GPU sees a large one's per-SM bandwidth demand.
Per kernel: warp start, streaming start (first batch in flight, x staged /
h ready; act with SI_MOE_EARLY_H >= 1: past its wait on W13) and end, in us
from the first W13 warp, the items (K groups) per warp, plus the routed
weight bytes over [streaming start p50, last end].
``--dump FILE`` writes the per-warp rows (kernel, warp, start, stream, end,
smid, items) as CSV.
"""

import argparse
import importlib.util
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import moe_gemm  # noqa: E402

NUM_EXPERTS, INTER, TOP_K = 384, 576, 6
# Routed weight bytes read per expert (the used 1152 W13 rows, 576 W2 K):
# packed weights plus e8m0 scales.
BYTES13, BYTES2 = 1152 * 5120 * 17 // 32, 5120 * 576 * 17 // 32


def quantile(v, p):
    return float(v.sort().values[int(p * (len(v) - 1))])


def main():
    if "SI_STAMPS" not in moe_gemm.DIAG:
        raise SystemExit("set SI_MOE_DIAG=SI_STAMPS")
    spec = importlib.util.spec_from_file_location(
        "moe_gemm_bench", os.path.join(HERE, "../../bench/moe_gemm_bench.py")
    )
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    parser = argparse.ArgumentParser()
    parser.add_argument("case", nargs="?", default="36:21")
    parser.add_argument("--free-sms", type=int, default=0)
    parser.add_argument("--dump")
    args = parser.parse_args()
    rows, distinct = map(int, args.case.split(":"))
    tokens = rows // TOP_K
    device = torch.device("cuda")
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    starve = None
    if args.free_sms:
        from torch.utils.cpp_extension import load

        starve = load(
            name="superinfer_sm_starve",
            sources=[os.path.join(HERE, "sm_starve.cu")],
            extra_cuda_cflags=["-O3"],
        )
        flags = torch.zeros(2, dtype=torch.int32, device=device)
        os.environ["SI_MOE_SMS"] = str(args.free_sms)
    raw = bench.make_random_weights(NUM_EXPERTS, bench.HIDDEN, INTER, 0, device)
    fn = moe_gemm.make_ours_stream(
        raw,
        hidden=bench.HIDDEN,
        intermediate=INTER,
        num_experts=NUM_EXPERTS,
        top_k=TOP_K,
        swiglu_limit=10.0,
        device=device,
    )
    ext = moe_gemm.load_stream_extension()
    ids, weights = bench.make_routing(tokens, distinct, NUM_EXPERTS, 7, device)
    x = torch.randn(tokens, bench.HIDDEN, device=device).bfloat16()
    out = torch.empty_like(x)
    flush = torch.empty(256 << 20, dtype=torch.uint8, device=device)
    deadline = time.time() + 2.0  # leave the idle clock state
    while time.time() < deadline:
        fn(x, weights, ids, out)
    flush.zero_()
    torch.accelerator.synchronize()
    if starve:
        starve.occupy(flags, sms - args.free_sms)
    fn(x, weights, ids, out)
    if starve:
        starve.release(flags)
    torch.accelerator.synchronize()
    stamps = torch.tensor(ext.take_stamps()).view(3, -1, 5)
    grid13, grid2 = moe_gemm.stream_grids(device)
    used = [
        s[s[:, 2] > 0]
        for s in (stamps[0, : grid13 * 8], stamps[1, : grid2 * 8], stamps[2])
    ]
    t0 = int(used[0][:, 0].min())
    # Act rows older than this call's W13 are left from the warm-up calls.
    used = [s[s[:, 0] >= t0] for s in used]
    for name, s, nbytes in zip(("w13", "w2", "act"), used, (BYTES13, BYTES2, 0)):
        if not len(s):
            continue
        start, stream, end = ((s[:, i] - t0).double() / 1e3 for i in range(3))
        if not nbytes:  # w13_act_loop (SI_MOE_EARLY_H >= 1): stream = past its wait
            print(
                f"act: warps {len(s)}  start {quantile(start, 0):.1f}.."
                f"{quantile(start, 1):.1f}  ready p50 {quantile(stream, 0.5):.1f} "
                f"max {quantile(stream, 1):.1f}  end p50 {quantile(end, 0.5):.1f} "
                f"max {quantile(end, 1):.1f} us  rounds {int(s[:, 4].max())}"
            )
            continue
        span = quantile(end, 1) - quantile(stream, 0.5)
        print(
            f"{name}: warps {len(s)} SMs {len(set(s[:, 3].tolist()))}  start "
            f"{quantile(start, 0):.1f}..{quantile(start, 1):.1f}  stream-start p50 "
            f"{quantile(stream, 0.5):.1f} max {quantile(stream, 1):.1f}  end p10 "
            f"{quantile(end, 0.1):.1f} p50 {quantile(end, 0.5):.1f} p90 "
            f"{quantile(end, 0.9):.1f} max {quantile(end, 1):.1f} us  items "
            f"{int(s[:, 4].min())}..{int(s[:, 4].max())}  "
            f"{distinct * nbytes / span / 1e6:.3f} TB/s"
        )
    if args.dump:
        with open(args.dump, "w") as f:
            f.write("kernel,warp,start,stream,end,smid,items\n")
            for k, name in enumerate(("w13", "w2", "act")):
                for w, row in enumerate(stamps[k].tolist()):
                    if row[2] > 0:
                        t = [(v - t0) / 1e3 for v in row[:3]]
                        f.write(
                            f"{name},{w},{t[0]:.3f},{t[1]:.3f},{t[2]:.3f},"
                            f"{row[3]},{row[4]}\n"
                        )


if __name__ == "__main__":
    main()
