# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measurement only: what right before the layer launch slows it (I6)?

Run 16 (H200, in-kernel span): the launch right after the harness's memset
flush ends at 41.98 us (job 24); with an 11 us 1.3 MB read kernel between the
flush and the launch it ends at 47.10 (tlb_pool_bench, another process), as
slow as with the mHC side work S co-running (46.34), and in the same weight
phases. One process, front half on, S off unless named; per layer type:

- ``none``: the flush, then the launch (job 24's case);
- ``empty``: a one-element fill between them;
- ``sleep``: a spin kernel of about the read kernel's length, no memory traffic;
- ``read``: the 1.3 MB read kernel (tlb_pool_bench's control);
- ``clean none`` / ``clean read``: L2 left full of clean lines (the "read"
  flush) instead of dirty ones;
- ``S`` / ``S read``: S co-running, without / with the read kernel first.

Each timeline also prints the SM clock over the launches (clock64 over
globaltimer per CTA), to rule clocks in or out.

Each case is check_back_half's ``timeline``; the "end" row's last CTA is the
in-kernel span.

    python3 superinfer/bench/pred_bench.py [--runs 50]

Prints ``PRED-BENCH DONE``.
"""

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "superinfer/kernels/attn_layer"))
sys.path.insert(0, str(ROOT / "superinfer/bench"))
sys.path.append(str(ROOT))
import check_back_half as cb  # noqa: E402
import s_overlap_bench as sob  # noqa: E402

from superinfer.kernels.attn_layer import back_half as bh  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=50)
    a = ap.parse_args()
    dev = torch.device("cuda")
    side = torch.cuda.Stream()
    label = ["MEASURED" if torch.cuda.get_device_capability(dev) == (9, 0) else "LOCAL"]
    if label[0] == "MEASURED":
        s = sob.make_s(dev, side, label)
    else:
        x = torch.randn(6, 4 * 5120, device=dev)
        fn = torch.randn(24, 4 * 5120, device=dev)

        def s():
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                x @ fn.T

    near = torch.zeros(20480 * 64, dtype=torch.uint8, device=dev)[::64]
    one = torch.zeros(1, device=dev)
    w = torch.randn(4096, 4096, device=dev)
    for _ in range(400):
        w @ w  # leave the idle clock
    read_us = cb.time_graph(near.sum, lambda: None, 50)[1]
    cycles = 1 << 20
    per_cycle = cb.time_graph(lambda: torch.cuda._sleep(cycles), lambda: None, 20)[1]
    spin = int(cycles * read_us / per_cycle)
    print(f"{label[0]} read kernel p50 {read_us:.2f} us; sleep {spin} cycles")

    def before(*pre, with_s=False):
        def around(launch):
            for p in pre:
                p()
            if with_s:
                s()
            launch()
            torch.cuda.current_stream().wait_stream(side)

        return around

    cases = (
        ("none", "memset", None),
        ("empty", "memset", before(one.zero_)),
        ("sleep", "memset", before(lambda: torch.cuda._sleep(spin))),
        ("read", "memset", before(near.sum)),
        ("clean none", "read", None),
        ("clean read", "read", before(near.sum)),
        ("S", "memset", before(with_s=True)),
        ("S read", "memset", before(near.sum, with_s=True)),
    )
    for ratio in (0, 2):
        inp = cb.make_inputs(6, ratio, ratio + 1, dev)
        packed = (
            bh.pack_tiles(*bh.requant_exact(inp["wa"])),
            bh.pack_tiles(*bh.requant_exact(inp["wb"])),
        )
        fa = cb.front_args(cb.make_front(inp, ratio + 11, dev))
        for name, flush, around in cases:
            print(f"=== {label[0]} ratio {ratio} {name}", flush=True)
            cb.timeline(inp, packed, a.runs, ratio, flush, False, fa, around)
    print("PRED-BENCH DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
