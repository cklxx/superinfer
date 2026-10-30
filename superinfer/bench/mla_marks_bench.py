# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measurement only: where the layer launch's MLA step goes.

The regular layer launch (``back_half.launch``) with per-CTA marks inside
``mla_task`` (task start, SWA record ready, gather issued and converted, Q
tiles ready, Q loaded), for ratio 0 and 2, front half off / on, and the mHC
side-stream work S off / on (si-moe's ``make_s``: vLLM's
``mhc_pre_delayed_overlap`` on a side stream, enqueued before the launch, as
at a serving boundary). Each case is check_back_half's ``timeline``: per mark,
the earliest / median / latest CTA and the per-CTA time since the previous
mark, median over launches after a memset flush. The "end" row's latest CTA
is the in-kernel span (first CTA start to last CTA end), the figure to set
beside an nsys kernel duration.

    python3 superinfer/bench/mla_marks_bench.py [--runs 50]

Prints ``MLA-MARKS DONE``.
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
    args = ap.parse_args()
    dev = torch.device("cuda")
    side = torch.cuda.Stream()
    label = ["MEASURED"]
    if torch.cuda.get_device_capability(dev)[0] >= 9:
        s = sob.make_s(dev, side, label)
    else:
        # Off SM90 (TileLang's stats kernel does not build on every host): a
        # GEMM of S's prenorm shape on the side stream, shape only.
        label[0] = "LOCAL"
        x = torch.randn(6, 4 * 5120, device=dev)
        fn = torch.randn(24, 4 * 5120, device=dev)

        def s():
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                x @ fn.T

    def with_s(launch):
        s()
        launch()
        torch.cuda.current_stream().wait_stream(side)

    for ratio, cmp_len in ((0, 0), (2, 0)):
        inp = cb.make_inputs(6, ratio, ratio + 1, dev, cmp_len)
        packed = (
            bh.pack_tiles(*bh.requant_exact(inp["wa"])),
            bh.pack_tiles(*bh.requant_exact(inp["wb"])),
        )
        fa = cb.front_args(cb.make_front(inp, ratio + 11, dev))
        for front in (None, fa):
            for with_side in (False, True):
                print(
                    f"=== {label[0]} ratio {ratio} cmp {cmp_len} "
                    f"front {int(front is not None)} "
                    f"S {int(with_side)}",
                    flush=True,
                )
                cb.timeline(
                    inp, packed, args.runs, ratio, "memset", False, front,
                    with_s if with_side else None,
                )  # fmt: skip
    print("MLA-MARKS DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
