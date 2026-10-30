# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measurement only (job 21, INDEXER_LAYERS.md §5): M1 the standalone
candidate indexer at 512 / 1024 / 2048 candidate blocks, M2 the dense S2+S3
launch at the trace's lengths, M3 the regular layer launch with its grid capped
(SUPERINFER_ATTN_GRID_CAP), output checked against the full grid. CUDA-graph
replays, 96 MB memset flush before each, p10 / p50 / p90 us.

    python superinfer/kernels/attn_layer/bench_indexer_layers.py
"""

import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_back_half as cb  # noqa: E402
import check_indexer as ci  # noqa: E402

from superinfer.kernels.attn_layer import back_half as bh  # noqa: E402
from superinfer.kernels.attn_layer import indexer  # noqa: E402

N = int(os.environ.get("SAMPLES", 200))


def warm(dev):
    a = torch.randn(4096, 4096, device=dev)
    for _ in range(200):
        a @ a


def report(name, fn, flush):
    warm("cuda")
    p10, p50, p90 = cb.time_graph(fn, flush, N)
    print(f"MEASURED {name}: p10 {p10:.2f} p50 {p50:.2f} p90 {p90:.2f} us", flush=True)


def main() -> int:
    dev = torch.device("cuda")
    flush = cb.make_flush("memset", dev)
    inp = cb.make_inputs(6, 1, seed=2, device=dev)

    # M1: scoring + top 512 over the candidate blocks (8 positions each).
    q = torch.randn(6, 32, 128, device=dev).to(torch.float8_e4m3fn)
    w = torch.randn(6, 32, device=dev)
    top = torch.empty(6, 512, dtype=torch.int32, device=dev)
    for blocks in (512, 1024, 2048):
        ix = cb.make_index(inp, 22, dev, n_ctx=blocks * 8)

        def m1(ix=ix):
            indexer.launch(q, w, ix["cache"], ix["bt"], 6, ix["lens"], ix["cand"], top)

        report(f"M1 candidate indexer, {blocks} blocks", m1, flush)

    # M2: dense logits + grid top 512 over L positions (ratio 2 = L / 2).
    gen = torch.Generator().manual_seed(0)
    for n in (4_096, 32_768, 65_536, 68_000, 94_000, 136_000, 150_000, 188_000):
        c = ci.make_case([n], 6, True, gen, dev, dense=True)

        def m2(c=c, n=n):
            indexer.launch_dense(
                c["q"], c["w"], c["cache"], c["bt"], c["lens"], n, c["out"]
            )

        report(f"M2 dense S2+S3, {n} positions", m2, flush)
        del c

    # M3: the regular layer launch (front half) on a capped grid.
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    for ratio in (0, 2, 1):
        inp = cb.make_inputs(6, ratio, seed=ratio + 1, device=dev)
        packed = (
            bh.pack_tiles(*bh.requant_exact(inp["wa"])),
            bh.pack_tiles(*bh.requant_exact(inp["wb"])),
        )
        fa = cb.front_args(cb.make_front(inp, ratio + 11, dev))
        args = cb.kernel_args(inp)
        ref = None
        for k in (0, 16, 32, 48):
            os.environ["SUPERINFER_ATTN_GRID_CAP"] = str(sms - k)
            out = torch.empty(6, bh.HIDDEN, dtype=torch.bfloat16, device=dev)
            cache = inp["swa_cache"].clone()

            def run(out=out, cache=cache, args=args, packed=packed, fa=fa):
                bh.launch(None, cache, *args[2:], *packed, out, front=fa)

            run()
            torch.accelerator.synchronize()
            same = "ref" if ref is None else str(torch.equal(out, ref))
            ref = out.clone() if ref is None else ref
            report(
                f"M3 layer launch ratio {ratio}, grid {sms - k} (bitwise {same})",
                run,
                flush,
            )
        os.environ.pop("SUPERINFER_ATTN_GRID_CAP")
    print("BENCH-INDEXER-LAYERS DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
