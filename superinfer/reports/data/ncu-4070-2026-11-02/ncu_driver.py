# SPDX-License-Identifier: Apache-2.0
"""Run one MoE layer for Nsight Compute on a local sm_89 GPU.

`--which pipeline`: the P0 pipelined kernel (reduced sm_89 build, dynamic
claims, claim-ahead 1, unstamped), from the executed source of run 37
(`git show ba7fb290f:superinfer/kernels/moe_gemm/{pipeline.cu,pipeline.py,
check_pipeline.py,expert_union.cuh,mxfp4_tile.cuh}` into --src).
`--which ring`: the shipped w13_ring -> w13_act -> w2_ring -> w2_sum chain.
Both use M2's fixture (check_pipeline.build_layer, recorded D22 row). Both are
rebuilt with -lineinfo, so the SASS maps to source. Each runs 3 warm-ups, then
the launch ncu profiles (--launch-skip 3 per kernel name).
"""

import argparse
import json
import os
from pathlib import Path
import sys

import torch

REPO = Path(__file__).resolve().parents[3]
MOE = REPO / "kernels/moe_gemm"
ROUTES = REPO / "reports/data/r31-w13-context-2026-11-02/harness/routes-d22.json"
FLAGS = ["-O3", "-lineinfo", "-gencode=arch=compute_89,code=sm_89"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=("pipeline", "ring"), required=True)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--layer", type=int, default=0)
    args = ap.parse_args()
    sys.path[:0] = [str(args.src), str(MOE), str(REPO / "bench")]
    from torch.utils.cpp_extension import load

    import check_pipeline as chk
    import moe_gemm
    import pipeline

    dev = torch.device("cuda")
    assert torch.cuda.get_device_capability(dev) == (8, 9), "sm_89 only"
    if args.which == "pipeline":
        pipeline._ext[(1, 0)] = load(
            name="ncu_moe_pipeline_r1",
            sources=[str(args.src / "pipeline.cu")],
            extra_cuda_cflags=FLAGS + ["-DSI_PIPE_REDUCED=1", "-DSI_PIPE_MUTANT=0"])
    else:
        moe_gemm._stream_ext = load(
            name="ncu_moe_stream_" + "_".join(map(str, moe_gemm.STREAM_KNOBS.values())),
            sources=[str(MOE / "stream.cu")],
            extra_cuda_cflags=FLAGS + [f"-D{k}={v}" for k, v in moe_gemm.STREAM_KNOBS.items()])
    rows = json.loads(ROUTES.read_text())["rows"]
    layer = chk.build_layer(args.layer, rows[args.layer]["ids"], dev, oracle=False)
    x, w, ids = layer["x"], layer["w"], layer["ids"]
    out = torch.empty_like(x)
    if args.which == "pipeline":
        fn = pipeline.pipelined(layer["routed"], layer["stand_in"], pipeline.make_scratch(dev),
                                num_experts=chk.EXPERTS, swiglu_limit=chk.LIMIT)
    else:
        fn = moe_gemm.routed_stream(*layer["routed"],
                                    moe_gemm.make_stream_scratch(chk.HIDDEN, chk.INTER, chk.EXPERTS, dev),
                                    num_experts=chk.EXPERTS, intermediate=chk.INTER,
                                    swiglu_limit=chk.LIMIT)
    for _ in range(4):  # 3 warm-ups + the profiled launch
        fn(x, w, ids, out)
    torch.accelerator.synchronize()
    assert torch.isfinite(out).all()
    print(f"NCU-DRIVER {args.which} layer {args.layer} D={len(set(rows[args.layer]['ids']))} "
          f"knobs {moe_gemm.STREAM_KNOBS} done", flush=True)


if __name__ == "__main__":
    main()
