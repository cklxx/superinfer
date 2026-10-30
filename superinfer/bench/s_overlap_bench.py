# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measurement only: does the mHC side-stream work (S) stretch the attention
layer launch it runs beside? One GPU, no weights.

S is vLLM's own ``mhc_pre_delayed_overlap`` with the fused all-reduce's layer
input given, as at a serving boundary: the TF32 prenorm GEMM and the stats
epilogue on the mHC stream (M=6, hc 4, hidden 5120). The layer is si-attn's
persistent launch (``back_half.launch`` with the front half, check_back_half's
builders). Each case is a CUDA graph replayed after a 96 MB memset flush; p10 /
p50 / p90 us:

- ``layer``: the launch alone, full grid; ``S``: S alone;
- ``layer+S``: S enqueued on its stream, then the launch on the main stream,
  then the join (serving's order); stretch = layer+S - layer;
- with ``--caps``: the launch on 132 - k CTAs, alone and with S (S on the k
  freed SMs if the carveouts allow), and ``layer->S``: the same with the launch
  enqueued before S (S still forks from the point before the launch), which
  tells "S wider than k" from "not enough SMs" and previews issuing S later.

First, one profiler pass over S prints each S kernel's name, grid and block:
the cap frees enough only if S launches <= k CTAs.

Layer types: ratio 0 (window only) and ratio 2 (compressed, top-512 rows at
4K and 136K context). Run once as is (MaxShared carveout on the layer kernel)
and once with SUPERINFER_ATTN_NO_CARVEOUT=1 (as on main); the two must use
separate SUPERINFER_ATTN_BUILD dirs only if the source differs (it does not).
Without DeepGEMM (not SM90) the TF32 prenorm GEMM is an FP32 torch stand-in
and every line is labeled LOCAL.

    python3 superinfer/bench/s_overlap_bench.py [--caps 16 32] [--samples 200]
"""

import argparse
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "superinfer/kernels/attn_layer"))
sys.path.append(str(ROOT))
import check_back_half as cb  # noqa: E402

from superinfer.kernels.attn_layer import back_half as bh  # noqa: E402

HC, HIDDEN, MIX, ROWS = 4, 5120, 24, 6


def make_s(dev, side, label):
    import vllm.utils.deep_gemm as dg
    from vllm.models.deepseek_v41.nvidia.ops.mhc import mhc_pre_delayed_overlap

    if not dg.is_deep_gemm_supported():
        label[0] = "LOCAL"

        def prenorm(x, fn, out, sqrsum, splits):
            out.zero_()
            sqrsum.zero_()
            out[0] = x.float() @ fn.T
            sqrsum[0] = x.float().square().sum(-1)

        dg.tf32_hc_prenorm_gemm = prenorm
    gen = torch.Generator(device=dev).manual_seed(20261030)
    residual = torch.randn(ROWS, HC, HIDDEN, device=dev, generator=gen).bfloat16()
    fn = 0.002 * torch.randn(MIX, HC * HIDDEN, device=dev, generator=gen)
    scale = 0.5 + torch.rand(3, device=dev, generator=gen)
    base = 0.1 * torch.randn(MIX, device=dev, generator=gen)
    norm = (1 + 0.1 * torch.randn(HIDDEN, device=dev, generator=gen)).bfloat16()
    pre = torch.rand(ROWS, HC, device=dev, generator=gen)
    layer_input = torch.empty(ROWS, HIDDEN, device=dev, dtype=torch.bfloat16)

    def s():
        mhc_pre_delayed_overlap(
            residual, fn, scale, base, 1e-20, 1e-6, 1e-6, 2.0, 20,
            pre_mix=pre, norm_weight=norm, norm_eps=1e-6, stream=side,
            layer_input=layer_input,
        )  # fmt: skip

    return s


def s_grids(s, join):
    """Print each kernel S launches with its grid and block (one eager pass)."""
    import json
    import tempfile

    from torch.profiler import ProfilerActivity, profile

    s()
    join()
    torch.accelerator.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        s()
        join()
        torch.accelerator.synchronize()
    with tempfile.NamedTemporaryFile(suffix=".json") as f:
        prof.export_chrome_trace(f.name)
        events = json.loads(Path(f.name).read_text())["traceEvents"]
    for e in events:
        if e.get("cat") == "kernel":
            args = e.get("args", {})
            print(f"S kernel {e['name'][:70]}: grid {args.get('grid')} "
                  f"block {args.get('block')} dur {e.get('dur')} us")  # fmt: skip


def make_layer(ratio, cmp_len, dev):
    inp = cb.make_inputs(ROWS, ratio, ratio + 1, dev, cmp_len=cmp_len)
    packed = (
        bh.pack_tiles(*bh.requant_exact(inp["wa"])),
        bh.pack_tiles(*bh.requant_exact(inp["wb"])),
    )
    fa = cb.front_args(cb.make_front(inp, ratio + 11, dev))
    args = cb.kernel_args(inp)
    out = torch.empty(ROWS, bh.HIDDEN, dtype=torch.bfloat16, device=dev)

    def layer(grid=0):
        bh.launch(None, *args[1:], *packed, out, front=fa, grid=grid)

    return layer, out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--caps", type=int, nargs="*", default=[16, 32])
    p.add_argument("--samples", type=int, default=200)
    a = p.parse_args()
    dev = torch.device("cuda")
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    side = torch.cuda.Stream()
    label = ["MEASURED"]
    s = make_s(dev, side, label)
    flush = cb.make_flush("memset", dev)
    carve = "default" if os.environ.get("SUPERINFER_ATTN_NO_CARVEOUT") else "MaxShared"

    def join():
        torch.cuda.current_stream().wait_stream(side)

    def report(name, fn):
        a2 = torch.randn(4096, 4096, device=dev)
        for _ in range(100):
            a2 @ a2  # leave the idle clock
        p10, p50, p90 = cb.time_graph(fn, flush, a.samples)
        print(
            f"{label[0]} carveout {carve} {name}: p10 {p10:.2f} p50 {p50:.2f} "
            f"p90 {p90:.2f} us",
            flush=True,
        )
        return p50

    s_grids(s, join)
    report("S", lambda: (s(), join()))
    lane = torch.cuda.Stream()

    def layer_first(f, g):
        lane.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(lane):
            f(g)
        s()  # forks from the point before the launch, as in serving
        torch.cuda.current_stream().wait_stream(lane)
        join()

    for ratio, cmp_len, tag in ((0, 0, "ratio 0"), (2, 4096, "ratio 2 4K"),
                                (2, 136_000, "ratio 2 136K")):  # fmt: skip
        layer, out = make_layer(ratio, cmp_len, dev)
        alone = report(f"{tag} layer, grid {sms}", layer)
        both = report(f"{tag} layer+S, grid {sms}", lambda f=layer: (s(), f(), join()))
        print(f"{label[0]} carveout {carve} {tag}: stretch {both - alone:+.2f} us")
        ref = out.clone()
        for k in a.caps:
            g = sms - k
            layer(g)
            torch.accelerator.synchronize()
            same = torch.equal(out, ref)
            alone_k = report(f"{tag} layer, grid {g} (bitwise {same})",
                             lambda g=g, f=layer: f(g))  # fmt: skip
            both_k = report(f"{tag} layer+S, grid {g}",
                            lambda g=g, f=layer: (s(), f(g), join()))  # fmt: skip
            flip_k = report(f"{tag} layer->S, grid {g}",
                            lambda g=g, f=layer: layer_first(f, g))  # fmt: skip
            print(
                f"{label[0]} carveout {carve} {tag} grid {g}: stretch "
                f"{both_k - alone_k:+.2f} us (layer->S {flip_k - alone_k:+.2f}), "
                f"P {alone_k - alone:+.2f} us, "
                f"layer+S vs full-grid layer+S {both_k - both:+.2f} us"
            )
    print("S-OVERLAP-BENCH DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
