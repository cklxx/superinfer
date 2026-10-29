# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check the fused DeepSeek-V4 router against vLLM's own top-6.

1. On identical FP32 logits, the router's top-6 must equal vLLM's
   ``dsv4_topk`` bitwise in ids and weights, including ties, NaN, the >20
   softplus branch and image-token ``bias_vl`` routing with int32/int64 ids.
2. The fused gate GEMM + top-6 must match the stock route on the same input,
   except rows whose stock 6th/7th selection scores are within ``--tie``,
   which are counted. Locally (random gate) the stock route is ``dsv4_topk`` on
   FP64-accumulated logits. With ``--model`` (H200) it is the path vLLM runs at
   M<=16: GateLinear's ``ll_bf16_gemm`` then ``dsv4_topk``, on one layer's real
   gate weights, bias and bias_vl.
3. With ``--model``: per-call time of stock gate+top-6 vs the fused router
   (PDL off/on), graphs cycling 48 copies of the gate so every call streams its
   weights from HBM, 128 MiB L2 flush before each replay.

Builds router.cu with the pinned CUDA 13.0 compiler into a fresh directory.
"""

import argparse
import ctypes
import functools
import json
import statistics
import subprocess
from pathlib import Path

EXPERTS, HIDDEN, TOPK, SCALE = 384, 5120, 6, 1.5
SENTINEL_LO = 129264  # deepseek_v41 IMAGE_SENTINEL_BASE_ID
COPIES, SAMPLES = 48, 50
SPLITS = 4  # router.cu kSplits: scratch holds [SPLITS][8][EXPERTS] partials


def build(build_dir):
    import torch

    major, minor = torch.cuda.get_device_capability()
    compiler = "/usr/local/cuda/bin/nvcc"
    if "release 13.0" not in subprocess.check_output(
        [compiler, "--version"], text=True
    ):
        raise RuntimeError("Use the pinned image CUDA 13.0 compiler")
    build_dir.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).parents[1] / "kernels/moe_layer/router.cu"
    library = build_dir / "router.so"
    subprocess.run(
        [compiler, "-std=c++17", "-O3", f"-arch=sm_{major}{minor}", "--shared"]
        + ["-Xcompiler=-fPIC", str(source), "-o", str(library)],
        check=True,
        timeout=120,
    )
    return load(library)


def load(path):
    lib = ctypes.CDLL(str(path))
    p, i, f = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    lib.router_scratch_bytes.restype = ctypes.c_size_t
    lib.launch_fused_router.argtypes = [p] * 5 + [i, ctypes.c_int64, f, i] + [p] * 3
    lib.launch_fused_router.argtypes += [i, p]
    lib.launch_route_logits.argtypes = [p] * 4 + [i, ctypes.c_int64, f, i, p, p, p]
    lib.launch_fused_router.restype = lib.launch_route_logits.restype = i
    return lib


def ptr(t):
    return None if t is None else t.data_ptr()


def real_gate(model_dir, layer):
    """One layer's gate weight, e_score_correction_bias and bias_vl."""
    from safetensors import safe_open

    prefix = f"layers.{layer}.ffn.gate."
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())
    out = {}
    for name in ("weight", "bias", "bias_vl"):
        shard = Path(index["weight_map"][prefix + name])
        if shard.name != str(shard) or shard.suffix != ".safetensors":
            raise ValueError(f"Invalid shard filename: {shard}")
        with safe_open(model_dir / shard, framework="pt", device="cpu") as f:
            out[name] = f.get_tensor(prefix + name).cuda()
    assert out["weight"].shape == (EXPERTS, HIDDEN), out["weight"].shape
    return (
        out["weight"].bfloat16().contiguous(),
        out["bias"].float().contiguous(),
        out["bias_vl"].float().contiguous(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build-dir", type=Path, required=True)
    p.add_argument("--model", type=Path, help="Real checkpoint (H200 mode)")
    p.add_argument("--layer", type=int, default=5)
    p.add_argument("--tie", type=float, default=1e-4)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    import torch

    from vllm.model_executor.layers.fused_moe.router.dsv4_topk import dsv4_topk

    lib = build(args.build_dir)
    stream = lambda: torch.cuda.current_stream().cuda_stream  # noqa: E731
    gen = torch.Generator(device="cuda").manual_seed(20261030)
    result = {}

    def route(logits, bias, bias_vl=None, ids=None):
        rows = logits.shape[0]
        w = torch.empty(rows, TOPK, device="cuda")
        i = torch.empty(rows, TOPK, device="cuda", dtype=torch.int32)
        status = lib.launch_route_logits(
            ptr(logits), ptr(bias), ptr(bias_vl), ptr(ids),
            int(ids is not None and ids.dtype == torch.int64), SENTINEL_LO,
            SCALE, rows, ptr(w), ptr(i), stream(),
        )  # fmt: skip
        assert status == 0, status
        return w, i

    rows = 8192
    cases = {
        "normal": torch.randn(rows, EXPERTS, device="cuda", generator=gen),
        "wide": 12 * torch.randn(rows, EXPERTS, device="cuda", generator=gen),
        "ties": torch.randint(
            -3, 4, (rows, EXPERTS), device="cuda", generator=gen
        ).float(),
    }
    special = cases["normal"].clone()
    special[:, 0] = float("nan")
    special[:, 1] = 25.0
    special[:, 2] = -90.0
    special[::7, 3:9] = special[::7, 9:10]
    cases["special"] = special
    bias = 0.05 * torch.randn(EXPERTS, device="cuda", generator=gen)
    bias_vl = 0.05 * torch.randn(EXPERTS, device="cuda", generator=gen)
    for name, logits in cases.items():
        for dtype in (None, torch.int32, torch.int64):
            vl, ids = None, None
            if dtype is not None:
                vl = bias_vl
                ids = torch.randint(
                    SENTINEL_LO - 3, SENTINEL_LO + 8, (rows,), device="cuda",
                    dtype=dtype, generator=gen,
                )  # fmt: skip
            ref_w, ref_i = dsv4_topk(
                logits, bias, torch.int32, SCALE, input_ids=ids, bias_vl=vl,
                image_sentinel_lo=SENTINEL_LO if vl is not None else 0,
            )  # fmt: skip
            w, i = route(logits, bias, vl, ids)
            assert torch.equal(i, ref_i), f"ids differ: {name} {dtype}"
            assert torch.equal(w.view(torch.int32), ref_w.view(torch.int32)), (
                f"weights differ: {name} {dtype}"
            )
    print(f"ROUTER_TOPK_BITWISE_PASS rows={rows} cases={len(cases) * 3}", flush=True)

    if args.model:
        from vllm.model_executor.kernels.linear.cute_dsl.ll_bf16 import ll_bf16_gemm

        gate, bias, bias_vl = real_gate(args.model, args.layer)

        def stock_logits(x, weight=gate):
            return ll_bf16_gemm(x, weight)

        source = f"ll_bf16_gemm layer {args.layer}"
    else:
        gate = 0.02 * torch.randn(EXPERTS, HIDDEN, device="cuda", generator=gen)
        gate = gate.bfloat16()

        def stock_logits(x, weight=gate):
            return (x.double() @ weight.double().T).float()

        source = "fp64 random gate"
    scratch = torch.zeros(
        lib.router_scratch_bytes() // 4, device="cuda", dtype=torch.float32
    )

    def fused(x, ids, w, i, weight=gate, pdl=0):
        status = lib.launch_fused_router(
            ptr(x), ptr(weight), ptr(bias), ptr(bias_vl), ptr(ids), 1, SENTINEL_LO,
            SCALE, x.shape[0], ptr(scratch), ptr(w), ptr(i), pdl, stream(),
        )  # fmt: skip
        assert status == 0, status

    def stock(x, ids, weight=gate):
        return dsv4_topk(
            stock_logits(x, weight), bias, torch.int32, SCALE, input_ids=ids,
            bias_vl=bias_vl, image_sentinel_lo=SENTINEL_LO,
        )  # fmt: skip

    trials, worst, near = 512, 0.0, 0
    for trial in range(trials):
        m = 1 + trial % 8
        x = torch.randn(m, HIDDEN, device="cuda", generator=gen).bfloat16()
        # Every 4th trial carries image sentinel tokens.
        lo = SENTINEL_LO if trial % 4 == 3 else 0
        ids = torch.randint(lo, lo + 5, (m,), device="cuda", generator=gen)
        w = torch.empty(m, TOPK, device="cuda")
        i = torch.empty(m, TOPK, device="cuda", dtype=torch.int32)
        fused(x, ids, w, i)
        logits = stock_logits(x)
        got = scratch[: SPLITS * 8 * EXPERTS].view(SPLITS, 8, EXPERTS)[:, :m].sum(0)
        error = ((got - logits).abs() / logits.abs().clamp_min(1e-3)).max().item()
        worst = max(worst, error)
        ref_w, ref_i = stock(x, ids)
        bad = (i != ref_i).any(dim=1)
        if bad.any():
            image = (ids >= SENTINEL_LO).unsqueeze(1)
            score = torch.sqrt(torch.nn.functional.softplus(logits))
            score = score + torch.where(image, bias_vl, bias)
            top = score.topk(TOPK + 1, dim=1).values
            gap = (top[:, TOPK - 1] - top[:, TOPK]).abs()
            assert (gap[bad] < args.tie).all(), f"ids differ beyond a tie: {trial}"
            near += int(bad.sum())
        good = ~bad
        torch.testing.assert_close(w[good], ref_w[good], rtol=1e-5, atol=1e-6)
    print(
        f"ROUTER_FUSED_PASS reference='{source}' trials={trials} rows=1..8 "
        f"logits_max_rel_err={worst:.2e} near_tie_rows={near}",
        flush=True,
    )
    result["fused"] = {
        "reference": source, "trials": trials, "logits_max_rel_err": worst,
        "near_tie_rows": near, "tie": args.tie,
    }  # fmt: skip
    if not args.model:
        print("LOCAL_ONLY: random gate; stock GateLinear and H200 not compared")
        return

    # 3. Timing.
    gates = [gate.clone() for _ in range(COPIES)]
    flush = torch.empty(128 * 1024**2, device="cuda", dtype=torch.uint8)
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(True)
    keep = []

    def time_calls(call):
        for _ in range(2):
            for g in gates:
                call(g)
        torch.accelerator.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for g in gates:
                call(g)
        keep.append(graph)
        samples = []
        for _ in range(SAMPLES):
            flush.zero_()
            start.record()
            graph.replay()
            stop.record()
            stop.synchronize()
            samples.append(start.elapsed_time(stop) * 1000 / COPIES)
        return statistics.median(samples)

    timing = {}
    for m in (1, 6, 8):
        x = torch.randn(m, HIDDEN, device="cuda", generator=gen).bfloat16()
        ids = torch.zeros(m, device="cuda", dtype=torch.int64)
        w = torch.empty(m, TOPK, device="cuda")
        i = torch.empty(m, TOPK, device="cuda", dtype=torch.int32)
        keep.extend((x, ids, w, i))
        timing[m] = {
            "stock": time_calls(functools.partial(stock, x, ids)),
            "fused": time_calls(functools.partial(fused, x, ids, w, i)),
            "fused_pdl": time_calls(functools.partial(fused, x, ids, w, i, pdl=1)),
        }
        print(
            f"MEASURED_ROUTER_US rows={m} "
            + " ".join(f"{k}={v:.2f}" for k, v in timing[m].items()),
            flush=True,
        )
    result["timing_us_per_call"] = timing
    result["timing_method"] = (
        f"graph of {COPIES} calls on distinct gate copies, median of {SAMPLES}, "
        "128 MiB L2 flush outside timing"
    )
    if args.output:
        args.output.write_text(json.dumps(result, indent=1))
    print(f"ROUTER_H200_DONE source={args.output}", flush=True)


if __name__ == "__main__":
    main()
