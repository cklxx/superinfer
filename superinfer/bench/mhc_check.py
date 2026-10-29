# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check DSV4.1's mHC overlap path (SUPERINFER_MHC_SM90) against the stock path.

One GPU, no weights. A chain of sublayer boundaries runs through vLLM's own
``mhc_shifted_post_pre`` twice: stock (``stream=None``, the fused TileLang path
H200 runs today) and overlap (prenorm GEMM + Sinkhorn on a side stream, joined
before the next boundary). Each path carries its own post/comb/pre mixes and
residual to the next boundary. All five outputs (residual, post, comb,
layer_input, next pre-mix) are compared by rel_l2 at every boundary.

Noise floor: stock's own unfused dispatch (post kernel + split prenorm GEMM, the
path it takes above the fused kernel's token range) against stock fused, per
output, worst over trials; overlap must be within 3x of it. Mutant
``stale_pre_mix`` carries the incoming pre-mix instead of the next one and must
fail. Timing: graphs of boundaries each followed by a fixed main-stream sleep
standing in for the next sublayer, so side-stream work can hide as in serving.

Without DeepGEMM (not SM90/SM100), its TF32 prenorm GEMM is replaced by an FP32
torch stand-in and the run is labeled LOCAL_STANDIN.
"""

import argparse
import json
import statistics
from pathlib import Path

HC, HIDDEN, MIX = 4, 5120, 24
RMS_EPS, HC_EPS, POST_ALPHA, SINKHORN = 1e-20, 1e-6, 2.0, 20
OUTPUTS = ("residual", "post", "comb", "layer_input", "next_pre")


def rel_l2(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, nargs="+", default=[1, 2, 4, 6, 8, 16])
    p.add_argument("--boundaries", type=int, default=3)
    p.add_argument("--trials", type=int, default=8)
    p.add_argument("--sleep-us", type=float, default=40.0)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    import torch

    import vllm.model_executor.kernels.mhc.tilelang_kernels as tk
    import vllm.utils.deep_gemm as dg
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.models.deepseek_v41.nvidia.ops.mhc import mhc_shifted_post_pre

    standin = not dg.is_deep_gemm_supported()
    if standin:

        def prenorm(x, fn, out, sqrsum, splits):
            out.zero_()
            sqrsum.zero_()
            out[0] = x.float() @ fn.T
            sqrsum[0] = x.float().square().sum(-1)

        dg.tf32_hc_prenorm_gemm = prenorm
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(20261029)
    side = torch.cuda.Stream()
    fused_config = tk.mhc_fused_post_pre_split_config

    def weights(n):
        return [
            {
                "fn": 0.002 * torch.randn(MIX, HC * HIDDEN, device=dev, generator=gen),
                "scale": 0.5 + torch.rand(3, device=dev, generator=gen),
                "base": 0.1 * torch.randn(MIX, device=dev, generator=gen),
                "norm": (
                    1 + 0.1 * torch.randn(HIDDEN, device=dev, generator=gen)
                ).bfloat16(),
            }
            for _ in range(n)
        ]

    def boundary(state, x, w, mode, before_join=None):
        residual, post, comb, pre = state
        if mode == "unfused":
            tk.mhc_fused_post_pre_split_config = lambda *a: None
        try:
            out = mhc_shifted_post_pre(
                x, residual, post, comb, w["fn"], w["scale"], w["base"], RMS_EPS,
                HC_EPS, HC_EPS, POST_ALPHA, SINKHORN, pre_mix=pre,
                norm_weight=w["norm"], norm_eps=RMS_EPS,
                stream=side if mode in ("overlap", "stale_pre_mix") else None,
            )  # fmt: skip
        finally:
            tk.mhc_fused_post_pre_split_config = fused_config
        residual, post, comb, layer_input, next_pre, _ = out
        if before_join is not None:
            before_join()
        if mode in ("overlap", "stale_pre_mix"):
            torch.cuda.current_stream().wait_stream(side)
        carried = pre if mode == "stale_pre_mix" else next_pre
        return (residual, post, comb, carried), (
            residual, post, comb, layer_input, next_pre,
        )  # fmt: skip

    def initial(m):
        residual = torch.randn(m, HC, HIDDEN, device=dev, generator=gen).bfloat16()
        post = 2 * torch.rand(m, HC, 1, device=dev, generator=gen)
        comb = torch.rand(m, HC, HC, device=dev, generator=gen)
        comb = comb / comb.sum(-1, keepdim=True)
        pre = torch.rand(m, HC, device=dev, generator=gen)
        return residual, post, comb, pre

    def chain(m, ws, xs, start, mode):
        state, outs = start, []
        for w, x in zip(ws, xs):
            state, out = boundary(state, x, w, mode)
            outs.append(out)
        torch.accelerator.synchronize()
        return outs

    result = {"standin": standin, "rows": {}}
    with set_current_vllm_config(VllmConfig()):
        failures = []
        for m in args.rows:
            floor = dict.fromkeys(OUTPUTS, 0.0)
            err = {k: dict.fromkeys(OUTPUTS, 0.0) for k in ("overlap", "stale_pre_mix")}
            repeat = 0.0
            for _ in range(args.trials):
                ws = weights(args.boundaries)
                xs = [
                    torch.randn(m, HIDDEN, device=dev, generator=gen).bfloat16()
                    for _ in ws
                ]
                start = initial(m)
                ref = chain(m, ws, xs, start, "fused")
                again = chain(m, ws, xs, start, "fused")
                repeat = max(
                    repeat,
                    max(rel_l2(a, b) for o, r in zip(again, ref) for a, b in zip(o, r)),
                )
                alt = chain(m, ws, xs, start, "unfused")
                for o, r in zip(alt, ref):
                    for name, a, b in zip(OUTPUTS, o, r):
                        floor[name] = max(floor[name], rel_l2(a, b))
                for mode in err:
                    for o, r in zip(chain(m, ws, xs, start, mode), ref):
                        for name, a, b in zip(OUTPUTS, o, r):
                            err[mode][name] = max(err[mode][name], rel_l2(a, b))
            bound = {k: max(3 * floor[k], 3 * repeat, 1e-6) for k in OUTPUTS}
            ok = all(err["overlap"][k] <= bound[k] for k in OUTPUTS)
            mutant_caught = any(err["stale_pre_mix"][k] > bound[k] for k in OUTPUTS)
            result["rows"][m] = {
                "floor": floor, "repeat": repeat, "bound": bound,
                "overlap": err["overlap"], "stale_pre_mix": err["stale_pre_mix"],
            }  # fmt: skip
            print(
                f"MHC_CHECK rows={m} {'PASS' if ok else 'FAIL'} repeat={repeat:.1e} "
                + " ".join(
                    f"{k}={err['overlap'][k]:.1e}/{bound[k]:.1e}" for k in OUTPUTS
                ),
                flush=True,
            )
            print(
                f"MUTANT stale_pre_mix rows={m} "
                f"{'FAIL_EXPECTED' if mutant_caught else 'NOT_CAUGHT'} "
                + " ".join(f"{k}={err['stale_pre_mix'][k]:.1e}" for k in OUTPUTS),
                flush=True,
            )
            if not ok:
                failures.append(f"rows={m}")
            if not mutant_caught:
                failures.append(f"mutant rows={m}")

        # Timing: per boundary + a fixed main-stream sleep (the next sublayer).
        cycles = int(args.sleep_us * torch.cuda.clock_rate())  # clock_rate is MHz
        start_ev, stop_ev = torch.cuda.Event(True), torch.cuda.Event(True)
        flush = torch.empty(128 * 1024**2, dtype=torch.uint8, device=dev)
        timing, keep = {}, []
        for m in args.rows:
            ws = weights(8)
            xs = [torch.randn(m, HIDDEN, device=dev, generator=gen) for _ in ws]
            xs = [x.bfloat16() for x in xs]
            start = initial(m)
            row = {}
            for mode in ("fused", "overlap", "sleep_only"):

                def body(mode=mode, ws=ws, xs=xs, start=start):
                    state = start

                    def sleep():
                        torch.cuda._sleep(cycles)

                    for w, x in zip(ws, xs):
                        if mode == "sleep_only":
                            sleep()
                        else:
                            state, _ = boundary(state, x, w, mode, sleep)

                body()
                torch.accelerator.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    body()
                keep.append(graph)
                samples = []
                for _ in range(30):
                    flush.zero_()
                    start_ev.record()
                    graph.replay()
                    stop_ev.record()
                    stop_ev.synchronize()
                    samples.append(start_ev.elapsed_time(stop_ev) * 1000 / len(ws))
                row[mode] = statistics.median(samples)
            row["fused_minus_sleep"] = row["fused"] - row["sleep_only"]
            row["overlap_minus_sleep"] = row["overlap"] - row["sleep_only"]
            timing[m] = row
            print(
                f"{'LOCAL_' if standin else 'MEASURED_'}MHC_US rows={m} "
                + " ".join(f"{k}={v:.2f}" for k, v in row.items()),
                flush=True,
            )
        result["timing_us_per_boundary"] = timing
    if args.output:
        args.output.write_text(json.dumps(result, indent=1))
    if standin:
        print("LOCAL_STANDIN: FP32 torch prenorm in place of DeepGEMM TF32")
    if failures:
        raise SystemExit(f"MHC_CHECK FAIL: {failures}")
    print(f"MHC_CHECK_PASS rows={args.rows} boundaries={args.boundaries}", flush=True)


if __name__ == "__main__":
    main()
