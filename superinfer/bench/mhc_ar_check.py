# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP4 H200 feasibility of DSV4.1's fused Lamport all-reduce + mHC (step 1b/F).

torchrun with four processes inside the pinned image, no weights. Prints first
whether this node gives vLLM the multicast mappings F needs: the custom
all-reduce's MNNVL Lamport pointer (what ``supports_mhc_all_reduce`` gates on)
and ``AllReduceMHC``'s own symmetric-memory mailbox. Then, on chains of sublayer
boundaries through vLLM's own ``mhc_shifted_post_pre``, it compares three paths
against stock (TP all-reduce, which must pick FlashInfer as in serving, then the
fused TileLang mHC):

- S: the same all-reduce, then the overlap path (prenorm GEMM + Sinkhorn on a
  side stream, joined before the next boundary).
- F: TP-partial input, ``reduce_results=True``: ``AllReduceMHC`` (publish +
  Lamport collect with mHC post, collapse and RMSNorm) on the main stream,
  then the same side-stream work.

All five outputs (residual, post, comb, layer_input, next pre-mix) must be
within 3x of stock's own unfused-vs-fused dispatch spread, per output, worst
over trials and ranks. Mutant ``stale_pre_mix`` (F carrying the incoming
pre-mix) must fail. With one process (local dry run, not a result) only stock
and S run, with an FP32 torch stand-in for DeepGEMM's prenorm, to exercise the
harness. Timing: graphs of 8 boundaries each followed by a fixed
main-stream sleep standing in for the next sublayer; per boundary =
(T - T_sleep_only) / 8, slowest rank, median of 30 with a 128 MiB L2 flush.
"""

import argparse
import json
import os
import statistics
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

HC, HIDDEN, MIX, TOPK = 4, 5120, 24, 6
RMS_EPS, HC_EPS, POST_ALPHA, SINKHORN = 1e-20, 1e-6, 2.0, 20
OUTPUTS = ("residual", "post", "comb", "layer_input", "next_pre")
BOUNDARIES, TIMED, SAMPLES = 3, 8, 30


def rel_l2(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, nargs="+", default=[1, 6, 8, 16])
    p.add_argument("--trials", type=int, default=4)
    p.add_argument("--sleep-us", type=float, default=40.0)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--build-dir", type=Path, help="Unused; wrapper compatibility")
    args = p.parse_args()
    import torch
    import torch.distributed as dist

    import vllm.model_executor.kernels.mhc.tilelang_kernels as tk
    import vllm.models.deepseek_v41.nvidia.ops.mhc as mhc
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import (
        get_tp_group,
        init_distributed_environment,
        initialize_model_parallel,
    )

    rank, local_rank = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    dry = world == 1
    torch.accelerator.set_device_index(local_rank)
    dev = torch.device("cuda", local_rank)
    props = torch.cuda.get_device_properties(dev)
    if not dry and (
        world != 4 or (props.major, props.minor) != (9, 0) or "H200" not in props.name
    ):
        raise ValueError("Requires four H200 GPUs (or one process for a dry run)")
    config = VllmConfig()
    with set_current_vllm_config(config):
        init_distributed_environment(world, rank, "env://", local_rank, backend="nccl")
        initialize_model_parallel(world)
    cpu = dist.new_group(backend="gloo", timeout=timedelta(seconds=180))
    tp = get_tp_group()
    comm = tp.device_communicator

    def gather(obj):
        out = [None] * world
        dist.all_gather_object(out, obj, group=cpu)
        return out

    # 0. Feasibility: multicast mappings.
    ca = getattr(comm, "ca_comm", None)
    ca_ptr = int(getattr(ca, "mnnvl_lamport_ag_multicast_ptr", 0) or 0)
    ca_state = "absent" if ca is None else "disabled" if ca.disabled else "enabled"
    print(f"MULTICAST rank={rank} custom_ar={ca_state} lamport_ag_multicast="
          f"{'set' if ca_ptr else 'UNSET'}", flush=True)  # fmt: skip
    with set_current_vllm_config(config):
        if dry:
            print("LOCAL_DRY: one process; F and the FlashInfer check skipped")
        else:
            mhc.init_mhc_all_reduce(
                SimpleNamespace(
                    model_config=SimpleNamespace(
                        hf_config=SimpleNamespace(
                            hidden_size=HIDDEN, hc_mult=HC, num_experts_per_tok=TOPK
                        )
                    )
                )
            )
            print(f"ALLREDUCE_MHC_BUILT rank={rank} mailbox_multicast=set", flush=True)
    probe = torch.zeros(max(args.rows), HIDDEN, device=dev, dtype=torch.bfloat16)
    fi = getattr(comm, "fi_ar_comm", None)
    if not dry and (fi is None or fi.disabled or not fi.should_use_fi_ar(probe)):
        raise RuntimeError("Stock all-reduce did not select FlashInfer as in serving")
    fused_modes = () if dry else ("F", "stale_pre_mix")
    if dry:
        import vllm.utils.deep_gemm as dg

        def prenorm(x, fn, out, sqrsum, splits):
            out.zero_()
            sqrsum.zero_()
            out[0] = x.float() @ fn.T
            sqrsum[0] = x.float().square().sum(-1)

        dg.tf32_hc_prenorm_gemm = prenorm

    side = torch.cuda.Stream()
    fused_config = tk.mhc_fused_post_pre_split_config
    shared = torch.Generator(device=dev).manual_seed(20261029)
    local = torch.Generator(device=dev).manual_seed(1000 + rank)

    def weights(n):
        return [
            {
                "fn": 0.002
                * torch.randn(MIX, HC * HIDDEN, device=dev, generator=shared),
                "scale": 0.5 + torch.rand(3, device=dev, generator=shared),
                "base": 0.1 * torch.randn(MIX, device=dev, generator=shared),
                "norm": (
                    1 + 0.1 * torch.randn(HIDDEN, device=dev, generator=shared)
                ).bfloat16(),
            }
            for _ in range(n)
        ]

    def initial(m):
        residual = torch.randn(m, HC, HIDDEN, device=dev, generator=shared).bfloat16()
        post = 2 * torch.rand(m, HC, 1, device=dev, generator=shared)
        comb = torch.rand(m, HC, HC, device=dev, generator=shared)
        comb = comb / comb.sum(-1, keepdim=True)
        pre = torch.rand(m, HC, device=dev, generator=shared)
        return residual, post, comb, pre

    def boundary(state, x, w, mode, before_join=None):
        residual, post, comb, pre = state
        overlap = mode in ("S", "F", "stale_pre_mix")
        if mode not in ("F", "stale_pre_mix"):
            x = tp.all_reduce(x)
        if mode == "unfused":
            tk.mhc_fused_post_pre_split_config = lambda *a: None
        try:
            out = mhc.mhc_shifted_post_pre(
                x, residual, post, comb, w["fn"], w["scale"], w["base"], RMS_EPS,
                HC_EPS, HC_EPS, POST_ALPHA, SINKHORN, pre_mix=pre,
                norm_weight=w["norm"], norm_eps=RMS_EPS,
                stream=side if overlap else None,
                reduce_results=mode in ("F", "stale_pre_mix"),
            )  # fmt: skip
        finally:
            tk.mhc_fused_post_pre_split_config = fused_config
        residual, post, comb, layer_input, next_pre, _ = out
        if before_join is not None:
            before_join()
        if overlap:
            torch.cuda.current_stream().wait_stream(side)
        carried = pre if mode == "stale_pre_mix" else next_pre
        return (residual, post, comb, carried), (
            residual, post, comb, layer_input, next_pre,
        )  # fmt: skip

    def chain(ws, xs, start, mode):
        state, outs = start, []
        for w, x in zip(ws, xs):
            state, out = boundary(state, x, w, mode)
            outs.append([t.clone() for t in out])
        torch.accelerator.synchronize()
        return outs

    result = {"multicast": gather({"custom_ar": ca_state, "lamport_ag": bool(ca_ptr)})}
    failures = []
    # 1. Correctness against stock on boundary chains.
    for m in args.rows:
        floor = dict.fromkeys(OUTPUTS, 0.0)
        modes = ("S", *fused_modes)
        err = {k: dict.fromkeys(OUTPUTS, 0.0) for k in modes}
        repeat = 0.0
        for _ in range(args.trials):
            ws = weights(BOUNDARIES)
            xs = [
                torch.randn(m, HIDDEN, device=dev, generator=local).bfloat16()
                for _ in ws
            ]
            start = initial(m)
            ref = chain(ws, xs, start, "stock")
            again = chain(ws, xs, start, "stock")
            repeat = max(
                repeat,
                max(rel_l2(a, b) for o, r in zip(again, ref) for a, b in zip(o, r)),
            )
            for o, r in zip(chain(ws, xs, start, "unfused"), ref):
                for name, a, b in zip(OUTPUTS, o, r):
                    floor[name] = max(floor[name], rel_l2(a, b))
            for mode in modes:
                for o, r in zip(chain(ws, xs, start, mode), ref):
                    for name, a, b in zip(OUTPUTS, o, r):
                        err[mode][name] = max(err[mode][name], rel_l2(a, b))
        merged = gather({"floor": floor, "err": err, "repeat": repeat})
        floor = {k: max(g["floor"][k] for g in merged) for k in OUTPUTS}
        repeat = max(g["repeat"] for g in merged)
        err = {
            mode: {k: max(g["err"][mode][k] for g in merged) for k in OUTPUTS}
            for mode in modes
        }
        bound = {k: max(3 * floor[k], 3 * repeat, 1e-6) for k in OUTPUTS}
        result.setdefault("rows", {})[m] = {
            "floor": floor, "repeat": repeat, "bound": bound, "err": err,
        }  # fmt: skip
        for mode in modes[:2]:
            ok = all(err[mode][k] <= bound[k] for k in OUTPUTS)
            failures += [] if ok else [f"{mode} rows={m}"]
            if rank == 0:
                print(
                    f"MHC_AR_CHECK {mode} rows={m} {'PASS' if ok else 'FAIL'} "
                    + " ".join(
                        f"{k}={err[mode][k]:.1e}/{bound[k]:.1e}" for k in OUTPUTS
                    ),
                    flush=True,
                )
        if dry:
            continue
        caught = any(err["stale_pre_mix"][k] > bound[k] for k in OUTPUTS)
        failures += [] if caught else [f"mutant rows={m}"]
        if rank == 0:
            print(
                f"MUTANT stale_pre_mix rows={m} "
                f"{'FAIL_EXPECTED' if caught else 'NOT_CAUGHT'} "
                + " ".join(f"{k}={err['stale_pre_mix'][k]:.1e}" for k in OUTPUTS),
                flush=True,
            )

    # 2. Timing: boundary + fixed main-stream sleep, as the next sublayer.
    cycles = int(args.sleep_us * torch.cuda.clock_rate())  # clock_rate is MHz
    start_ev, stop_ev = torch.cuda.Event(True), torch.cuda.Event(True)
    flush = torch.empty(128 * 1024**2, dtype=torch.uint8, device=dev)
    keep, timing = [], {}
    for m in args.rows:
        ws = weights(TIMED)
        xs = [torch.randn(m, HIDDEN, device=dev, generator=local) for _ in ws]
        xs = [x.bfloat16() for x in xs]
        start = initial(m)
        row = {}
        for mode in ("stock", "S", *fused_modes[:1], "sleep_only"):

            def body(mode=mode, ws=ws, xs=xs, start=start):
                def sleep():
                    torch.cuda._sleep(cycles)

                state = start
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
            for _ in range(SAMPLES):
                dist.barrier(group=cpu)
                flush.zero_()
                start_ev.record()
                graph.replay()
                stop_ev.record()
                stop_ev.synchronize()
                samples.append(start_ev.elapsed_time(stop_ev) * 1000)
            slowest = [max(s) for s in zip(*gather(samples))]
            row[mode] = statistics.median(slowest)
        per = {k: (v - row["sleep_only"]) / TIMED for k, v in row.items()}
        timing[m] = {"graph_us": row, "per_boundary_us": per}
        if rank == 0:
            print(
                f"{'LOCAL_DRY_' if dry else 'MEASURED_'}MHC_AR_US rows={m} "
                + " ".join(f"{k}={v:.2f}" for k, v in per.items() if k != "sleep_only")
                + f" sleep_graph={row['sleep_only']:.1f}",
                flush=True,
            )
    result["timing"] = timing
    result["timing_method"] = (
        f"graphs of {TIMED} boundaries + {args.sleep_us} us main-stream sleep each; "
        f"(T - T_sleep_only)/{TIMED}; slowest rank; median of {SAMPLES}; "
        "128 MiB L2 flush before each replay"
    )
    if rank == 0:
        args.output.write_text(json.dumps(result, indent=1))
    if failures:
        raise SystemExit(f"MHC_AR_CHECK FAIL: {failures}")
    if rank == 0:
        print(f"MHC_AR_CHECK_PASS rows={args.rows} source={args.output}", flush=True)


if __name__ == "__main__":
    main()
