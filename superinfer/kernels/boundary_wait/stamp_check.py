# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Known-answer and overhead check of the Lamport mHC stamps (CLAIMS.md).

    torchrun --nproc-per-node 4 superinfer/kernels/boundary_wait/stamp_check.py \\
        --dir OUT

Four H200s, no weights. Builds two ``AllReduceMHC`` instances, stock and
stamped (``SUPERINFER_MHC_STAMPS``), and checks:

1. Same outputs, bit for bit, with stamps recording.
2. Known answer: graphs of 16 boundaries at 6 rows where rank 3 sleeps
   ``D`` us before each publish. From the second boundary on, ranks 0-2
   must poll-wait about D: per-boundary max-rank poll wait (parse_stamps.py)
   within [D_meas - 2, D_meas + 3] us at the median, with D_meas the sleep
   timed alone on rank 3, and rank 3 the late rank in >= 90% of them.
3. Overhead: the same graph with D = 0, stock vs stamped (recording on),
   per boundary, median of 50 replays, slowest rank. Reported, not gated.
4. The serving trigger path: ARM, replays, DUMP, then every rank's file
   parses and its clock-offset bounds are consistent in every 20 ms window.

Prints STAMP-CHECK PASS / FAIL on rank 0.
"""

import argparse
import os
import statistics
import sys
import time
from datetime import timedelta

import numpy as np
import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import parse_stamps as ps  # noqa: E402

HC, HIDDEN, TOPK, ROWS, BOUNDARIES = 4, 5120, 6, 6, 16


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", required=True)
    p.add_argument("--sleep-us", type=float, nargs="+", default=[0.0, 5.0, 20.0])
    p.add_argument("--replays", type=int, default=30)
    a = p.parse_args()

    import vllm.models.deepseek_v41.nvidia.ops.cute_dsl.all_reduce_mhc as arm
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import init_distributed_environment, initialize_model_parallel

    rank, local_rank = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch.accelerator.set_device_index(local_rank)
    dev = torch.device("cuda", local_rank)
    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(world, rank, "env://", local_rank, backend="nccl")
        initialize_model_parallel(world)
    cpu = dist.new_group(backend="gloo", timeout=timedelta(seconds=300))
    os.makedirs(a.dir, exist_ok=True)

    def build():
        return arm.AllReduceMHC(
            hidden_size=HIDDEN,
            hc_mult=HC,
            max_num_tokens=16,
            top_k=TOPK,
            device=dev,
        )

    arm.STAMPS_PREFIX = ""
    stock = build()
    arm.STAMPS_PREFIX = a.dir
    stamped = build()
    rings, enable = stamped._stamp_rings, stamped._stamp_enable

    def set_recording(on: bool):
        """Switch recording; switching on clears the rings first (launch counts
        restart at 0), switching off keeps them for reading."""
        if on:
            for ring in rings:
                ring.counters.zero_()
                ring.records.zero_()
        enable.fill_(int(on))
        torch.accelerator.synchronize()

    gen = torch.Generator(device=dev).manual_seed(1 + rank)
    x = torch.randn(ROWS, HIDDEN, device=dev, generator=gen).bfloat16()
    torch.manual_seed(123)
    residual = torch.randn(ROWS, HC, HIDDEN, device=dev).bfloat16()
    post = torch.rand(ROWS, HC, device=dev)
    comb = torch.randn(ROWS, HC, HC, device=dev) * 0.1
    pre = torch.rand(ROWS, HC, device=dev)
    weight = torch.randn(HIDDEN, device=dev).bfloat16()
    ok = True

    # 1. outputs
    set_recording(True)
    want = stock(x, residual, post, comb, pre, weight, 1e-6)
    got = stamped(x, residual, post, comb, pre, weight, 1e-6)
    torch.accelerator.synchronize()
    same = all(_gather(cpu, world, all(map(torch.equal, want, got))))
    if rank == 0:
        print(f"outputs stamped vs stock: {'identical' if same else 'DIFFER'}")
    ok &= same

    def graph_of(op, cycles):
        def body():
            for _ in range(BOUNDARIES):
                if cycles:
                    torch.cuda._sleep(cycles)
                op(x, residual, post, comb, pre, weight, 1e-6)

        body()
        torch.accelerator.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            body()
        return graph

    def replay(graph, n):
        start, stop = torch.cuda.Event(True), torch.cuda.Event(True)
        out = []
        for _ in range(n):
            dist.barrier(group=cpu)
            start.record()
            graph.replay()
            stop.record()
            stop.synchronize()
            out.append(start.elapsed_time(stop) * 1e3)
        return out

    # 2. known answer
    mhz = torch.cuda.clock_rate()
    for sleep_us in a.sleep_us:
        cycles = int(sleep_us * mhz) if rank == world - 1 else 0
        # 11 sleeps minus 1, so graph launch latency cancels
        spans = []
        for count in (1, 11):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for _ in range(count):
                    torch.cuda._sleep(max(cycles, 1))
            spans.append(statistics.median(replay(graph, 20)))
        sleep_meas = (spans[1] - spans[0]) / 10 if cycles else 0.0
        sleep_meas = max(_gather(cpu, world, sleep_meas))
        graph = graph_of(stamped, cycles)
        set_recording(True)
        replay(graph, a.replays)
        set_recording(False)
        states = _gather(cpu, world, _state(rings, rank))
        if rank == 0:
            try:
                ok &= known_answer(states, sleep_us, sleep_meas, world)
            except Exception as e:  # noqa: BLE001
                rows = [len(s["records"][ps.COLLECTOR]) for s in states]
                got = [
                    ps.launches(s["records"][ps.COLLECTOR], ps.CLUSTER, 40)
                    for s in states
                ]
                print(
                    f"known answer D={sleep_us} FAIL: {e!r}; collector rows per rank "
                    f"{rows}, launches {[len(g[0]) for g in got]}, dropped groups "
                    f"{[g[1] for g in got]}"
                )
                ok = False

    # 3. overhead
    stock_graph, stamped_graph = graph_of(stock, 0), graph_of(stamped, 0)
    rows = {}
    for name, graph, on in (
        ("stock", stock_graph, False),
        ("stamped-off", stamped_graph, False),
        ("stamped-on", stamped_graph, True),
    ):
        set_recording(on)
        replay(graph, 10)
        times = _gather(cpu, world, replay(graph, 50))
        rows[name] = statistics.median(max(t) for t in zip(*times)) / BOUNDARIES
    set_recording(False)
    if rank == 0:
        print(
            "MEASURED overhead, us per boundary (graph of 16 at 6 rows, slowest "
            "rank, median of 50): "
            + ", ".join(f"{k} {v:.2f}" for k, v in rows.items())
            + f"; stamped-on - stock {rows['stamped-on'] - rows['stock']:+.2f}"
        )

    # 4. serving trigger path
    for name in ("ARM", "DUMP"):
        path = os.path.join(a.dir, name)
        if rank == 0 and os.path.exists(path):
            os.remove(path)
    dist.barrier(group=cpu)
    if rank == 0:
        open(os.path.join(a.dir, "ARM"), "w").close()
    time.sleep(1.0)
    replay(stamped_graph, 20)
    dist.barrier(group=cpu)
    if rank == 0:
        open(os.path.join(a.dir, "DUMP"), "w").close()
    deadline = time.time() + 60
    files = [os.path.join(a.dir, f"rank{r}.pt") for r in range(world)]
    while time.time() < deadline and not all(map(os.path.exists, files)):
        time.sleep(0.5)
    dist.barrier(group=cpu)
    if rank == 0:
        try:
            result = ps.analyze(ps.load(a.dir, world), step_gap_us=1e9)
            consistent = all(o["consistent"] for o in result["clock_offsets"].values())
            drift = {k: o.get("drift_ppm") for k, o in result["clock_offsets"].items()}
            print(
                f"trigger path: {result['boundaries']} common boundaries, offsets "
                f"{'consistent' if consistent else 'INCONSISTENT'} per 20 ms window, "
                f"drift ppm {drift}, globaltimer min step "
                f"{result['timer_min_step_ns']} ns"
            )
            ok &= consistent and result["boundaries"] > 0
        except Exception as e:  # noqa: BLE001
            print(f"trigger path FAIL: {e!r}")
            ok = False
        print(f"STAMP-CHECK {'PASS' if ok else 'FAIL'}", flush=True)
    dist.barrier(group=cpu)


def known_answer(states, sleep_us, sleep_meas, world) -> bool:
    per_rank = [
        ps.launches(s["records"][ps.COLLECTOR], ps.CLUSTER, 40)[0] for s in states
    ]
    bounds = ps.common(per_rank)
    poll = (bounds[:, :, 3] - bounds[:, :, 2]) / 1e3
    keep = bounds[:, 0, 7] % BOUNDARIES != 0  # the first aligns ranks
    wait = poll.max(1)[keep]
    late = poll.argmin(1)[keep]
    med = float(np.median(wait))
    share = float((late == world - 1).mean())
    good = True
    if sleep_us > 0:
        good = sleep_meas - 2 <= med <= sleep_meas + 3 and share >= 0.9
    print(
        f"MEASURED known answer D={sleep_us} us (rank {world - 1} sleep "
        f"timed {sleep_meas:.2f} us): {len(wait)} boundaries, max-rank poll "
        f"wait median {med:.2f} us, p10 {np.percentile(wait, 10):.2f}, p90 "
        f"{np.percentile(wait, 90):.2f}; late rank {world - 1} share "
        f"{share:.2f}; floor (min-rank) median "
        f"{np.median(poll.min(1)[keep]):.2f} us"
        + ("" if sleep_us == 0 else f" -> {'ok' if good else 'FAIL'}")
    )
    if sleep_us == 0:
        issued = np.zeros(bounds.shape[:2], dtype=np.int64)
        for r, s in enumerate(states):
            pubs = ps.launches(s["records"][0], 1, 40)[0]
            issued[:, r] = ps.publishers_for(bounds[:, r], pubs)
        for pair, o in ps.offsets(bounds, issued).items():
            print(
                f"  clock offset {pair}: [{o.get('lower_ns')}, {o.get('upper_ns')}]"
                f" ns (width {o.get('width_ns')})"
            )
    return good


def _state(rings, rank) -> dict:
    return {
        "rank": rank,
        "counters": [r.counters.cpu().numpy() for r in rings],
        "records": [r.records[r.records[..., 0] != 0].cpu().numpy() for r in rings],
    }


def _gather(group, world, obj):
    out = [None] * world
    dist.all_gather_object(out, obj, group=group)
    return out


if __name__ == "__main__":
    main()
