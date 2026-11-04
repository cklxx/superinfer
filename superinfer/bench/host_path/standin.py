# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Multi-process stand-in for a TP2 vLLM step loop with the L3b range names: an
# engine-core process and two "worker" processes, each worker replaying two CUDA
# graphs per step with planted host phases between them. Writes truth JSON (host
# phase times from perf_counter, GPU gaps from CUDA events) for the parser check.
import json
import sys
import time

import torch
import torch.multiprocessing as mp
from torch.cuda import nvtx

STEPS = 40
PLANT_US = {
    "prepare_inputs": 500,
    "prepare_attn": 200,
    "attn metadata": 150,
    "sample": 120,
    "draft": 300,
}


def busy_sleep(us):
    end = time.perf_counter_ns() + us * 1000
    while time.perf_counter_ns() < end:
        pass


def phase(name, us, truth):
    t0 = time.perf_counter_ns()
    with nvtx.range(name):
        busy_sleep(us)
    truth.setdefault(name, []).append((time.perf_counter_ns() - t0) / 1000)


def worker(rank, out):
    torch.accelerator.set_device_index(0)
    x = torch.randn(768, 768, device="cuda")
    graphs = []
    for reps in (6, 2):
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                y = x
                for _ in range(reps):
                    y = y @ x
        torch.cuda.current_stream().wait_stream(s)
        with torch.cuda.graph(g):
            y = x
            for _ in range(reps):
                y = y @ x
        graphs.append(g)
    torch.accelerator.synchronize()
    truth, gaps, prev_end = {}, [], None
    for n in range(1, STEPS + 1):
        with nvtx.range(f"worker {rank}: wait rpc"):
            busy_sleep(100)
        with nvtx.range(f"worker {rank}: execute_model {n}"):
            phase("runner: prepare_inputs", PLANT_US["prepare_inputs"], truth)
            phase("runner: prepare_attn", PLANT_US["prepare_attn"], truth)
            phase("runner: attn metadata", PLANT_US["attn metadata"], truth)
            start = torch.cuda.Event(enable_timing=True)
            start.record()
            with nvtx.range("runner: graph replay"):
                graphs[0].replay()
        with nvtx.range(f"worker {rank}: sample_tokens {n}"):
            with nvtx.range("runner: post_forward graph"):
                graphs[1].replay()
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            phase("runner: sample", PLANT_US["sample"], truth)
            phase("runner: draft", PLANT_US["draft"], truth)
        with nvtx.range(f"worker {rank}: output sync"):
            end.synchronize()
        if prev_end is not None:
            gaps.append(prev_end.elapsed_time(start) * 1000)
        prev_end = end
        torch.accelerator.synchronize()
    out.put((rank, truth, gaps))


def engine(out):
    truth = {}
    for n in range(1, STEPS + 1):
        with nvtx.range(f"engine_core: step {n}"):
            phase("engine_core: schedule", 250, truth)
            phase("engine_core: submit", 50, truth)
            phase("engine_core: wait output", 3000, truth)
            phase("engine_core: update_from_output", 200, truth)
    out.put(("engine", truth, []))


if __name__ == "__main__":
    mp.set_start_method("spawn")
    q = mp.Queue()
    procs = [mp.Process(target=engine, args=(q,))] + [
        mp.Process(target=worker, args=(r, q)) for r in range(2)
    ]
    for p in procs:
        p.start()
    results = [q.get() for _ in procs]
    for p in procs:
        p.join()
    with open(sys.argv[1], "w") as f:
        json.dump({str(k): {"truth": t, "gaps_us": g} for k, t, g in results}, f)
    print("standin done")
