# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check superinfer/kernels/attn_layer/side_stream.py's fork_join on one GPU.

Stand-ins for the indexer-layer split: A = a GEMV chain on the main stream
(front half + SWA MLA), K = a spin longer than A followed by writing the top-k
ids into a persistent buffer (the indexer), B = A's output plus rows gathered
by those ids (compressed MLA + combine). Every call takes fresh x and ids.

Eager and CUDA-graph fork_join must equal the serial A; K; B bitwise on every
call. Mutant ``no_join`` drops the join before B (the side stream rejoins only
after B, so capture stays legal); B then reads the previous call's ids and the
check must fail. Timing is a CUDA graph replay of fork_join against the same
graph with ``stream=None`` (serial); on a shared desktop GPU it is labeled
LOCAL and shows the shape only (expected ~A saved).

    python superinfer/bench/side_stream_check.py [--mutant no_join]

Prints ``SIDE-STREAM-CHECK PASS`` / ``FAIL``; exits 0 on PASS.
"""

import argparse
import statistics
import sys
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).resolve().parents[2]))  # after the installed vLLM
from superinfer.kernels.attn_layer import side_stream  # noqa: E402

M, HIDDEN, ROWS, TOPK, CALLS = 6, 5120, 4096, 512, 8


def no_join(default_fn, aux_fns, start_event, done_events, aux_streams, enable):
    """execute_in_parallel without the final wait on the side stream."""
    start_event.record()
    with torch.cuda.stream(aux_streams[0]):
        start_event.wait()
        aux_fns[0]()
        done_events[0].record()
    return default_fn(), [None]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutant", choices=["none", "no_join"], default="none")
    mutant = ap.parse_args().mutant
    if mutant == "no_join":
        side_stream.execute_in_parallel = no_join
    torch.manual_seed(0)
    dev = torch.device("cuda")
    w = [torch.randn(HIDDEN, HIDDEN, device=dev, dtype=torch.bfloat16) / 64]
    w.append(torch.randn(HIDDEN, HIDDEN, device=dev, dtype=torch.bfloat16) / 64)
    table = torch.randn(ROWS, HIDDEN, device=dev, dtype=torch.bfloat16)
    x = torch.empty(M, HIDDEN, device=dev, dtype=torch.bfloat16)
    ids_in = torch.empty(M, TOPK, device=dev, dtype=torch.int64)
    ids = torch.zeros(M, TOPK, device=dev, dtype=torch.int64)  # persistent
    stream = torch.cuda.Stream()
    start, done = torch.cuda.Event(), torch.cuda.Event()

    def a():
        return (x @ w[0]) @ w[1]

    def timed(fn, n=20):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(True)
        fn()
        e0.record()
        for _ in range(n):
            fn()
        e1.record()
        torch.accelerator.synchronize()
        return e0.elapsed_time(e1) * 1e3 / n

    torch.cuda._sleep(10**8)  # leave the idle clock before calibrating
    a_us = timed(a)
    cycles = 10**6
    cycles = int(cycles * 3 * a_us / timed(lambda: torch.cuda._sleep(cycles)))

    def k():
        torch.cuda._sleep(cycles)
        ids.copy_(ids_in)

    def b(out_a):
        rows = table.index_select(0, ids.view(-1)).view(M, TOPK, HIDDEN)
        return out_a + rows.sum(1)

    a_out = [None]

    def a_saving():  # B reads A's output
        a_out[0] = a()
        return a_out[0]

    def call(s):
        out = side_stream.fork_join(a_saving, k, lambda: b(a_out[0]), s, start, done)
        if s is not None:  # rejoin before capture ends; a no-op unless no_join
            torch.cuda.current_stream().wait_event(done)
        return out

    def refill(i):
        g = torch.Generator(device=dev).manual_seed(1000 + i)
        x.copy_(torch.randn(M, HIDDEN, device=dev, generator=g).to(x.dtype))
        ids_in.copy_(torch.randint(0, ROWS, (M, TOPK), device=dev, generator=g))

    def serial_ref():
        ref_a = a()
        torch.cuda._sleep(cycles)
        return ref_a + table.index_select(0, ids_in.view(-1)).view(M, TOPK, HIDDEN).sum(
            1
        )

    for _ in range(3):
        call(stream)
    torch.accelerator.synchronize()
    graphs = {}
    for name, s in (("fork", stream), ("serial", None)):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            graphs[name] = (g, call(s))
    ok = True
    for mode in ("eager", "graph"):
        bad = 0
        for i in range(CALLS):
            refill(i)
            ref = serial_ref()
            if mode == "eager":
                out = call(stream)
            else:
                graphs["fork"][0].replay()
                out = graphs["fork"][1]
            torch.accelerator.synchronize()
            bad += not torch.equal(out, ref)
        ok &= bad == 0
        print(f"{mode}: {CALLS - bad}/{CALLS} calls bitwise equal to serial")
    times = {"fork": [], "serial": []}
    for _ in range(50):
        for name in times:
            times[name].append(timed(graphs[name][0].replay, n=5))
    fork_us, serial_us = (statistics.median(times[n]) for n in ("fork", "serial"))
    print(
        f"LOCAL timing (shape only): A {a_us:.0f} us, K ~{3 * a_us:.0f} us; "
        f"graph replay fork {fork_us:.0f} us vs serial {serial_us:.0f} us"
    )
    print(f"SIDE-STREAM-CHECK {'PASS' if ok else 'FAIL'} (mutant {mutant})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
