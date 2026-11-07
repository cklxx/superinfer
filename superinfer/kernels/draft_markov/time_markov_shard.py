# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Harness link of CLAIMS.md record 1: one rank's Markov loop, stock vs sharded.

    python superinfer/kernels/draft_markov/time_markov_shard.py [--rows 1]

Three CUDA graphs of the 5-position loop at batch ``--rows``:
- **stock:** ``_sample_sequential``'s ops (embedding, full replicated
  ``markov_w2`` GEMV through ``F.linear``, bf16 add, ``gumbel_sample`` with the
  logits cache, token write);
- **shard-cublas:** one rank's slice (vocab / ``--tp``), 3 launches per
  position: cuBLAS shard GEMV, ``shard_position`` with that bias (its last
  block writes the exchange slot), ``global_pick`` (token, next embedding row).
  Bitwise equal to stock (check_markov_shard.py);
- **shard-fused:** 2 launches per position, the GEMV inside
  ``shard_position``. Not bitwise (summation order).

One GPU cannot run the exchange: each sharded loop adds ``--exchange-us`` per
position (default 3.9, the mean one-shot all-reduce per call in the run 24
draft graph, MEASURED), reported as a MODEL term next to the measured time.

Each replay starts with L2 flushed by a 128 MB read outside the timed window
(serving reaches the loop right after the 331 MB draft-head GEMV). Arms run
in ``--blocks`` blocks of ``--replays`` replays, rotated; prints each arm's
median per loop, the paired saving vs stock with a 95% t interval over blocks,
the CLAIMS gate line, and the shard kernel's registers and spills.
"""

import argparse
import os
import statistics
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import markov_shard as ms  # noqa: E402

from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample  # noqa: E402

V, STEPS = 129280, 5
T975 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    11: 2.201,
    12: 2.179,
    14: 2.145,
    19: 2.093,
}


def interval(base, cand):
    d = [b - c for b, c in zip(base, cand)]
    m = statistics.mean(d)
    h = T975.get(len(d) - 1, 2.0) * statistics.stdev(d) / len(d) ** 0.5
    return m, m - h, m + h, h


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, default=1)
    p.add_argument("--tp", type=int, default=4)
    p.add_argument("--blocks", type=int, default=10)
    p.add_argument("--replays", type=int, default=20)
    p.add_argument("--exchange-us", type=float, default=3.9)
    p.add_argument(
        "--eager-once",
        action="store_true",
        help="run each arm once without graphs and exit (for ncu)",
    )
    a = p.parse_args()
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(0)
    rows, shard = a.rows, -(-V // a.tp)  # rank 0's shard: the largest under a ceil split
    w1 = (torch.randn(V, ms.R, generator=g, device=dev) * 0.5).bfloat16()
    w2 = (torch.randn(V, ms.R, generator=g, device=dev) * 0.08).bfloat16()
    w2s = w2[:shard].clone()
    base = (torch.randn(rows, STEPS, V, generator=g, device=dev) * 3).bfloat16()
    base_s = base[:, :, :shard].permute(1, 0, 2).contiguous()  # [steps, rows, shard]
    idx_map = torch.arange(rows, device=dev)
    temp = torch.ones(rows, device=dev)
    seeds = torch.randint(0, 2**62, (rows,), device=dev, generator=g)
    pos = torch.randint(100, 200000, (rows, 1), device=dev, generator=g)
    pos = (pos + torch.arange(STEPS, device=dev)).t().contiguous()  # [steps, rows]
    anchor = torch.randint(0, V, (rows,), device=dev, generator=g)
    cols = [torch.tensor(i, dtype=torch.int32, device=dev) for i in range(STEPS)]
    cache = torch.zeros(rows, STEPS, V, dtype=torch.bfloat16, device=dev)
    tokens = torch.zeros(rows, STEPS, dtype=torch.int64, device=dev)
    prev = torch.empty(rows, dtype=torch.int64, device=dev)
    emb = torch.empty(rows, ms.R, dtype=torch.bfloat16, device=dev)
    scratch = ms.ShardScratch(rows, shard, a.tp, dev)

    def stock():
        cur = anchor
        for i in range(STEPS):
            bias = F.linear(F.embedding(cur, w1), w2)
            cur = gumbel_sample(
                base[:, i] + bias,
                idx_map,
                temp,
                seeds,
                pos[i],
                True,
                True,
                cache,
                cols[i],
            )
            tokens[:, i] = cur

    def sharded(cublas):
        # per position: [GEMV,] shard kernel, (exchange: MODEL), global pick
        prev.copy_(anchor)
        if cublas:
            torch.index_select(w1, 0, anchor, out=emb)
        for i in range(STEPS):
            ms.shard_position(
                scratch,
                0,
                base_s[i],
                w1,
                w2s,
                prev,
                idx_map,
                temp,
                seeds,
                pos[i],
                cache,
                cols[i],
                0,
                bias=F.linear(emb, w2s) if cublas else None,
            )
            ms.global_pick(
                scratch.exchange,
                prev,
                tokens[:, i],
                w1 if cublas else None,
                emb if cublas else None,
            )

    arms = {
        "stock": stock,
        "shard-cublas": lambda: sharded(True),
        "shard-fused": lambda: sharded(False),
    }
    if a.eager_once:
        for fn in arms.values():
            fn()
        torch.accelerator.synchronize()
        print("MARKOV-HARNESS EAGER DONE")
        return
    graphs = {}
    for name, fn in arms.items():
        fn()
        torch.accelerator.synchronize()
        graphs[name] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graphs[name]):
            fn()
    flush = torch.empty(32 * 2**20, dtype=torch.float32, device=dev)
    acc = torch.empty((), device=dev)
    start, end = (torch.Event(enable_timing=True) for _ in range(2))
    for _ in range(50):
        for gr in graphs.values():
            gr.replay()
    per = {n: [] for n in arms}
    names = list(arms)
    for b in range(a.blocks):
        for n in names[b % 3 :] + names[: b % 3]:
            xs = []
            for _ in range(a.replays):
                torch.sum(flush, dim=0, out=acc)
                start.record()
                graphs[n].replay()
                end.record()
                torch.accelerator.synchronize()
                xs.append(start.elapsed_time(end) * 1e3)
            per[n].append(statistics.median(xs))
    gpu = torch.cuda.get_device_name()
    print(
        f"MEASURED {gpu}: Markov loop, {STEPS} positions, rows {rows}, tp {a.tp} "
        f"slice, cold L2 per replay, us per loop (median of {a.blocks} blocks x "
        f"{a.replays}): "
        + ", ".join(f"{n} {statistics.median(v):.2f}" for n, v in per.items())
    )
    xch = STEPS * a.exchange_us
    # CLAIMS.md: record 2 gates the bitwise arm; record 1 is the fused arm's
    for n, rec, lo_ok, hi_ok in (
        ("shard-cublas", 2, 85, 233),
        ("shard-fused", 1, 101, 260),
    ):
        m, lo, hi, h = interval(per["stock"], per[n])
        print(
            f"SAVING {n} vs stock: {m:+.2f} us, 95% CI [{lo:+.2f}, {hi:+.2f}] "
            f"(half-width {h:.2f}, {a.blocks} paired blocks); minus exchange "
            f"MODEL {xch:.1f} us: {m - xch:+.2f} us, CI [{lo - xch:+.2f}, "
            f"{hi - xch:+.2f}]"
        )
        ok = h <= 85 and m - xch >= 170 and hi - xch >= lo_ok and lo - xch <= hi_ok
        print(
            f"MARKOV-HARNESS-GATE {n} {'PASS' if ok else 'FAIL'}: need mean >= "
            f"170, half-width <= 85, CI meets [{lo_ok}, {hi_ok}] (CLAIMS record "
            f"{rec})"
        )
    k = ms.COMPILED
    print(f"shard kernel: {k.n_regs} regs, {k.n_spills} spills (last compiled)")
    print("MARKOV-HARNESS DONE")


if __name__ == "__main__":
    main()
