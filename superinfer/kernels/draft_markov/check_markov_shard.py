# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bitwise check: sharded Markov loop vs stock DSpark sequential sampling.

    python superinfer/kernels/draft_markov/check_markov_shard.py [--tp 4]

Stock is ``DSparkSpeculator._sample_sequential``'s math on one GPU: the full
``markov_w2`` GEMV through ``F.linear``, ``base + bias`` in bf16, then
``gumbel_sample`` with the draft logits cache. The sharded loop runs
``shard_position`` once per rank shard (each writes its slot of the exchange
buffer, as the all-reduce would deliver it) and ``global_pick``. Both loops
feed their own sampled token to the next position. Per case it compares the
tokens and the cache bitwise, and counts bias elements whose bf16 bits differ
from cuBLAS (a different fp32 summation order can move a bf16 rounding).

Cases: temperatures 0 / 0.7 / 1.0 and a mix, 1 and 4 requests, forced
cross-shard ties at temperature 0, and a forced winner at the last vocabulary
id (``tail``), which a ``V // tp`` split drops when tp does not divide V.
Shards use a ceil split, so any tp is covered. ``--mutant`` keys each shard's
noise by its local id (no vocabulary offset); the check must then fail. Exit 0 on
MARKOV-SHARD PASS, 1 on FAIL.
"""

import argparse
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from markov_shard import R, ShardScratch, global_pick, shard_position  # noqa: E402

from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample  # noqa: E402

V, STEPS = 129280, 5


def stock(base, w1, w2, prev, idx_map, temp, seeds, pos, cache):
    tokens = []
    for i in range(STEPS):
        bias = F.linear(F.embedding(prev, w1), w2)
        logits = base[:, i] + bias
        col = torch.tensor(i, dtype=torch.int32, device=base.device)
        prev = gumbel_sample(
            logits, idx_map, temp, seeds, pos[:, i], True, True, cache, col
        )
        tokens.append(prev)
    return torch.stack(tokens, 1)


def shard_bounds(tp):
    """Ceil split: contiguous, increasing, covering [0, V) even when tp does not
    divide V (a floor split would drop the top V % tp ids)."""
    size = -(-V // tp)
    return [(min(r * size, V), min(r * size + size, V)) for r in range(tp)]


def sharded(base, w1, w2, prev, idx_map, temp, seeds, pos, cache, tp, mutant, cublas):
    """Each rank's shard_position writes its slot of one exchange buffer, which
    is what the sum all-reduce of zero-padded per-rank buffers produces."""
    rows, bounds = prev.shape[0], shard_bounds(tp)
    scratch = [ShardScratch(rows, hi - lo, tp, base.device) for lo, hi in bounds]
    exchange = scratch[0].exchange
    for s in scratch[1:]:
        s.exchange = exchange
    tokens = torch.zeros(rows, STEPS, dtype=torch.int64, device=base.device)
    prev = prev.clone()
    emb = F.embedding(prev, w1) if cublas else None
    for i in range(STEPS):
        col = torch.tensor(i, dtype=torch.int32, device=base.device)
        for r, (lo, hi) in enumerate(bounds):
            shard_position(
                scratch[r],
                r,
                base[:, i, lo:hi].contiguous(),
                w1,
                w2[lo:hi],
                prev,
                idx_map,
                temp,
                seeds,
                pos[:, i],
                cache,
                col,
                lo,
                bias=F.linear(emb, w2[lo:hi]) if cublas else None,
                key_start=0 if mutant else None,
            )
        global_pick(exchange, prev, tokens[:, i], w1 if cublas else None, emb)
    return tokens


def bias_mismatch(w1, w2, prev):
    ref = F.linear(F.embedding(prev, w1), w2)
    acc = (F.embedding(prev, w1).float() @ w2.float().t()).to(torch.bfloat16)
    return int((ref.view(torch.int16) != acc.view(torch.int16)).sum())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tp", type=int, default=4)
    p.add_argument("--mutant", action="store_true")
    p.add_argument("--trials", type=int, default=20)
    p.add_argument(
        "--gemv",
        choices=("cublas", "fused"),
        default="cublas",
        help="cublas: shard bias by F.linear (bitwise target); fused: in-kernel",
    )
    a = p.parse_args()
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(0)
    w1 = (torch.randn(V, R, generator=g, device=dev) * 0.5).bfloat16()
    w2 = (torch.randn(V, R, generator=g, device=dev) * 0.08).bfloat16()
    ok, total = True, 0
    cases = []
    for reqs in (1, 4):
        for temps in ([0.0], [0.7], [1.0], [0.0, 0.7, 1.0, 1.3]):
            cases.append((reqs, temps, False))
    cases.append((1, [0.0], True))
    cases.append((4, [0.0], True))
    cases.append((1, [0.0], "tail"))
    cases.append((4, [0.0], "tail"))
    for reqs, temps, ties in cases:
        for trial in range(a.trials):
            max_reqs = 8
            base = (torch.randn(reqs, STEPS, V, generator=g, device=dev) * 3).bfloat16()
            if ties == "tail":
                # the winner is the last id, which a floor split never covers
                base[:, :, V - 1] = 60.0
            elif ties:
                # equal maxima straddling every shard boundary, lowest id must win
                for lo, _ in shard_bounds(a.tp)[1:]:
                    base[:, :, lo - 1] = 60.0
                    base[:, :, lo] = 60.0
            idx_map = torch.randperm(max_reqs, device=dev)[:reqs]
            temp = torch.zeros(max_reqs, device=dev)
            temp[idx_map] = torch.tensor(
                [temps[j % len(temps)] for j in range(reqs)], device=dev
            )
            seeds = torch.randint(0, 2**62, (max_reqs,), device=dev, generator=g)
            pos = torch.randint(100, 200000, (reqs, 1), device=dev, generator=g)
            pos = pos + torch.arange(STEPS, device=dev)
            prev = torch.randint(0, V, (reqs,), device=dev, generator=g)
            c0 = torch.zeros(max_reqs, STEPS, V, dtype=torch.bfloat16, device=dev)
            c1 = c0.clone()
            t0 = stock(base, w1, w2, prev, idx_map, temp, seeds, pos, c0)
            t1 = sharded(
                base,
                w1,
                w2,
                prev,
                idx_map,
                temp,
                seeds,
                pos,
                c1,
                a.tp,
                a.mutant,
                a.gemv == "cublas",
            )
            same_t = torch.equal(t0, t1)
            same_c = torch.equal(c0.view(torch.int16), c1.view(torch.int16))
            total += 1
            if not (same_t and same_c):
                ok = False
                print(
                    f"DIFFER reqs={reqs} temps={temps} ties={ties} trial={trial}: "
                    f"tokens {'equal' if same_t else 'differ'}, cache "
                    f"{'equal' if same_c else 'differ'}"
                )
                print(f"  stock {t0.tolist()}\n  shard {t1.tolist()}")
                diff = c0.view(torch.int16) != c1.view(torch.int16)
                print(
                    f"  cache differing elements per column {diff.sum((0, 2)).tolist()}"
                )
                break
        print(f"case reqs={reqs} temps={temps} ties={ties}: {'ok' if ok else 'FAIL'}")
        if not ok:
            break
    prev = torch.randint(0, V, (64,), device=dev, generator=g)
    print(
        f"bias bf16 elements differing between fp32 matmul and cuBLAS F.linear: "
        f"{bias_mismatch(w1, w2, prev)} of {64 * V}"
    )
    print(
        f"MARKOV-SHARD {'PASS' if ok else 'FAIL'}: {total} loops, tp {a.tp}, "
        f"gemv {a.gemv}{', mutant' if a.mutant else ''}"
    )
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
