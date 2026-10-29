# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pivot floors (MODEL): floor_model.py's per-sublayer method on other splits and
hardware. Batch 1, DSpark k5 verify (6 rows) + draft, one context length.

Reuses floor_model.weights / context_reads and the same window formulas, and
checks that the 4xH200 TP4 config reproduces floor_model.py's STEP floor.

Per config:
  tp        TP ways for attention, shared experts, head (as floor_model.py).
  moe_tp    TP ways inside an expert; moe_ep expert-parallel groups (each holds
            n_experts / moe_ep whole experts, TP-split moe_tp ways).
  Routed bytes per rank = E[max over EP groups of distinct experts hit] x expert
            bytes / moe_tp; the rank in the busiest group bounds the window.
            Uniform routing, exact for 2 groups, seeded Monte Carlo otherwise.
  ar_attn / ar_moe  all-reduce at the attention / MoE boundary. With batch-1
            rows replicated on every rank, EP needs no token dispatch: the
            combine is one all-reduce over all ranks holding partials.
  bw        achieved HBM bandwidth = 0.84 x datasheet (H200: 4.041 / 4.8).

Usage: pivot.py tensors.tsv config.json floor_model.py [--context L]
"""

import argparse
import importlib.util
import json
import math
import random
from collections import defaultdict
from functools import cache

ACHIEVED = 330.97e6 / 81.9e-6 / 1e12 / 4.8  # H200 head GEMV / datasheet (0.842)
AR4_R6, AR4_R1 = 2.82, 2.597  # FlashInfer one-shot 4xH200, rows 6 / 1 (MEASURED)
AR8_R1 = 4.54  # 8xH200 NVLS all-reduce, 1x5120 bf16 (MEASURED, run 8)
AR8_R6 = AR8_R1 * AR4_R6 / AR4_R1  # MODEL: 4-rank rows-6/rows-1 ratio
ROWS = 6


@cache
def expected_max(d: int, n: int, groups: int, samples: int = 200_000) -> float:
    """E[max over groups of distinct experts hit], d of n uniform, n/groups each."""
    if groups == 1:
        return float(d)
    size = n // groups
    if groups == 2:
        return sum(
            max(k, d - k) * math.comb(size, k) * math.comb(size, d - k)
            for k in range(d + 1)
        ) / math.comb(n, d)
    rng = random.Random(20261029)
    total = 0
    for _ in range(samples):
        counts = [0] * groups
        for e in rng.sample(range(n), d):
            counts[e // size] += 1
        total += max(counts)
    return total / samples


def step_floor(fm, cfg, tensors, L, c, d_target, d_draft, H, chain0):
    """Return (bytes us, latency us, floor us, bytes-bound windows, windows)."""
    tp, moe_tp, ep, bw = c["tp"], c["moe_tp"], c["moe_ep"], c["bw"]
    rows = defaultdict(float, fm.weights(tensors, tp, d_target, d_draft))
    nl = cfg["num_hidden_layers"]
    for owner, part in list(rows):
        if part == "routed":
            d, n = (
                (d_draft, cfg["mtp_n_routed_experts"])
                if owner.startswith("mtp")
                else (d_target, cfg["n_routed_experts"])
            )
            rows[(owner, part)] *= tp / moe_tp * expected_max(d, n, ep) / d
    for i in range(nl + 3):
        owner = f"layers.{i}" if i < nl else f"mtp.{i - nl}"
        for part, n in fm.context_reads(cfg, i, L).items():
            rows[(owner, part)] += n

    def us(n):
        return n / (bw * 1e6)

    def window(owner, moe, next_owner):
        get = lambda part, o=owner: rows.get((o, part), 0.0)  # noqa: E731
        mhc = get("mhc") / 2
        if moe:
            boundary = c["ar_moe"] + 2 * H
            engram = get("engram", next_owner) if next_owner else 0.0
            n = get("router") + get("shared") + get("routed") + mhc + engram
            hops = 4 * H + (c["ar_attn"] + H if engram else 0.0)
            ordered = us(get("router") + get("routed") + mhc + engram) + hops
            return us(n), hops + boundary, max(us(n), ordered) + boundary, us(n) >= ordered
        boundary = c["ar_attn"] + 2 * H
        n = sum(get(k) for k in ("attn", "kv", "index", "index_keys", "main_proj"))
        n += mhc
        chain = chain0 + (3 * H if get("index_keys") else 0.0)
        chain += H if get("main_proj") else 0.0
        return us(n), chain + boundary, max(us(n), chain) + boundary, us(n) >= chain

    prologue = c["ar_attn"] + 2 * H
    tot = [0.0, prologue, prologue, 0, 0]
    for wi in range(2 * nl):
        layer, moe = divmod(wi, 2)
        nxt = f"layers.{layer + 1}" if layer + 1 < nl else None
        fb, fl, fx, bound = window(f"layers.{layer}", bool(moe), nxt)
        tot = [tot[0] + fb, tot[1] + fl, tot[2] + fx, tot[3] + bound, tot[4] + 1]
    for i in range(3):
        for moe in (False, True):
            fb, fl, fx, bound = window(f"mtp.{i}", moe, None)
            tot = [tot[0] + fb, tot[1] + fl, tot[2] + fx, tot[3] + bound, tot[4] + 1]
    head = us(rows[("head", "head")])
    markov = us(sum(n for (o, part), n in rows.items() if part == "markov"))
    ar_head = c["ar_attn"]
    tails = [
        (head, ar_head + H),  # draft head
        (markov, 20 * H),  # Markov x5
        (head, ar_head + H),  # target head
        (0.0, 2 * H),  # accept + inputs
    ]
    for fb, fl in tails:
        tot = [tot[0] + fb, tot[1] + fl, tot[2] + fb + fl, tot[3], tot[4]]
    return tot


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tensors")
    p.add_argument("config")
    p.add_argument("floor_model")
    p.add_argument("--context", type=int, default=155592)
    p.add_argument("--d-target", type=int, default=22)
    p.add_argument("--d-draft", type=int, default=18)
    p.add_argument("--al", type=float, default=3.51)
    # 6c step median (prof-6c/step.txt), for a what-if at today's step / floor ratio
    p.add_argument("--measured-step", type=float, default=9986.8)
    a = p.parse_args()
    spec = importlib.util.spec_from_file_location("floor_model", a.floor_model)
    fm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fm)
    cfg = json.load(open(a.config))["text_config"]
    cfg.setdefault("mtp_n_routed_experts", 128)  # mtp.*.ffn.gate.weight [128,5120]
    h200, b200 = ACHIEVED * 4.8, ACHIEVED * 8.0
    configs = [
        ("4xH200 TP4 (si-spec base)", dict(tp=4, moe_tp=4, moe_ep=1, bw=h200,
                                            ar_attn=AR4_R6, ar_moe=AR4_R6)),
        ("8xH200 TP8", dict(tp=8, moe_tp=8, moe_ep=1, bw=h200,
                             ar_attn=AR8_R6, ar_moe=AR8_R6)),
        ("8xH200 attn TP4 x2 + MoE TP4xEP2", dict(tp=4, moe_tp=4, moe_ep=2, bw=h200,
                                                 ar_attn=AR4_R6, ar_moe=AR8_R6)),
        ("8xH200 TP8 + MoE EP8", dict(tp=8, moe_tp=1, moe_ep=8, bw=h200,
                                       ar_attn=AR8_R6, ar_moe=AR8_R6)),
        ("4xB200 TP4", dict(tp=4, moe_tp=4, moe_ep=1, bw=b200,
                             ar_attn=AR4_R6, ar_moe=AR4_R6)),
        ("8xB200 TP8", dict(tp=8, moe_tp=8, moe_ep=1, bw=b200,
                             ar_attn=AR8_R6, ar_moe=AR8_R6)),
    ]  # fmt: skip
    print(
        f"L={a.context} D={a.d_target}/{a.d_draft} AL={a.al} achieved/datasheet="
        f"{ACHIEVED:.3f} bw H200={h200:.3f} B200={b200:.3f} TB/s "
        f"AR4 rows6={AR4_R6} AR8 rows6={AR8_R6:.2f} (MODEL from {AR8_R1} rows1)"
    )
    print(
        "E[max distinct experts per EP group]: "
        f"EP2 target {expected_max(a.d_target, 384, 2):.2f} "
        f"draft {expected_max(a.d_draft, 128, 2):.2f}; "
        f"EP8 target {expected_max(a.d_target, 384, 8):.2f} "
        f"draft {expected_max(a.d_draft, 128, 8):.2f}"
    )
    for H, chain in ((1.0, 12.0), (1.5, 15.0)):
        print(f"\nhand-off H={H} attention chain={chain}")
        print(f"{'config':36s} {'bytes us':>9s} {'latency us':>10s} {'floor us':>9s} "
              f"{'binds':>9s} {'tok/s':>6s} {'at 6c ratio':>16s}")  # fmt: skip
        ratio = None
        for name, c in configs:
            fb, fl, fx, _, _ = step_floor(
                fm, cfg, a.tensors, a.context, c, a.d_target, a.d_draft, H, chain
            )
            ratio = ratio or a.measured_step / fx  # the first config is the base
            binds = "bandwidth" if fb > fl else "latency"
            what_if = fx * ratio
            print(f"{name:36s} {fb:9.1f} {fl:10.1f} {fx:9.1f} {binds:>9s} "
                  f"{a.al / fx * 1e6:6.0f} {what_if / 1e3:7.2f} ms "
                  f"{a.al / what_if * 1e6:4.0f}/s")  # fmt: skip
        print(f"6c ratio = {a.measured_step} / base floor = {ratio:.2f}")


if __name__ == "__main__":
    main()
