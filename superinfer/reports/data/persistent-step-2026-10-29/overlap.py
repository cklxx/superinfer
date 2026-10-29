# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Overlap floor of a persistent decode step (MODEL): floor_model.py's bytes and
latency terms, with idle HBM time spent prefetching later weights into a
bounded on-chip buffer (L2).

The step is a list of phases in execution order. Each phase has:
  lat   dependency latency (hand-offs, chains, all-reduces), us;
  own   prefetchable bytes it needs (weights, SWA KV, index keys);
  dep   bytes that can only be read once the phase starts (routed experts after
        top-k, compressed-KV gathers after the indexer).
A phase lasts max(lat, (own not yet buffered + dep) / BW), or lat + bytes / BW
for a serial phase (the router gate before its hand-offs). Whatever HBM time a
phase leaves idle reads later phases' `own` bytes, in order, into a buffer of
capacity C; a phase consumes its buffered bytes when it starts. Three steps run
back to back (the next step's weights prefetch during the Markov loop); the last
one is reported. C = 0 is floor_model.py's per-window floor without prefetch.

Usage: overlap.py tensors.tsv config.json floor_model.py [--context L]
           [--buffer-mb 0 8 16 25 32 50 1e9]
"""

import argparse
import importlib.util
import json
from dataclasses import dataclass


@dataclass
class Phase:
    name: str
    lat: float
    own: float
    dep: float = 0.0
    serial: bool = False


def load(path: str):
    spec = importlib.util.spec_from_file_location("floor_model", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def phases(fm, a, cfg: dict, rows: dict) -> list[Phase]:
    H, AR = a.hand_off, a.ar
    boundary = AR + 2 * H
    nl = cfg["num_hidden_layers"]
    out: list[Phase] = [Phase("prologue boundary", boundary, 0.0)]

    def layer(owner: str, i: int, nxt: str | None) -> None:
        get = lambda part, o=owner: rows.get((o, part), 0.0)  # noqa: E731
        mhc = get("mhc") / 2
        ratio = cfg["compress_ratios"][i] if i < len(cfg["compress_ratios"]) else 0
        topk_kv = fm.ROWS * cfg["index_topk"] * fm.KV_TOKEN if ratio and i < nl else 0
        own = sum(get(k) for k in ("attn", "index", "index_keys", "main_proj"))
        own += get("kv") - topk_kv + mhc
        chain = a.attn_chain + (3 * H if get("index_keys") else 0.0)
        chain += H if get("main_proj") else 0.0
        out.append(Phase(f"{owner} attention", chain, own, topk_kv))
        out.append(Phase(f"{owner} attention boundary", boundary, 0.0))
        out.append(Phase(f"{owner} gate + top-k", 2 * H, get("router"), serial=True))
        out.append(Phase(f"{owner} experts", 0.0, get("shared") + mhc, get("routed")))
        engram = get("engram", nxt) if nxt else 0.0
        out.append(Phase(f"{owner} combine", 2 * H + (AR + H if engram else 0.0), engram))
        out.append(Phase(f"{owner} moe boundary", boundary, 0.0))

    for i in range(nl):
        layer(f"layers.{i}", i, f"layers.{i + 1}" if i + 1 < nl else None)
    head = rows[("head", "head")]
    markov = sum(n for (_, part), n in rows.items() if part == "markov")
    out.append(Phase("target head", AR + H, head))
    out.append(Phase("accept + draft inputs", 2 * H, 0.0))
    for i in range(3):
        layer(f"mtp.{i}", nl + i, None)
    out.append(Phase("draft head", AR + H, head))
    for p in range(fm.MARKOV_POSITIONS):
        out.append(Phase(f"markov {p}", 4 * H, markov / fm.MARKOV_POSITIONS))
    out.append(Phase("next inputs", 0.0, 0.0))
    return out


def simulate(step: list[Phase], bw: float, cap: float, steps: int = 3) -> list[float]:
    seq = step * steps
    buffered = [0.0] * len(seq)  # bytes of each phase's `own` already on chip
    durations, ahead = [], 1
    for i, ph in enumerate(seq):
        need = ph.own - buffered[i] + ph.dep
        if ph.serial:
            dur = ph.lat + need / bw
        else:
            dur = max(ph.lat, need / bw)
        spare = bw * dur - need
        ahead = max(ahead, i + 1)
        occupied = sum(buffered[i + 1 : ahead + 1])
        while spare > 1e-9 and ahead < len(seq) and occupied < cap:
            take = min(seq[ahead].own - buffered[ahead], spare, cap - occupied)
            buffered[ahead] += take
            spare -= take
            occupied += take
            if buffered[ahead] >= seq[ahead].own - 1e-9:
                ahead += 1
        durations.append(dur)
    n = len(step)
    return durations[(steps - 1) * n :]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("tensors")
    p.add_argument("config")
    p.add_argument("floor_model")
    p.add_argument("--context", type=int, default=155592)
    p.add_argument("--buffer-mb", type=float, nargs="+",
                   default=[0, 8, 16, 25, 32, 50, 1e9])
    p.add_argument("--tp", type=int, default=4)
    p.add_argument("--d-target", type=int, default=22)
    p.add_argument("--d-draft", type=int, default=18)
    p.add_argument("--bw", type=float, default=330.97e6 / 81.9e-6 / 1e12)
    p.add_argument("--ar", type=float, default=2.82)
    p.add_argument("--hand-off", type=float, default=1.0)
    p.add_argument("--attn-chain", type=float, default=12.0)
    a = p.parse_args()
    fm = load(a.floor_model)
    cfg = json.load(open(a.config))["text_config"]
    rows = dict(fm.weights(a.tensors, a.tp, a.d_target, a.d_draft))
    for i in range(cfg["num_hidden_layers"] + 3):
        nl = cfg["num_hidden_layers"]
        owner = f"layers.{i}" if i < nl else f"mtp.{i - nl}"
        for part, n in fm.context_reads(cfg, i, a.context).items():
            rows[(owner, part)] = rows.get((owner, part), 0.0) + n
    step = phases(fm, a, cfg, rows)
    bw = a.bw * 1e6  # bytes per us
    total = sum(ph.own + ph.dep for ph in step)
    dep = sum(ph.dep for ph in step)
    lat = sum(ph.lat for ph in step)
    print(
        f"L={a.context} tp={a.tp} bw={a.bw:.3f} TB/s ar={a.ar} H={a.hand_off} "
        f"attn-chain={a.attn_chain}: {len(step)} phases per step"
    )
    print(
        f"bytes {total / 1e6:.1f} MB = {total / bw:.1f} us; dependent bytes "
        f"{dep / 1e6:.1f} MB = {dep / bw:.1f} us; latency sum {lat:.1f} us"
    )
    print(
        f"lower bounds: max(bytes, latency) {max(total / bw, lat):.1f} us; "
        f"latency + dependent bytes {lat + dep / bw:.1f} us"
    )
    print(f"{'buffer MB':>10s} {'step us':>9s} {'tok/s @3.51':>12s}")
    for mb in a.buffer_mb:
        d = simulate(step, bw, mb * 1e6)
        print(f"{mb:10.0f} {sum(d):9.1f} {3.51e6 / sum(d):12.0f}")
    per = {}
    for ph in step:
        owner, _, rest = ph.name.partition(" ")
        key = {"layers": rest, "mtp": "draft " + rest}.get(owner.split(".")[0], ph.name)
        own, dp, lt = per.get(key, (0.0, 0.0, 0.0))
        per[key] = (own + ph.own, dp + ph.dep, lt + ph.lat)
    print("per phase kind, summed over the step: prefetchable MB, dependent MB, latency us")
    for k, (own, dp, lt) in per.items():
        print(f"  {k:24s} {own / 1e6:9.1f} {dp / 1e6:9.1f} {lt:8.1f}")


if __name__ == "__main__":
    main()
