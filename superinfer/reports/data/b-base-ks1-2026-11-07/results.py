"""Recompute the run 58 (ks1-r5) headline numbers from the files in this directory.

Run: python3 -I results.py  (from anywhere)
"""

import json
import os
import re
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))


def path(*p):
    return os.path.join(HERE, *p)


def counters(p):
    t = open(p).read()

    def g(n):
        return sum(float(v) for v in re.findall(rf"^{n}(?:{{[^}}]*}})? ([0-9.eE+]+)$", t, re.M))

    pos = {}
    for i, v in re.findall(r'^vllm:spec_decode_num_accepted_tokens_per_pos_total{[^}]*position="(\d+)"[^}]*} '
                           r"([0-9.eE+]+)$", t, re.M):
        pos[int(i)] = pos.get(int(i), 0.0) + float(v)
    return g("vllm:spec_decode_num_drafts_total"), g("vllm:spec_decode_num_accepted_tokens_total"), pos


def spec(before, after):
    (d0, a0, p0), (d1, a1, p1) = counters(before), counters(after)
    rate = [(p1[i] - p0.get(i, 0.0)) / (d1 - d0) for i in sorted(p1)]
    return 1 + (a1 - a0) / (d1 - d0), rate


print("K sweep (real sampler, standard rejection, real160 c1 T 0.7, 80 requests per arm, unpaired):")
rk = {}
for arm in ("rk5", "rk6", "rk7"):
    j = json.load(open(path(arm, "bench", "bench.json")))
    al, rate = spec(path(arm, "bench", "spec-before.txt"), path(arm, "bench", "spec-after.txt"))
    # Decode time per output token, token-weighted, TTFT excluded: the arms' outputs differ in length (T 0.7, EOS),
    # so output tok/s also carries each request's TTFT share.
    n = j["completed"]
    dec = 1e3 * (sum(j["latencies"]) - n * j["mean_ttft_ms"] / 1e3) / (j["total_output_tokens"] - n)
    rk[arm] = (j["output_throughput"], j["median_itl_ms"], j["median_tpot_ms"], al, dec, j["mean_itl_ms"] / al)
    cond = [rate[0]] + [rate[i] / rate[i - 1] for i in range(1, len(rate))]
    print(f"  {arm}: AL {al:.3f} output tok/s {j['output_throughput']:.1f} ITL p50 {j['median_itl_ms']:.3f} ms "
          f"TPOT p50 {j['median_tpot_ms']:.3f} ms TTFT p50 {j['median_ttft_ms']:.1f} ms n {n}; output tokens "
          f"{j['total_output_tokens']}; decode {dec:.3f} ms/token (token-weighted, TTFT excluded); "
          f"mean ITL / AL {j['mean_itl_ms'] / al:.3f} ms/token")
    print(f"    accept by position: {' '.join(f'{x:.3f}' for x in rate)} | given the previous: "
          f"{' '.join(f'{x:.3f}' for x in cond)}")
for arm in ("rk6", "rk7"):
    t, i, p, a, d, q = rk[arm]
    t5, i5, p5, a5, d5, q5 = rk["rk5"]
    print(f"  {arm} vs rk5: decode tok/s {100 * (d5 / d - 1):+.2f}% (mean ITL / AL: {100 * (q5 / q - 1):+.2f}%), "
          f"output tok/s {100 * (t / t5 - 1):+.2f}%, ITL p50 {100 * (i / i5 - 1):+.2f}%, TPOT p50 {100 * (p / p5 - 1):+.2f}%, "
          f"AL {a - a5:+.3f}")


def requests(arm):
    seen, out = {}, {}
    with open(path(arm, "requests.tsv")) as f:
        next(f)
        for line in f:
            _, trace, turn, u, _, _ = line.rstrip("\n").split("\t")
            k = seen[(trace, turn)] = seen.get((trace, turn), -1) + 1
            if u:
                out[(trace, turn, k)] = float(u)
    return out


def tail(arm):
    gaps = []
    with open(path(arm, "chunk_gaps.tsv")) as f:
        next(f)
        for line in f:
            vals = line.rstrip("\n").split("\t")[1]
            gaps += [float(v) for v in vals.split(",")[2:]] if vals else []  # first 2 gaps per request dropped
    m = statistics.median(gaps)
    b1 = sum(m + 1.0 <= v <= m + 2.5 for v in gaps)
    b2 = sum(v > m + 2.5 for v in gaps)
    return m, len(gaps), 100 * b1 / len(gaps), 100 * b2 / len(gaps)


print("d1 (agentx 1.0.12 synthetic gate, c1, 900 s): sb = B, sd = B + SUPERINFER_ENGRAM_JOIN_BEFORE_MOE")
S = {}
for arm in ("sb", "sd"):
    s = json.load(open(path(arm, "profile_export_aiperf.json")))
    u, cg = s["output_token_throughput_per_user"], s["inter_chunk_latency"]
    al, _ = spec(path(arm, "spec-before.txt"), path(arm, "spec-after.txt"))
    m, n, b1, b2 = tail(arm)
    S[arm] = (u["p50"], cg["p50"], b1, b2)
    print(f"  {arm}: tok/s per user p50 {u['p50']:.1f} avg {u['avg']:.1f} n {u['count']}, chunk gap p50 {cg['p50']:.3f} ms, "
          f"AL {al:.3f}; chunk gaps n {n} median {m:.3f} ms, +1.0..+2.5 ms bin {b1:.2f}%, > +2.5 ms {b2:.2f}%")
kb, kd = requests("sb"), requests("sd")
com = sorted(set(kb) & set(kd))
r = statistics.median(kd[k] / kb[k] for k in com)
(pb, cb, b1b, b2b), (pd, cd, b1d, b2d) = S["sb"], S["sd"]
print(f"  sd vs sb: p50 {100 * (pd / pb - 1):+.2f}%, per-request median {r:.4f} over {len(com)} requests, "
      f"chunk gap p50 {1e3 * (cd - cb):+.0f} us, +1.0..+2.5 ms bin {b1d - b1b:+.2f} pp, > +2.5 ms {b2d - b2b:+.2f} pp")
