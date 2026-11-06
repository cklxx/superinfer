"""Recompute the run 57 headline numbers from the files in this directory.

Run: python3 -I results.py  (from anywhere)
"""

import json
import os
import re
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
ARMS = {"a1": "A (main)", "b1": "B (main + moe_lean + dense_pinned)", "a2": "A (main)"}


def path(*p):
    return os.path.join(HERE, *p)


def spec_al(before, after):
    def counts(p):
        t = open(p).read()

        def g(n):
            return sum(float(v) for v in re.findall(rf"^{n}(?:{{[^}}]*}})? ([0-9.eE+]+)$", t, re.M))

        return g("vllm:spec_decode_num_drafts_total"), g("vllm:spec_decode_num_accepted_tokens_total")

    (d0, a0), (d1, a1) = counts(before), counts(after)
    return 1 + (a1 - a0) / (d1 - d0)


def requests(arm):
    rows = []
    with open(path(arm, "requests.tsv")) as f:
        next(f)
        for line in f:
            _, trace, turn, u, _, _ = line.rstrip("\n").split("\t")
            rows.append((trace, int(turn), float(u) if u else None))
    return rows


p50 = {}
for arm, cfg in ARMS.items():
    s = json.load(open(path(arm, "profile_export_aiperf.json")))
    u, cg = s["output_token_throughput_per_user"], s["inter_chunk_latency"]
    p50[arm] = u["p50"]
    al = spec_al(path(arm, "spec-before.txt"), path(arm, "spec-after.txt"))
    print(f"{arm} {cfg}: tok/s per user p50 {u['p50']:.1f} avg {u['avg']:.1f} n {u['count']}, "
          f"chunk gap p50 {cg['p50']:.3f} ms, AL {al:.3f}")

a_mean = (p50["a1"] + p50["a2"]) / 2
print(f"B vs mean(A): {p50['b1']:.1f} / {a_mean:.1f} = {100 * (p50['b1'] / a_mean - 1):+.2f}%  "
      f"(A drift a2/a1 {100 * (p50['a2'] / p50['a1'] - 1):+.2f}%)")

# Paired by (trace, turn, k-th occurrence in start order): keys repeat within a run, and start order differs across runs.
def keyed(rows):
    seen, out = {}, {}
    for trace, turn, u in rows:
        k = seen[(trace, turn)] = seen.get((trace, turn), -1) + 1
        if u:
            out[(trace, turn, k)] = u
    return out


ka, kb, k2 = keyed(requests("a1")), keyed(requests("b1")), keyed(requests("a2"))
common = sorted(set(ka) & set(kb) & set(k2))
ratios = [kb[k] / ((ka[k] + k2[k]) / 2) for k in common]
print(f"per-request B/mean(A) median {statistics.median(ratios):.4f} over {len(common)} requests present in all 3 arms "
      f"({len(ka)}/{len(kb)}/{len(k2)} with tok/s)")
aa = [k2[k] / ka[k] for k in common]
print(f"per-request a2/a1 median {statistics.median(aa):.4f} (A-vs-A noise)")

g = json.load(open(path("accb", "gates", "gsm8k.json")))
print(f"accb gsm8k {g['accuracy']:.3f} invalid {g['invalid']} n {len(g['labels'])}")
print(f"accb real160 AL {spec_al(path('accb', 'bench', 'spec-before.txt'), path('accb', 'bench', 'spec-after.txt')):.3f}")
for line in open(path("report-merged.txt")):
    if line.startswith(("E2E-GSM8K", "E2E-AL", "E2E-LOGPROB GATE", "E2E-TRACE")):
        print(line.rstrip())
