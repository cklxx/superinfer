# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""moe_launches.py SQLITE: per-MoE-layer launch table of the verify graph, device 0.

Window per MoE layer (si-spec's convention): end of the attention boundary's
mhc_pre_big_fuse -> end of the post-MoE boundary's mhc_pre_big_fuse. Main chain:
gate, topk, align, count_sort, W13, process_input, W2, mul_sum, add, AR,
mhc_fused, mhc_pre; aux: shared W13, act_and_mul, shared W2, joined by add.
Gap = start minus the end of the launch's predecessor on the chain (for add, the
later of mul_sum and shared W2). Medians over replays x regular layers; layers
whose next boundary is not AR + mhc_fused (before an Engram layer, the last
layer) are skipped.
"""

import collections
import sqlite3
import statistics
import sys

ORDER = ["gate", "topk", "align", "count_sort", "W13", "process_input", "W2",
         "mul_sum", "add", "AR", "mhc_fused", "mhc_pre"]  # fmt: skip
GLUE = ("align", "count_sort", "process_input", "mul_sum")


def replays(path):
    c = sqlite3.connect(path)
    names = dict(c.execute("select id, value from StringIds"))
    rows = c.execute(
        "select start, end, streamId, shortName, graphId "
        "from CUPTI_ACTIVITY_KIND_KERNEL where deviceId = 0 order by start"
    ).fetchall()
    by = collections.Counter(r[4] for r in rows)
    graph = max((g for g in by if g), key=lambda g: by[g])
    k = [(s, e, st, names[n]) for s, e, st, n, g in rows if g == graph]
    emb = [i for i, r in enumerate(k) if r[3] == "vocab_parallel_embedding_kernel"]
    reps = [k[a:b] for a, b in zip(emb, emb[1:] + [len(k)])]
    return graph, [r for r in reps if len(r) == len(reps[0])]


def first(r, indices, pred):
    return next(j for j in indices if pred(r[j]))


def layer(r, pi):
    """Indices of one MoE layer's launches around its process_input at pi."""
    main = r[pi][2]
    back, ahead = range(pi - 1, -1, -1), range(pi + 1, len(r))
    idx = {"process_input": pi}
    idx["W13"] = first(r, back, lambda x: x[2] == main and x[3] == "humming")
    idx["count_sort"] = first(
        r, back, lambda x: x[3] == "count_and_sort_expert_tokens_kernel"
    )
    idx["align"] = first(r, back, lambda x: x[3] == "moe_align_block_size_kernel")
    idx["topk"] = first(r, back, lambda x: "topk" in x[3].lower())
    pre_prev = first(
        r, range(idx["topk"] - 1, -1, -1), lambda x: x[3].startswith("mhc_pre_big")
    )
    idx["gate"] = pre_prev + 1
    idx["W2"] = first(r, ahead, lambda x: x[2] == main and x[3] == "humming")
    idx["mul_sum"] = first(r, ahead, lambda x: x[3] == "moe_fused_mul_sum_kernel")
    idx["add"] = first(
        r,
        range(idx["mul_sum"] + 1, len(r)),
        lambda x: x[3] == "vectorized_elementwise_kernel",
    )
    idx["AR"] = idx["add"] + 1
    idx["mhc_fused"] = idx["AR"] + 1
    if not r[idx["mhc_fused"]][3].startswith("mhc_fused"):
        return None, None, None
    idx["mhc_pre"] = idx["mhc_fused"] + 1
    aux = [
        j
        for j in range(idx["gate"] + 1, idx["add"])
        if r[j][2] != main and r[j][3] in ("humming", "act_and_mul_kernel")
    ]
    return idx, pre_prev, aux


def main():
    graph, reps = replays(sys.argv[1])
    print(f"{sys.argv[1]}: graph {graph} replays {len(reps)} "
          f"kernels/replay {len(reps[0])}")  # fmt: skip
    dur, gap = collections.defaultdict(list), collections.defaultdict(list)
    aux_dur, span, slack = collections.defaultdict(list), [], []
    for r in reps:
        for pi in (i for i, x in enumerate(r) if x[3] == "process_input_kernel"):
            idx, pre_prev, aux = layer(r, pi)
            if idx is None:
                continue
            for name, j in zip(("sh_W13", "sh_act", "sh_W2"), aux):
                aux_dur[name].append((r[j][1] - r[j][0]) / 1e3)
            slack.append((r[idx["mul_sum"]][1] - r[aux[-1]][1]) / 1e3)
            prev_end = r[pre_prev][1]
            for name in ORDER:
                s, e = r[idx[name]][0], r[idx[name]][1]
                if name == "add":
                    prev_end = max(prev_end, r[aux[-1]][1])
                gap[name].append((s - prev_end) / 1e3)
                dur[name].append((e - s) / 1e3)
                prev_end = e
            span.append((r[idx["mhc_pre"]][1] - r[pre_prev][1]) / 1e3)
    med = statistics.median
    per = len(span) // len(reps)
    print(f"MoE layers sampled {len(span)} (= replays x {per})")
    print(f"{'launch':14s} {'dur_med':>8s} {'gap_med':>8s} {'dur_mean':>8s}")
    for name in ORDER:
        print(f"{name:14s} {med(dur[name]):8.2f} {med(gap[name]):8.2f} "
              f"{statistics.fmean(dur[name]):8.2f}")  # fmt: skip
    print(f"{'sum':14s} {sum(med(dur[n]) for n in ORDER):8.2f} "
          f"{sum(med(gap[n]) for n in ORDER):8.2f}")  # fmt: skip
    for name, v in aux_dur.items():
        print(f"aux {name:10s} {med(v):8.2f}")
    print(f"aux ends before mul_sum ends by (us): median {med(slack):.2f} "
          f"min {min(slack):.2f}")  # fmt: skip
    print(f"window span (us): median {med(span):.2f} mean {statistics.fmean(span):.2f}")
    glue = sum(med(dur[n]) + med(gap[n]) for n in GLUE)
    print(f"glue {'+'.join(GLUE)} (dur + gap) per layer (us): {glue:.2f}")


if __name__ == "__main__":
    main()
