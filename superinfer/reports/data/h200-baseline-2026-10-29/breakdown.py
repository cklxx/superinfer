# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""breakdown.py [DIR]: group the target-verify graph's per-position kernel medians (target_seq.tsv from graph_seq.py)
into layers and roles. A layer starts at the mhc_pre_big_fuse kernel before its fusedDeepseekV4QNormRope kernel
(one per layer); its second mhc_pre_big_fuse (the FFN seam) splits the attention half from the MoE half."""

import collections
import os
import sys

D = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
rows = [
    line.rstrip("\n").split("\t")
    for line in open(os.path.join(D, "target_seq.tsv"))
    if not line.startswith("#")
]
rows = [(int(p), n, float(m)) for p, n, m, _, _ in rows]
q = [i for i, r in enumerate(rows) if r[1].startswith("fusedDeepseekV4QNormRope")]
pre = [i for i, r in enumerate(rows) if r[1].startswith("mhc_pre_big_fuse")]
starts = [max(p for p in pre if p < qi) for qi in q]
bounds = starts + [len(rows)]
IDX = (
    "paged_mqa_logits",
    "computeBlock",
    "computeDigit",
    "DeviceScan",
    "gatherTopK",
    "radixSort",
    "cooperative_topk",
    "_store_candidates",
    "_block_scores",
    "fill",
    "_candidate_flags",
    "_mask_candidates",
    "_indexer_k",
    "computeBlockwise",
)


def role(name, half):
    if name.startswith(("mhc_", "sm90_tf32_hc")):
        return "mHC seams"
    if name.startswith(("oneshotAllreduce", "ncclDev")):
        return "cross-GPU sum (all-reduce)"
    if half == "attn":
        if name.startswith(IDX):
            return "attn: indexer"
        if name.startswith("get_mla_metadata"):
            return "attn: get_mla_metadata"
        if name.startswith("flash_fwd"):
            return "attn: sparse MLA (FlashMLA)"
        if name.startswith(("humming", "nvjet", "splitK")):
            return "attn: projections (wqkv/wq_b/wo_a/wo_b ...)"
        return "attn: other (rope/insert/compress/topk idx)"
    if name == "humming":
        return "moe: humming GEMMs (routed W13/W2 + shared)"
    return "moe: routing + glue (gate, top-k, align, act, sum)"


tot, per_layer = collections.Counter(), []
for L in range(len(starts)):
    a, b = bounds[L], bounds[L + 1]
    p2 = [i for i in range(a, b) if rows[i][1].startswith("mhc_pre_big_fuse")]
    ffn = p2[1] if len(p2) > 1 else b
    lt = collections.Counter()
    for i in range(a, b):
        r = role(rows[i][1], "attn" if i < ffn else "moe")
        lt[r] += rows[i][2]
        tot[r] += rows[i][2]
    per_layer.append(lt)
pre_us = sum(r[2] for r in rows[: starts[0]])
grand = sum(tot.values()) + pre_us
print(
    f"{len(starts)} layers; target graph sum of per-kernel medians "
    f"{grand:.0f} us (pre-layer {pre_us:.0f})"
)
for c, v in tot.most_common():
    print(f"{v:7.0f} us {100 * v / grand:5.1f}% {v / len(starts):6.1f} us/layer  {c}")
indexer = {
    L: round(per_layer[L]["attn: indexer"])
    for L in range(len(starts))
    if per_layer[L]["attn: indexer"]
}
print("indexer us by layer:", indexer)
