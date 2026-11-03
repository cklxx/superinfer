"""cpath_ts.py: binding chain of a CUDA-graph replay from timestamps and stream ids alone.

For a trace with no graph topology (B, run 44: no hook), this is the run 27 rule with
the edges replaced by an inferred predecessor set:
  preds(K) = {the previous kernel on K's stream (stream order; PDL primaries live here)}
           U {kernels on other streams that ended by K.start + TOL (a full-completion join)}
Walk back from the last-ending kernel. At each kernel, take the pred with the latest
end (< K.end). Credit K with end(K) - end(binding pred), so the credits telescope to the
span. Split each credit into "wait" (max(0, K.start - end(pred))) and "run" (the rest).
An attribution rule, not a causal measurement. Validated against run 27's topology chain
(validate mode).

usage:
  cpath_ts.py run SQLITE OUT_PREFIX [--devices 0 1 2 3]
  cpath_ts.py validate RUN27_SQLITE RUN27_CRITICAL_PATH_JSON
"""

import collections
import csv
import json
import re
import sqlite3
import statistics
import sys

TOL = 96  # ns, 3 timestamp ticks (run 27)

CLASSES = [  # (class, regex on shortName or demangledName); first match wins
    ("moe LowBatchMoE", r"LowBatchMoEKernel"),
    ("dense DenseFp8Gemm", r"DenseFp8Gemm"),
    ("mhc hc_prenorm tf32 (deep_gemm)", r"hc_prenorm_gemm"),
    ("mhc pre_big_fuse (tilelang)", r"mhc_pre_big_fuse"),
    ("mhc Lamport AR", r"LamportMHC"),
    ("mhc QuadFinalizePublish", r"QuadFinalizePublish"),
    ("attn SmallDecode (MLA)", r"SmallDecode"),
    ("attn CombineInvRope", r"CombineInvRope"),
    ("attn QRope", r"QRope"),
    ("attn QkvNorm", r"QkvNorm"),
    ("idx IdxSelect2", r"IdxSelect2"),
    ("idx IdxLogits", r"IdxLogits"),
    ("idx cooperative_topk", r"cooperative_topk"),
    ("attn CuPrep3", r"CuPrep3"),
    ("attn UnionBuild", r"UnionBuild"),
    ("linear LLBf16SplitK", r"LLBf16SplitK"),
    ("humming", r"^humming$|humming<"),
    ("cublas nvjet/splitK", r"nvjet|cublasLt|splitKreduce"),
    ("nccl", r"nccl"),
    ("flashinfer mnnvl AR", r"mnnvl|oneshotAllreduce"),
    # run 27 (our stack) names, for validation
    ("ours back_half", r"^back_half_kernel$"),
    ("ours w13_ring", r"^w13_ring$"),
    ("ours w2_ring", r"^w2_ring$"),
    ("ours w13_act", r"^w13_act$"),
    ("ours w2_sum", r"^w2_sum$"),
    ("ours dsv4_topk", r"_dsv4_topk_kernel"),
]


SPLIT_GRID = ("dense DenseFp8Gemm",)


def klass(short, demangled, k=None):
    for name, rx in CLASSES:
        if re.search(rx, short) or re.search(rx, demangled):
            if k is not None and name in SPLIT_GRID:
                return f"{name} grid={k['grid']} cluster={k['cl']}"
            return name
    return "other"


def load(db, dev):
    q = ("SELECT k.start, k.end, k.streamId, k.correlationId, k.graphId, k.graphNodeId, s.value, d.value, k.gridX, k.clusterX "
         "FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id = k.shortName "
         "JOIN StringIds d ON d.id = k.demangledName WHERE k.deviceId = ? AND k.graphId IS NOT NULL "
         "ORDER BY k.start")
    by = collections.defaultdict(list)
    for st, en, sid, corr, gid, nid, sn, dn, gx, cx in db.execute(q, (dev,)):
        by[corr].append(dict(s=st, e=en, sid=sid, gid=gid, nid=nid, short=sn, dem=dn, grid=gx, cl=cx))
    return by


def chain(ks):
    ks = sorted(ks, key=lambda k: (k["s"], k["e"]))
    prev_same = {}
    last = {}
    for i, k in enumerate(ks):
        prev_same[i] = last.get(k["sid"])
        last[k["sid"]] = i
    ends = sorted(range(len(ks)), key=lambda i: ks[i]["e"])
    import bisect
    end_vals = [ks[i]["e"] for i in ends]
    cur = max(range(len(ks)), key=lambda i: ks[i]["e"])
    out = []
    t0 = min(k["s"] for k in ks)
    while True:
        k = ks[cur]
        cands = []
        p = prev_same[cur]
        if p is not None and ks[p]["e"] < k["e"]:
            cands.append(p)
        # latest-ending kernel on another stream that ended by k.start + TOL
        j = bisect.bisect_right(end_vals, k["s"] + TOL) - 1
        while j >= 0:
            q = ends[j]
            if q != cur and ks[q]["sid"] != k["sid"] and ks[q]["e"] < k["e"]:
                cands.append(q)
                break
            j -= 1
        if not cands:
            out.append((cur, k["e"] - t0, max(0, 0), k["e"] - k["s"]))
            # the first kernel: credit from the span start
            out[-1] = (cur, k["e"] - t0, k["s"] - t0, k["e"] - k["s"])
            break
        b = max(cands, key=lambda i: ks[i]["e"])
        credit = k["e"] - ks[b]["e"]
        wait = max(0, k["s"] - ks[b]["e"])
        out.append((cur, credit, wait, credit - wait))
        cur = b
    span = max(k["e"] for k in ks) - t0
    assert abs(sum(c for _, c, _, _ in out) - span) <= 1, "credits must telescope to the span"
    return ks, out[::-1], span


def replays(by, nkern=None):
    sizes = collections.Counter(len(v) for v in by.values())
    if nkern is None:
        common = [n for n, c in sizes.items() if c >= 10]
        nkern = max(common)
    corrs = sorted((c for c, v in by.items() if len(v) == nkern), key=lambda c: by[c][0]["s"])
    return nkern, corrs[1:]  # the first replay after cudaProfilerStart is excluded


def analyse(db, dev, nkern=None):
    by = load(db, dev)
    nkern, corrs = replays(by, nkern)
    per_class = collections.defaultdict(lambda: [0.0, 0.0, 0.0, 0.0, 0.0])  # credit, wait, run, busy, on-chain count
    spans, chains = [], {}
    for c in corrs:
        ks, ch, span = chain(by[c])
        spans.append(span)
        chains[c] = [(ks[i]["nid"], cr) for i, cr, _, _ in ch]
        for k in ks:
            per_class[klass(k["short"], k["dem"], k)][3] += k["e"] - k["s"]
        for i, cr, w, r in ch:
            pc = per_class[klass(ks[i]["short"], ks[i]["dem"], ks[i])]
            pc[0] += cr; pc[1] += w; pc[2] += r; pc[4] += 1
    n = len(corrs)
    rows = sorted(((name, *(v / n for v in vals)) for name, vals in per_class.items()), key=lambda r: -r[1])
    return nkern, n, spans, rows, chains, by, corrs


def run(path, prefix, devices):
    db = sqlite3.connect(path)
    allrows = {}
    with open(prefix + ".md", "w") as md:
        for dev in devices:
            nkern, n, spans, rows, _, _, _ = analyse(db, dev, NKERN)
            med = statistics.median(spans) / 1e3
            busy_tot = sum(r[4] for r in rows) / 1e3
            md.write(f"\n## device {dev}: target-verify replay ({nkern} kernels), {n} replays, span median {med:.1f} us "
                     f"(min {min(spans)/1e3:.1f}, max {max(spans)/1e3:.1f}); kernel busy sum {busy_tot:.1f} us\n\n")
            md.write("| class | chain credit us/replay | share of span | of which wait (gap before) | of which run | "
                     "busy sum us/replay | off-chain busy (busy - run) | on-chain kernels/replay |\n|---|---:|---:|---:|---:|---:|---:|---:|\n")
            tot = sum(r[1] for r in rows)
            for name, cr, w, rn, busy, cnt in rows:
                md.write(f"| {name} | {cr/1e3:.1f} | {100*cr/tot:.1f}% | {w/1e3:.1f} | {rn/1e3:.1f} | {busy/1e3:.1f} | "
                         f"{(busy-rn)/1e3:.1f} | {cnt:.1f} |\n")
                allrows.setdefault(dev, []).append((name, cr, w, rn, busy, cnt))
    with open(prefix + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["device", "class", "chain_credit_us", "wait_us", "run_us", "busy_us", "on_chain_per_replay"])
        for dev, rows in allrows.items():
            for name, cr, wt, rn, busy, cnt in rows:
                w.writerow([dev, name, f"{cr/1e3:.2f}", f"{wt/1e3:.2f}", f"{rn/1e3:.2f}", f"{busy/1e3:.2f}", f"{cnt:.2f}"])
    print(open(prefix + ".md").read())


def validate(path, ref_json):
    ref = json.load(open(ref_json))["roles"]["target_verify_b1_k5"]["ranks"]
    db = sqlite3.connect(path)
    agree_num = agree_den = 0.0
    for rank, info in ref.items():
        dev = int(rank)
        by = load(db, dev)
        for L in info["launches"][1:]:
            c = L["correlation"]
            if c not in by:
                continue
            _, ch, _ = chain(by[c])
            ks = sorted(by[c], key=lambda k: (k["s"], k["e"]))
            mine = collections.Counter()
            for i, cr, _, _ in ch:
                mine[str(ks[i]["nid"])] += cr
            theirs = collections.Counter()
            for nid, name, cr in L["chain"]:
                theirs[str(nid)] += cr
            agree_num += sum(min(mine[k], theirs[k]) for k in theirs)
            agree_den += sum(theirs.values())
    print(f"VALIDATE run 27 target: credit overlap with the topology chain = {100*agree_num/agree_den:.1f}% "
          f"(share of the reference chain credit my chain puts on the same nodes)")


NKERN = None
if __name__ == "__main__":
    if "--nkern" in sys.argv:
        NKERN = int(sys.argv[sys.argv.index("--nkern") + 1]); del sys.argv[sys.argv.index("--nkern"):sys.argv.index("--nkern") + 2]
    if sys.argv[1] == "run":
        devs = [int(x) for x in sys.argv[sys.argv.index("--devices") + 1:]] if "--devices" in sys.argv else [0]
        run(sys.argv[2], sys.argv[3], devs)
    else:
        validate(sys.argv[2], sys.argv[3])
