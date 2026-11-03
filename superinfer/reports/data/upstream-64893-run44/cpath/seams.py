"""Per-seam DenseFp8Gemm timing on B's target-verify replays (run 44, device 0..3)."""
import collections, sqlite3, statistics, sys
sys.path.insert(0, ".")
import cpath_ts as C
SEAMS = {(112, 8): ("wqa_wkv", 1792, 5120), (128, 4): ("wq_b", 8192, 1280),
         (128, 8): ("wo_a", 2048, 4096), (160, 8): ("wo_b", 5120, 2048)}
BEST = 4.04e12  # B/s, best demonstrated H200 stream (run 24), per the coordinator
db = sqlite3.connect("b.sqlite")
for dev in (0, 1, 2, 3):
    by = C.load(db, dev)
    nk, corrs = C.replays(by)
    st = collections.defaultdict(lambda: collections.defaultdict(list))
    for c in corrs:
        ks, ch, span = C.chain(by[c])
        on = {i: cr for i, cr, _, _ in ch}
        prev = {}
        for i, k in enumerate(ks):
            p = prev.get(k["sid"]); prev[k["sid"]] = i
            if "DenseFp8Gemm" not in k["short"] + k["dem"]:
                continue
            key = (k["grid"], k["cl"])
            if key not in SEAMS:
                continue
            d = st[key]
            d["dur"].append(k["e"] - k["s"])
            if p is not None:
                pe = ks[p]["e"]
                d["early"].append(pe - k["s"])        # resident before its stream predecessor ended
                d["post"].append(k["e"] - max(pe, k["s"]))  # time after the predecessor ended
                d["pred"].append(ks[p]["short"][:28])
            d["chain"].append(on.get(i, 0))
    n = len(corrs)
    print(f"device {dev}: {n} replays")
    print("seam | N x K | MB fp8 | launches | dur med us | early start med us | post-pred med us | "
          "chain us/replay | on-chain launches | TB/s on post-pred | floor us @4.04 | gap us/step on chain | stream pred (most common)")
    for key, (name, N, K) in SEAMS.items():
        d = st[key]
        mb = N * K / 1e6
        post = statistics.median(d["post"]) / 1e3
        floor = N * K / BEST * 1e6
        chain = sum(d["chain"]) / n / 1e3
        onl = sum(1 for x in d["chain"] if x) / n
        gap = max(0.0, chain - floor * onl)
        pred = collections.Counter(d["pred"]).most_common(1)[0][0]
        print(f"{name} | {N}x{K} | {mb:.2f} | {len(d['dur'])/n:.1f} | {statistics.median(d['dur'])/1e3:.2f} | "
              f"{statistics.median(d['early'])/1e3:.2f} | {post:.2f} | {chain:.1f} | {onl:.1f} | {mb/1e6/(post/1e6)/1e6*1e-6*1e6:.2f} | "
              f"{floor:.2f} | {gap:.1f} | {pred}")
