"""Step-weighted indexer L_i tables (MODEL from aiperf ISL/OSL) and the run 24
per-layer index-logits fit used to re-score per-row K reads. CPU only."""
import json
import sqlite3
import statistics as st
import sys
from pathlib import Path

R24 = Path("/data/tmp/run24/pull/out/out")
SQL = Path("/data/tmp/si-attn-scratch/r26li/sbdn.sqlite")
LAYERS = (2, 8, 14, 20, 24, 28, 32, 36)
RATIO = {2: 2, 8: 2, 14: 2, 20: 1, 24: 1, 28: 1, 32: 1, 36: 1}
REC_B, OUT_B = 132, 24  # FP8 key + fp32 scale; six fp32 logits per entry
PEAK, ACH = 4.8e12, 4.04e12  # EXTERNAL H200 HBM3e peak; achievable used repo-wide


def wpct(pairs, q):
    pairs = sorted(pairs)
    tot = sum(w for _, w in pairs)
    acc = 0.0
    for v, w in pairs:
        acc += w
        if acc >= q * tot:
            return v
    return pairs[-1][0]


out = {}


def table(path):
    rows = [json.loads(x) for x in Path(path).open()]
    rows = [r for r in rows if r["metadata"].get("benchmark_phase") != "warmup"
            and "output_sequence_length" in r["metrics"]]
    pairs = []
    for r in rows:
        isl = r["metrics"]["input_sequence_length"]["value"]
        osl = r["metrics"]["output_sequence_length"]["value"]
        n = max(osl - 1, 0)
        k = 64
        for j in range(k):
            pairs.append((isl + (j + .5) * osl / k, n / k))
    tot = sum(w for _, w in pairs)
    mean = sum(v * w for v, w in pairs) / tot
    bands = {}
    for lo, hi in ((0, 64e3), (64e3, 128e3), (128e3, 192e3), (192e3, 256e3), (256e3, 1e9)):
        bands[f"{int(lo / 1e3)}-{int(hi / 1e3) if hi < 1e9 else 'inf'}K"] = round(
            sum(w for v, w in pairs if lo <= v < hi) / tot, 3)
    q = {f"p{int(x * 100)}": round(wpct(pairs, x)) for x in (.1, .25, .5, .75, .9)}
    return {"requests": len(rows), "token_L": {**q, "mean": round(mean)}, "bands": bands,
            "_pairs": pairs}


tabs = {"synthetic_run24_synbase": table(R24 / "synbase/profile_export.jsonl"),
        "real_run24_nxbase": table(R24 / "nxbase/profile_export.jsonl")}

# Run 24 per-layer logits durations (MEASURED, verify graph 3086, device 0).
db = sqlite3.connect(f"file:{SQL}?mode=ro", uri=True)
d = [r[0] / 1e3 for r in db.execute(
    "select e.end-e.start from CUPTI_ACTIVITY_KIND_KERNEL e join StringIds s "
    "on s.id=e.shortName where s.value='sm90_fp8_paged_mqa_logits' and "
    "e.deviceId=0 and e.graphId=3086 order by e.start")]
assert len(d) == 480
per = {LAYERS[p]: st.median(d[p::8]) for p in range(8)}
L24 = (349191 + 352065) / 2  # MODEL envelope mid, method validated on run 26
r2 = st.mean(per[x] for x in (2, 8, 14))
r1 = st.mean(per[x] for x in (20, 24, 28, 32, 36))
e2, e1 = L24 / 2, L24
slope = (r1 - r2) / (e1 - e2)  # us per key entry
icpt = r1 - slope * e1
floor1 = (REC_B + OUT_B) / ACH * 1e6  # us per entry, K read once
floor2 = (2 * REC_B + OUT_B) / ACH * 1e6
max_rep_peak = (slope * 1e-6 * PEAK - OUT_B) / REC_B
max_rep_ach = (slope * 1e-6 * ACH - OUT_B) / REC_B
fit = {"per_layer_median_us": {k: round(v, 2) for k, v in per.items()},
       "ratio2_mean_us": round(r2, 2), "ratio1_mean_us": round(r1, 2),
       "slope_us_per_1k_entries": round(slope * 1e3, 4),
       "intercept_us": round(icpt, 2),
       "step_sum_us": round(sum(per.values()), 1),
       "logical_TBs_1x": round((REC_B + OUT_B) / slope / 1e6, 3),
       "logical_TBs_6x": round((6 * REC_B + OUT_B) / slope / 1e6, 3),
       "max_K_reads_at_peak": round(max_rep_peak, 2),
       "max_K_reads_at_4.04": round(max_rep_ach, 2)}


def entries(L):
    return 3 * (L // 2) + 5 * L


def bound(L, fl):
    return (slope - fl) * entries(L)


fit["bound_us_at"] = {}
for name, L in (("run24_window", int(L24)), ("run26_p50", 336002)):
    fit["bound_us_at"][name] = {"L": L, "now_model_us": round(slope * entries(L) + 8 * icpt, 1),
                                "1x_bound": round(bound(L, floor1), 1),
                                "2x_bound": round(bound(L, floor2), 1)}
for name, t in tabs.items():
    pairs = t.pop("_pairs")
    tot = sum(w for _, w in pairs)
    m1 = sum(bound(int(v), floor1) * w for v, w in pairs) / tot
    m2 = sum(bound(int(v), floor2) * w for v, w in pairs) / tot
    now = sum((slope * entries(int(v)) + 8 * icpt) * w for v, w in pairs) / tot
    t["logits_now_model_us_mean"] = round(now, 1)
    t["1x_bound_us_mean"] = round(m1, 1)
    t["2x_bound_us_mean"] = round(m2, 1)
    t["1x_bound_us_p90L"] = round(bound(t["token_L"]["p90"], floor1), 1)
    t["per_layer_entries"] = {
        "2/8/14 (ratio 2)": {k: v // 2 for k, v in t["token_L"].items()},
        "20/24/28/32/36 (ratio 1)": t["token_L"]}
out["trace_tables_MODEL"] = tabs
out["logits_fit"] = fit
json.dump(out, sys.stdout, indent=1)
