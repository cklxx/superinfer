"""Length-phase window (turns 94-101) per indexer layer from the final len/ files."""
import json
import statistics as st
import sys
from pathlib import Path

P = Path("/data/tmp/run26/pull/out/out/shared-probes/length/len")
LAYERS = (2, 8, 14, 20, 24, 28, 32, 36)
PIDS = (5513, 5514, 5515, 5516)


def six(layer, pid):
    f = P / f"len_language_model.model.layers.{layer}.attn.indexer_{pid}.tsv"
    rows = []
    for line in f.read_text().splitlines():
        s, n, v = line.split("\t")
        if int(n) == 6:
            rows.append([int(x) for x in v.split(",")][:6])
    return rows


ref = six(20, PIDS[0])
seq20 = [max(v) for v in ref]
# Length phase = second occurrence of turn 94 (first L 334638) up to the
# third occurrence (boundary phase).
starts = [i for i in range(1, len(seq20))
          if abs(seq20[i] - seq20[i - 1]) > 8 and 334630 <= seq20[i] <= 334645]
assert len(starts) == 3, starts
lo, hi = starts[1], starts[2]
out = {"layer20_positions": [lo, hi]}
for layer in LAYERS:
    per = [six(layer, p) for p in PIDS]
    agree = all(x == per[0] for x in per[1:])
    rows = per[0]
    off = len(rows) - len(ref)
    w = rows[lo + off:hi + off]
    mx = [max(v) for v in w]
    r = 2 if layer < 20 else 1
    chk = all(abs(a - b // r) <= 3 for a, b in zip(mx, seq20[lo:hi]))
    q = lambda p: sorted(mx)[int(p * (len(mx) - 1))]
    out[layer] = {"ratio": r, "pids_agree": agree, "aligned_to_layer20": chk,
                  "steps": len(mx), "min": min(mx), "p10": q(.1), "p50": q(.5),
                  "p90": q(.9), "max": max(mx), "mean": round(st.mean(mx)),
                  "row_spread_med": st.median(max(v) - min(v) for v in w)}
aiperf = []
for phase in ("route", "length", "boundary"):
    f = P.parent.parent / phase / "aiperf_artifacts/profile_export.jsonl"
    for line in f.open():
        m = json.loads(line)["metrics"]
        if m.get("output_sequence_length", {}).get("value", 0) > 1:
            aiperf.append((phase, m["input_sequence_length"]["value"],
                           m["output_sequence_length"]["value"]))
segs, cur = [], [0]
for i in range(1, len(seq20)):
    if abs(seq20[i] - seq20[i - 1]) > 8:
        segs.append(cur)
        cur = []
    cur.append(i)
segs.append(cur)
phase_of = lambda i: "route" if i < starts[1] else "length" if i < starts[2] else "boundary"
val = []
for s in segs:
    if len(s) < 3:
        continue
    first, last = seq20[s[0]], seq20[s[-1]]
    m = [(isl, osl) for ph, isl, osl in aiperf
         if ph == phase_of(s[0]) and 0 <= first - isl <= 16]
    contiguous = all(ref[i] == list(range(seq20[i] - 5, seq20[i] + 1)) for i in s)
    val.append({"phase": phase_of(s[0]), "steps": len(s), "first_L": first,
                "matches": len(m), "first_minus_isl": first - m[0][0] if m else None,
                "last_minus_isl_osl": last - sum(m[0]) if m else None,
                "rows_contiguous": contiguous})
out["validation_layer20"] = val
json.dump(out, sys.stdout, indent=1)
