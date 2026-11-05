# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Recompute the run 51/52 synthetic-gate numbers from the aiperf records.

Usage: python results.py  (from this directory). p50/avg are medians/means of
per-request output_token_throughput_per_user, chunk gap is the median of all
inter-chunk latencies, AL comes from the server's spec-decode counters, and
the pair matches profiling requests by start order (main vs stack, run 52).
"""

import gzip
import json
import re
import statistics as st
from pathlib import Path

HERE = Path(__file__).parent
ARMS = {
    "run51 main (msyn)": HERE / "../b-base-run51/gemm3/laneA/msyn/x1",
    "run52 main (msyn, manual)": HERE / "gemm2m/msyn/x1",
    "run52 stack (ssyn, manual)": HERE / "gemm2m/ssyn/x1",
}


def records(x1):
    with gzip.open(x1 / "profile_export.jsonl.gz", "rt") as f:
        rows = [json.loads(line) for line in f]
    rows = [r for r in rows if r["metadata"].get("benchmark_phase") != "warmup"]
    return sorted(rows, key=lambda r: r["metadata"]["request_start_ns"])


def value(r, key):
    m = r["metrics"].get(key)
    return None if m is None else m["value"]


def acceptance(x1):
    def counters(name):
        out = {}
        pat = r"(vllm:spec_decode_num_(?:accepted_tokens|drafts))(?:_total)?(\{[^}]*\})? (\S+)$"
        for line in (x1 / name).read_text().splitlines():
            m = re.match(pat, line.strip())
            if m and "position" not in (m.group(2) or ""):
                out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(3))
        return out

    a, b = counters("metrics-before.txt"), counters("metrics-after.txt")
    acc = "vllm:spec_decode_num_accepted_tokens"
    drafts = "vllm:spec_decode_num_drafts"
    return 1 + (b[acc] - a.get(acc, 0)) / (b[drafts] - a.get(drafts, 0))


for name, x1 in ARMS.items():
    rows = records(x1)
    tps = [v for r in rows if (v := value(r, "output_token_throughput_per_user"))]
    gaps = [g for r in rows for g in (value(r, "inter_chunk_latency") or [])]
    print(f"{name}: n {len(tps)} p50 {st.median(tps):.1f} avg {st.mean(tps):.1f} "
          f"chunk-gap p50 {st.median(gaps):.3f} ms AL {acceptance(x1):.3f}")

off, on = records(ARMS["run52 main (msyn, manual)"]), records(ARMS["run52 stack (ssyn, manual)"])
pairs = []
for a, b in zip(off, on):
    ka = (a["metadata"]["source_trace_id"], a["metadata"]["turn_index"])
    kb = (b["metadata"]["source_trace_id"], b["metadata"]["turn_index"])
    assert ka == kb, (ka, kb)
    va, vb = value(a, "output_token_throughput_per_user"), value(b, "output_token_throughput_per_user")
    if va and vb:
        pairs.append((va, vb, value(a, "time_to_first_token"), value(b, "time_to_first_token")))
p_off, p_on = [p[0] for p in pairs], [p[1] for p in pairs]
ratio = st.median(b / a for a, b, _, _ in pairs)
dttft = st.median(d - c for _, _, c, d in pairs if c is not None and d is not None)
print(f"paired run52 stack vs main: {len(pairs)} pairs, p50 {st.median(p_off):.2f} -> "
      f"{st.median(p_on):.2f} ({(st.median(p_on) / st.median(p_off) - 1) * 100:+.2f}%), "
      f"per-request ratio median {ratio:.4f}, stack faster on "
      f"{sum(b > a for a, b, _, _ in pairs)}/{len(pairs)}, TTFT median delta {dttft:+.0f} ms")
