# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""osl_quartiles.py EXPORT.jsonl...: median per-user tok/s by output-length
quartile over aiperf's profiling-phase requests."""

import json
import sys
from statistics import median

for path in sys.argv[1:]:
    rows = []
    for line in open(path):
        r = json.loads(line)
        if r.get("metadata", {}).get("benchmark_phase") != "profiling":
            continue
        m = r.get("metrics", {})
        tps, osl = (
            m[k]["value"] if isinstance(m.get(k), dict) else m.get(k)
            for k in ("output_token_throughput_per_user", "output_sequence_length")
        )
        if tps and osl:
            rows.append((osl, tps))
    rows.sort()
    q = len(rows) // 4
    parts = [rows[:q], rows[q : 2 * q], rows[2 * q : 3 * q], rows[3 * q :]]
    print(
        f"{path} n {len(rows)}: tok/s p50 {median(t for _, t in rows):.1f}; "
        "by OSL quartile: "
        + "; ".join(f"{p[0][0]}-{p[-1][0]}: {median(t for _, t in p):.1f}" for p in parts)
    )
