# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode-step context of an aiperf run: request ISL weighted by output tokens.

Usage: context.py profile_export.jsonl
"""

import json
import sys


def main() -> None:
    rows = []
    for line in open(sys.argv[1]):
        m = json.loads(line).get("metrics", {})
        if "input_sequence_length" in m and "output_sequence_length" in m:
            rows.append(
                (m["input_sequence_length"]["value"], m["output_sequence_length"]["value"])
            )
    rows.sort()
    total = sum(o for _, o in rows)

    def quantile(q: float) -> int:
        acc = 0
        for isl, osl in rows:
            acc += osl
            if acc >= q * total:
                return isl
        return rows[-1][0]

    mean = sum(i * o for i, o in rows) / total
    print(
        f"{len(rows)} requests, output-token-weighted ISL p25 {quantile(0.25)} "
        f"p50 {quantile(0.5)} p75 {quantile(0.75)} mean {mean:.0f}"
    )


if __name__ == "__main__":
    main()
