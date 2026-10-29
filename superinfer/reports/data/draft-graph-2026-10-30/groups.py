# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Group the DSpark draft graph's node sequence (6c, graph131) into parts.

Node ranges are read off sequence.graph131.6c.txt: 0-18 the draft KV-insert
prologue, 19-77 the three draft layers, 78-85 the hc head and draft head,
86-130 the five Markov positions.

Usage: groups.py sequence.graph131.6c.txt
"""

import sys
from collections import defaultdict

import regex as re


def part(i: int, name: str) -> str:
    if i <= 18:
        return "A prologue: draft KV insert (3 humming, norm/rope/insert, mapping)"
    if i <= 77:
        if "back_half" in name:
            return "B attention back_half_kernel x3"
        if re.search(r"oneshotAllreduce|mhc_|hc_prenorm|^elementwise_kernel", name):
            return "C boundaries: 7 one-shot AR + mHC"
        if name == "humming":
            return "D MoE humming GEMMs (4 per layer)"
        return "E MoE glue (gate, topk, align, act, sort, process, mul_sum, add)"
    if i <= 85:
        return "F hc head + draft head GEMV + AllGather"
    if name.startswith("nvjet"):
        return "G Markov head GEMV x5"
    return "H Markov glue x5 (gumbel, reduce, scatter, memset, indexSelect, memcpy)"


def main() -> None:
    total: dict[str, float] = defaultdict(float)
    for line in open(sys.argv[1]).readlines()[1:]:
        i, us, name = line.split(maxsplit=2)
        total[part(int(i), name.strip())] += float(us)
    for name in sorted(total):
        print(f"{total[name]:7.1f}  {name}")
    print(f"{sum(total.values()):7.1f}  kernel busy per launch")


if __name__ == "__main__":
    main()
