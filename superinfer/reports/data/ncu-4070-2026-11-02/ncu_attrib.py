# SPDX-License-Identifier: Apache-2.0
"""Attribute NCU per-instruction stall samples to source regions.

    python ncu_attrib.py SASS.csv CUBIN FUNCTION REGIONS.json

SASS.csv: `ncu --import R --kernel-name K --page source --csv --print-source sass`.
CUBIN: the profiled -lineinfo build (`cuobjdump -xelf all ext.so`). FUNCTION:
the mangled kernel. REGIONS.json: [[name, file suffix, first line, last line],
...]. Each instruction's `nvdisasm -gi` inline chain is walked innermost to
outermost, and the first chain entry inside a region names the instruction, so
inlined helpers count at their call site. Prints instructions executed and
stall samples by reason, per region.
"""

import csv
import json
import re
import subprocess
import sys
from collections import defaultdict

LINE = re.compile(r'//## File "([^"]+)", line (\d+)((?: inlined at "[^"]+", line \d+)*)')
CALL = re.compile(r'inlined at "([^"]+)", line (\d+)')
INSN = re.compile(r"/\*([0-9a-f]{4,})\*/\s+[^;]")
TOP = 15


def chains(cubin, function):
    text = subprocess.run(["nvdisasm", "-gi", "-c", cubin],
                          check=True, capture_output=True, text=True).stdout
    marker = f"//--------------------- .text.{function} "
    text = text[text.index(marker):]
    text = text[:text.find("//--------------------- .text.", len(marker))]
    # One "//## File" line per inline link, innermost first, before the
    # instructions they cover.
    out, chain, fresh = {}, [], True
    for line in text.splitlines():
        m = LINE.search(line)
        if m:
            if fresh:
                chain = []
            chain.append((m.group(1), int(m.group(2))))
            chain += [(f, int(n)) for f, n in CALL.findall(m.group(3))]
            fresh = False
            continue
        m = INSN.search(line)
        if m:
            out[int(m.group(1), 16)] = chain
            fresh = True
    return out


def region_of(chain, regions):
    for path, line in chain:
        for name, suffix, lo, hi in regions:
            if path.endswith(suffix) and lo <= line <= hi:
                return name
    return "unattributed"


def main():
    sass_csv, cubin, function, spec = sys.argv[1:5]
    regions = json.load(open(spec))
    by_offset = chains(cubin, function)
    rows = list(csv.reader(open(sass_csv)))
    start = next(i for i, r in enumerate(rows) if r and r[0] == "Address")
    head = rows[start]
    data = [dict(zip(head, r)) for r in rows[start + 1:] if r and r[0].startswith("0x")]
    base = int(data[0]["Address"], 16)
    stall_cols = [c for c in head if c.startswith("stall_") and "Not Issued" not in c]
    inst = defaultdict(float)
    stalls = defaultdict(lambda: defaultdict(float))
    missing = 0
    for r in data:
        off = int(r["Address"], 16) - base
        if off not in by_offset:
            missing += 1
        name = region_of(by_offset.get(off, []), regions)
        inst[name] += float(r["Instructions Executed"] or 0)
        for c in stall_cols:
            stalls[name][c[6:]] += float(r[c] or 0)
    total = sum(sum(v.values()) for v in stalls.values()) or 1
    total_inst = sum(inst.values()) or 1
    print(f"| Region | Instructions | Stall samples | Top reasons (share of the region's samples) |")
    print("| --- | ---: | ---: | --- |")
    for name in sorted(stalls, key=lambda n: -sum(stalls[n].values())):
        s = stalls[name]
        n = sum(s.values())
        top = ", ".join(f"{k} {v / n:.0%}" for k, v in sorted(s.items(), key=lambda kv: -kv[1])[:5] if n and v / n >= 0.03)
        print(f"| {name} | {inst[name] / total_inst:.1%} | {n / total:.1%} | {top} |")
    print(f"\n{len(data)} instructions, {missing} without a line chain; {int(total)} stall samples.")
    top = sorted(data, key=lambda r: -float(r["Warp Stall Sampling (All Samples)"] or 0))[:TOP]
    print(f"\nTop {TOP} stalled instructions:\n")
    print("| Offset | Region | Line (innermost) | SASS | Share | Reasons |")
    print("| --- | --- | --- | --- | ---: | --- |")
    for r in top:
        off = int(r["Address"], 16) - base
        chain = by_offset.get(off, [])
        n = float(r["Warp Stall Sampling (All Samples)"] or 0)
        why = ", ".join(f"{c[6:]} {float(r[c]) / n:.0%}" for c in sorted(stall_cols, key=lambda c: -float(r[c] or 0))[:2] if n and float(r[c] or 0))
        where = f"{chain[0][0].rsplit('/', 1)[-1]}:{chain[0][1]}" if chain else "?"
        print(f"| {off:#06x} | {region_of(chain, regions)} | {where} | `{r['Source'].strip()}` | {n / total:.1%} | {why} |")


if __name__ == "__main__":
    main()
