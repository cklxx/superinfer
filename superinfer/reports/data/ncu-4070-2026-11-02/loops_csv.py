# SPDX-License-Identifier: Apache-2.0
"""Inner HMMA loops in an NCU SASS export: size, instruction mix, trip count."""
import csv, re, sys, collections
rows = list(csv.reader(open(sys.argv[1])))
s = next(i for i, r in enumerate(rows) if r and r[0] == "Address")
h = rows[s]; data = [dict(zip(h, r)) for r in rows[s+1:] if r and r[0].startswith("0x")]
addr = [int(r["Address"], 16) for r in data]; ops = [r["Source"].strip() for r in data]
idx = {a: i for i, a in enumerate(addr)}
for i, op in enumerate(ops):
    m = re.search(r"\bBRA\b.*?(0x[0-9a-f]+)", op)
    if m and (t := int(m.group(1), 16)) < addr[i] and t in idx:
        body = ops[idx[t]:i+1]
        if any("HMMA" in b for b in body) and len(body) <= 400:
            mix = collections.Counter(re.sub(r"^@!?U?P\w+\s+", "", b).split()[0].split(".")[0] for b in body)
            execd = int(data[idx[t]]["Instructions Executed"])
            print(len(body), "instr,", mix["HMMA"], "HMMA,", mix["LDS"], "LDS, executed", execd, dict(mix.most_common(8)))
