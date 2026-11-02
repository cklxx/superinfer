# SPDX-License-Identifier: Apache-2.0
"""Top instructions by excessive shared wavefronts (bank conflicts) in an NCU SASS export."""
import csv, sys
rows = list(csv.reader(open(sys.argv[1])))
s = next(i for i, r in enumerate(rows) if r and r[0] == "Address")
h = rows[s]; data = [dict(zip(h, r)) for r in rows[s+1:] if r and r[0].startswith("0x")]
base = int(data[0]["Address"], 16)
def f(r, k):
    try: return float(r[k] or 0)
    except ValueError: return 0.0
tot = sum(f(r, "L1 Wavefronts Shared Excessive") for r in data) or 1
for r in sorted(data, key=lambda r: -f(r, "L1 Wavefronts Shared Excessive"))[:5]:
    print(f"{int(r['Address'],16)-base:#06x} {r['Source'].strip()[:48]:48s} excess wavefronts {f(r,'L1 Wavefronts Shared Excessive'):.0f} ({f(r,'L1 Wavefronts Shared Excessive')/tot:.0%}), ideal {f(r,'L1 Wavefronts Shared Ideal'):.0f}, executed {f(r,'Instructions Executed'):.0f}")
