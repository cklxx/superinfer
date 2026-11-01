"""Grade run 29a slices against CLAIMS records 4 and 5."""
import re
import numpy as np
P = '/data/tmp/run29a/pull/out/out/'
txt = open(P + 'slice-attn-stages/main.log').read()
for m in re.finditer(r'MEASURED (ratio \d ctx \d+): mla.*?p10/p50/p90 [\d.]+/([\d.]+)/', txt):
    print(m.group(1), 'unmarked p50', m.group(2))
for m in re.finditer(r'MEASURED (ratio \d ctx \d+) stages.*?front ([\d.]+).*?MLA ([\d.]+).*?span ([\d.]+)', txt):
    lab, f, mla, s = m.group(1), *map(float, m.groups()[1:])
    print(lab, 'front %.1f%%' % (100 * f / s), 'MLA %.1f%%' % (100 * mla / s), 'span', s)
lg = open(P + 'slice-index-logits/main.log').read()
for lay in ('ratio 2', 'ratio 1'):
    pts = [(int(L), float(lo), float(tk)) for L, lo, tk in re.findall(
        lay + r' \(\d+ keys a page\) L=(\d+): logits p10/p50/p90 [\d.]+/([\d.]+)/[\d.]+ \| top-k p10/p50/p90 [\d.]+/([\d.]+)', lg)]
    for lo_L, hi_L in ((8192, 400000), (32768, 400000), (32768, 340000)):
        sel = [p for p in pts if lo_L <= p[0] <= hi_L]
        x = np.array([p[0] for p in sel]) / 1e3
        y = np.array([p[1] for p in sel])
        b, a = np.polyfit(x, y, 1)
        r = y - (a + b * x)
        r2 = 1 - (r ** 2).sum() / ((y - y.mean()) ** 2).sum()
        print(lay, lo_L, hi_L, 'logits a %.2f b %.4f R2 %.4f max|res| %.2f' % (a, b, r2, abs(r).max()))
    print(lay, 'top-k p50', [p[2] for p in pts])
