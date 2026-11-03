import json, math, sys
G = "/data/tmp/run44/pull/out/out/gemm"
R40 = "/data/tmp/run40-results/out/out/rv/gates"
def L(p):
    return json.load(open(p))
def cmp(name, x, y):
    assert x["labels"] == y["labels"], f"{name}: different questions"
    a, b = x["correct"], y["correct"]
    net = sum(b) - sum(a); fl = sum(i != j for i, j in zip(a, b))
    b2 = 2 * math.sqrt(fl)
    print(f"{name}: n={len(a)} {x['label']}={x['accuracy']:.4f} {y['label']}={y['accuracy']:.4f} "
          f"invalid {x['invalid']}/{y['invalid']} net={net:+d} flips={fl} 2sqrt(flips)={b2:.1f} {'within' if abs(net) <= b2 else 'OUTSIDE'}")
    return a, b
a2 = L(f"{G}/a2-acc/gates/gsm8k-a2.json"); a40 = L(f"{R40}/gsm8k.json")
b = L(f"{G}/b-nsys/gates/gsm8k-b.json"); bc9 = L(f"{G}/b-nsys/gates/gsm8k-b-c9.json"); bt = L(f"{G}/b-nsys/gates/gsm8k-b-t06.json")
cmp("gsm8k A'(r44) vs A(r40)  [off-vs-off floor]", a40, a2)
for y in (b, bc9, bt):
    cmp(f"gsm8k A(r40) vs {y['label']}", a40, y)
    cmp(f"gsm8k A'(r44) vs {y['label']}", a2, y)
cmp("gsm8k b c8 vs b c9", b, bc9)
lb = L(f"{G}/b-nsys/gates/longctx-b.json"); l40 = L(f"{R40}/longctx.json")
cmp("longctx A(r40) vs B", l40, lb)
for t, x in (("gsm8k", b), ("longctx", lb)):
    pass
# per-length longctx detail
import collections
for lab, d in (("A r40", l40), ("B r44", lb)):
    c = collections.Counter(); n = collections.Counter()
    for k, ok in zip(d["labels"], d["correct"]):
        pass
print("mutant: drop 5% of B's correct (gsm8k c8):", math.ceil(0.05 * 250))
