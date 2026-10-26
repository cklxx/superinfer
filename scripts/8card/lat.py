"""The (N, TP, EP) search of docs/reports/8card-design.md section 2: per-card bytes against 0.85 x 141 GB, bytes read
per token, collective counts, and T = B / (0.6 x 4.8 TB/s) + n * alpha at alpha 3 and 10 us. The byte constants come
from mem.py over tensors.tsv. Seeded, so it reproduces: python3 scripts/8card/lat.py
"""
import random, math
random.seed(0)
MB=1e6; GB=1e9
E,K,L=384,6,40
EXP=18_800_640            # bytes per routed expert per layer, packed (tensors.tsv)
ATT_HEAD=4.70e9/L          # per-head attention bytes per layer (wq_b, wo_a, wo_b, sink)
ATT_SH=0.45e9/L            # shared KV path per layer (wq_a, wkv, compressor, indexer, norms)
ROUTER=0.16e9/L; HC=0.16e9/L; SHARED=1.42e9/L
KV_READ=(128+512)*528      # per sparse layer, rows the split reads (window + top-k), full on every TP card
HEAD=1.32e9; ENG_PROJ=0.32e9; ENG_TAB=202.76e9; EMB=1.32e9
ROUTED=288.78e9; MTP=7.93e9
BUDGET=0.85*141e9; RESERVE=2e9
def emax(N, T=100000):
    sizes=[E//N+(1 if i<E%N else 0) for i in range(N)]; owner=[]
    for c,s in enumerate(sizes): owner+= [c]*s
    tot=0
    for _ in range(T):
        cnt=[0]*N
        for e in random.sample(range(E),K): cnt[owner[e]]+=1
        tot+=max(cnt)
    return tot/T, max(sizes)
rows=[]
for N in range(1,9):
    em,maxexp=emax(N) if N>1 else (6.0,384)
    for t in (1,2,4,8):
        if t>N: continue
        mem=(4.70e9/t + 0.45e9 + 0.16e9*2 + EMB + HEAD/N + 1.42e9/N + maxexp*L*EXP + ENG_TAB/N + ENG_PROJ)
        feas = mem + RESERVE <= BUDGET
        byt = L*(ATT_HEAD/t + ATT_SH + ROUTER + HC + KV_READ + em*EXP + SHARED/N) + ENG_PROJ + HEAD/N
        nAR = L*((1 if t>1 else 0) + (1 if N>1 else 0)) + (1 if N>1 else 0)   # attn AR, MoE AR, head argmax AR
        ngather = 2 if N>1 else 0                                              # engram row gathers
        rows.append((N,t,N,mem,feas,byt,nAR,ngather,em))
print("N t e mem_GB feas bytes_GB nAR ngat Emax  T(ms) eta=0.6 a=3us | a=10us")
for N,t,e,mem,feas,byt,nAR,ng,em in rows:
    bw=0.6*4.8e12
    T3=byt/bw*1e3+(nAR+ng)*3e-3; T10=byt/bw*1e3+(nAR+ng)*10e-3
    print(f"{N} {t} {e} {mem/GB:7.2f} {'Y' if feas else 'n'} {byt/GB:6.3f} {nAR:3d} {ng} {em:4.2f} {T3:6.3f} | {T10:6.3f}")
