"""CPU exactness check of the (a) merge (python -I -B merge_check.py > merge_check.txt).

Reference = today's decode top-k under a total order: score descending, then position
ascending (the key of vLLM's StableTopKFromGatheredCandidatesKernel). Shards: 64-key pages
interleaved over 4 ranks. Each rank selects its local top-512 under the same order; the
merge selects the top-512 of the 4x512 union under the same order. Includes rows with heavy
ties, -inf masked positions (C1i candidate mask), lengths < 512 per shard, and a block-level
merge (max over 8 positions, newest block pinned to +inf, top 2048 blocks) for layer 20.
"""
import random

def topk_total(scores, idx, k):
    order = sorted(range(len(idx)), key=lambda i: (-scores[i], idx[i]))[:k]
    return [idx[i] for i in order]

def shard_merge(row, k, ranks=4, page=64, tie_rule='total'):
    n = len(row); cand = []
    for r in range(ranks):
        pos = [j for j in range(n) if (j // page) % ranks == r]
        s = [row[j] for j in pos]
        if tie_rule == 'total':
            loc = topk_total(s, pos, k)
        else:  # a local kernel that breaks ties toward the highest position
            loc = [pos[i] for i in sorted(range(len(pos)), key=lambda i: (-s[i], -pos[i]))[:k]]
        cand += loc
    return topk_total([row[j] for j in cand], cand, k)

rng = random.Random(0)
cases = []
for L in (300, 2000, 9000, 40000):
    x = [rng.gauss(0, 1) for _ in range(L)]
    cases.append(('random', L, x))
    cases.append(('ties', L, [float(rng.randrange(6)) for _ in range(L)]))  # six values: ties everywhere
    cases.append(('masked', L, [v if rng.random() >= 0.7 else float('-inf') for v in x]))
ok = 0
for name, L, x in cases:
    row = x; ref = topk_total(row, list(range(L)), 512)
    got = shard_merge(row, 512)
    same = got == ref
    ok += same
    alt = shard_merge(row, 512, tie_rule='other')
    alt_set = set(alt) == set(ref)
    alt_scores = sorted(row[j] for j in alt) == sorted(row[j] for j in ref)
    print(f'{name:6s} L={L:6d}: merged == reference {same}; local tie rule differs -> same set {alt_set}, same score multiset {alt_scores}')
# Layer 20 block level: block score = max of 8 positions, newest block +inf, top 2048 blocks.
for L in (20000, 80000):
    for name, x in (('random', [rng.gauss(0, 1) for _ in range(L)]), ('ties', [float(rng.randrange(4)) for _ in range(L)])):
        nb = (L + 7) // 8
        bs = [max(x[8 * b: 8 * b + 8]) for b in range(nb)]; bs[-1] = float('inf')
        ref = topk_total(bs, list(range(nb)), 2048)
        got = shard_merge(bs, 2048, page=8)  # 64-key pages = 8 blocks per page
        ok += got == ref; cases.append(None)
        print(f'block {name:6s} L={L}: merged == reference {got == ref}')
print(f'MERGE-CHECK {"PASS" if ok == len(cases) else "FAIL"} {ok}/{len(cases)}')
