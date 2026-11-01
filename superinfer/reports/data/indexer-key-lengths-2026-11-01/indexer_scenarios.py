"""Indexer row byte scenarios with dense vLLM consumers (MODEL)."""
T = 1324.791  # MEASURED run 24 indexer block, us/verify (si-moe)
W = 390530048
KV = 8 * ((128 + 6 - 1) * 584 + 6 * 512 * 584)


def inv(L, dense, reps=1):
    keys = 3 * (L // 2) + (5 * L if dense else L + 4 * min(L, 16384))
    b = W + keys * 132 * reps + KV + 24 * keys
    return keys, b, b / 4.04e6, T - b / 4.04e6


for name, L, dense, reps in (("lo cand-only unique (si-moe)", 349191, False, 1),
                             ("hi cand-only 6x (si-moe)", 352065, False, 6),
                             ("dense unique lo", 349191, True, 1),
                             ("dense unique hi", 352065, True, 1),
                             ("dense 3.24x hi", 352065, True, 3.24)):
    k, b, f, s = inv(L, dense, reps)
    print(f"{name:30s} keys {k:9d} MB {b / 1e6:9.3f} floor {f:8.3f} slack {s:9.3f} "
          f"BW {b / T / 1e6:.3f}")
