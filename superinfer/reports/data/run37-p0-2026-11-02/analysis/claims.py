import sys, glob, numpy as np, statistics as st
G, ROW = 132, 512
arm = sys.argv[2]
cls = {}
gaps = []
for f in sorted(glob.glob(f"{sys.argv[1]}/p0-r*-{arm}.npz")):
    pipe = np.load(f)["pipe"]
    for layer in range(1, 40):
        rows = pipe[layer, :G*ROW].reshape(G, 128, 4)
        n = rows[:, 0, 3]
        for c in range(G):
            prev_end = None
            for r in range(int(n[c])):
                desc, t0, t1, wait = (int(v) for v in rows[c, 1 + r])
                kind, b = desc >> 56, desc & 0xFFFFF
                key = "W13" if kind == 0 else f"W2x{b}"
                cls.setdefault(key, []).append((t1 - t0) / 1e3)
                if prev_end is not None:
                    gaps.append((t0 - prev_end) / 1e3)
                prev_end = t1
gpw = {"W13": 5.0, "W2x2": 4.5, "W2x1": 2.25}
for k, v in sorted(cls.items()):
    print(f"{k:5s} n={len(v):6d} consume median {st.median(v):.3f} us p10 {np.percentile(v,10):.3f} p90 {np.percentile(v,90):.3f}  K groups/warp {gpw.get(k)}")
print(f"between claims (end -> next consume start, i.e. full-barrier wait): median {st.median(gaps):.3f} p90 {np.percentile(gaps,90):.3f} us")
pts = [(gpw[k], st.median(v)) for k, v in cls.items()]
A = np.array([[1, g] for g, _ in pts]); b = np.array([m for _, m in pts])
print("fit on class medians: fixed + slope*groups/warp =", np.linalg.lstsq(A, b, rcond=None)[0])
