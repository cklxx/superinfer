import sys, glob, numpy as np, statistics as st
G, ROW = 132, 512
for arm in ("A1", "A1-probe", "A1-noS", "A1-static"):
    late, delay, span = [], [], []
    for f in sorted(glob.glob(f"{sys.argv[1]}/p0-r*-{arm}.npz")):
        pipe = np.load(f)["pipe"]
        for layer in range(1, 40):
            head = pipe[layer, :G*ROW].reshape(G, 128, 4)[:, 0, :]
            s = (head[:, 0] - head[:, 0].min()) / 1e3
            late.append(int((s > 1.0).sum()))
            delay.append(float(s.max()))
            span.append(float((head[:, 1].max() - head[:, 0].min()) / 1e3))
    print(f"{arm:9s} late CTAs/layer median {st.median(late)} (max {max(late)}), start spread median {st.median(delay):.2f} us, span median {st.median(span):.1f} us")
