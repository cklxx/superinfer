import sys, numpy as np
d = np.load(sys.argv[1])
pipe, probe = d["pipe"], d["probe"]
G, ROW = 132, 512
for layer in (0, 1, 20, 39):
    head = pipe[layer, :G*ROW].reshape(G, 128, 4)[:, 0, :]
    t0 = head[:, 0].min()
    pr = probe[layer].reshape(-1, 4)
    print(f"layer {layer}: our CTAs start {(head[:,0]-t0).min()/1e3:.2f}..{(head[:,0]-t0).max()/1e3:.2f} end {(head[:,1]-t0).min()/1e3:.1f}..{(head[:,1]-t0).max()/1e3:.1f} us; smids {len(set(head[:,2]))}")
    for p in pr:
        same = head[head[:, 2] == p[2]]
        rel = [((s - t0)/1e3, (e - t0)/1e3) for s, e, *_ in same]
        print(f"   probe sm {p[2]} {(p[0]-t0)/1e3:8.2f} -> {(p[1]-t0)/1e3:8.2f} us; ours on sm: {[(round(a,2),round(b,2)) for a,b in rel]}")
