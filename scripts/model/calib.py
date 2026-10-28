"""CALIB: the step MODEL (r6sim.py --dump) beside a device profile of the same task graph (MPK_PROFILE=1).

    python scripts/model/calib.py MODEL.json PROFILE_DIR [--workers N] [--iters A:B] [--top N]

MODEL.json is r6sim.py --dump on PROFILE_DIR's own task_graph_rank0.json (calib.sh runs both), so every task has a
model price and, from the profile (mpk_profile.Profile: profile_rank0.bin, every task's START..END on its worker), a
measured exec. Tasks are grouped by r6sim's kind and part ("p<part> <kind>"), the same key on both sides. Prints, MODEL
first and MEASURED second on every line:
- `CALIB path`: r6sim's static step vs the median iteration's wall time and its critical path (exec + latency);
- `CALIB work/<W>`: the sum of every task's price / W vs the median over iterations of the sum of every task's exec / W;
- `CALIB kind <key> x<n>`: per task (the median of the kind's model prices vs the measured median and p90 over every
  task of the kind in every iteration), per iteration (the kind's sum), and on the path (the model's static path vs the median
  iteration's critical path: exec, queue blockers included, + hops / latency); kinds by measured time per iteration;
- the kinds the model prices 0 (tables/assumed-zero.tsv) with their measured time per iteration;
- `CALIB: PASS <n> kinds; <m> of the <p> priced ones off by more than 25% per task` or `CALIB: FAIL <why>`. PASS means the comparison ran:
  it does not mean the model agrees.
--iters A:B keeps the complete iterations [A, B) (a Python slice over them, after the first's warm-up), e.g. to drop a
DSpark launch's prefill passes; the default keeps every complete iteration.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from superinfer.mpk.adapters.mirage.event_audit import Rank  # noqa: E402
from superinfer.mpk.adapters.mirage.mpk_profile import Profile  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r6sim import norm  # noqa: E402


def parse(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model", type=Path, help="r6sim.py --dump of PROFILE_DIR's task graph")
    ap.add_argument("profile", type=Path, help="a dir with task_graph_rank0.json and profile_rank0.bin")
    ap.add_argument("--workers", type=int, help="worker CTAs (default: profile_rank0.json, else the model's)")
    ap.add_argument("--iters", default=":", help="A:B, the complete iterations kept (a slice)")
    ap.add_argument("--top", type=int, default=40, help="kind lines printed (0: all)")
    return ap.parse_args(argv)


def pct(xs: list[int], q: float) -> float:
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def main(argv: list[str] | None = None) -> int:
    a = parse(argv)
    try:
        m = json.loads(a.model.read_text())
        g, b = a.profile / "task_graph_rank0.json", a.profile / "profile_rank0.bin"
        r = Rank(g)
        if len(r.tasks) != len(m["tasks"]):
            print(f"CALIB: FAIL the model priced {len(m['tasks'])} tasks, {g} has {len(r.tasks)}: not the same graph")
            return 1
        out = [norm((t["outputs"] or [{"base_ptr": "-"}])[0]["base_ptr"]) for t in r.tasks]
        bad = next((t for t, (o, (_, k, _)) in enumerate(zip(out, m["tasks"], strict=True)) if o != k), None)
        if bad is not None:
            print(f"CALIB: FAIL task {bad} is {out[bad]} in {g}, {m['tasks'][bad][1]} in the model: not the same graph")
            return 1
        meta = b.with_suffix(".json")
        workers = a.workers or (json.loads(meta.read_text()).get("workers") if meta.exists() else None) or m["workers"]
        p = Profile(r, np.memmap(b, dtype=np.uint64, mode="r"), workers)
        if p.mismatch:
            print(f"CALIB: FAIL {p.mismatch} profile records do not match their worker queue")
            return 1
        lo, hi = (int(x) if x else None for x in a.iters.split(":"))
        iters = [i for i in p.complete if p.wall(i)][lo:hi]
        if not iters:
            print(f"CALIB: FAIL no complete iteration in {b} (--iters {a.iters})")
            return 1
    except Exception as exc:  # one verdict line, whatever failed
        print(f"CALIB: FAIL {type(exc).__name__}: {exc}")
        return 1

    key = [f"p{part} {kind}" for part, kind, _ in m["tasks"]]
    price = [d for _, _, d in m["tasks"]]
    W = workers
    walls = sorted((p.wall(i), i) for i in iters)
    med = walls[len(walls) // 2][1]
    path = p.critical(med)
    ex = sum(e for _, e, _, _, _ in path) / 1e6
    lat = sum(w for _, _, w, _, _ in path) / 1e6
    wall_ms = [w / 1e6 for w, _ in walls]
    static = m["ms"].get("static")
    print(
        f"CALIB path: MODEL static {static:.2f} ms ({' '.join(m['argv'][1:])}) | MEASURED median iteration {med}: wall "
        f"{statistics.median(wall_ms):.3f} ms (min {min(wall_ms):.3f}, max {max(wall_ms):.3f}, {len(iters)} "
        f"iterations), critical path {ex + lat:.3f} ms = exec {ex:.3f} + latency {lat:.3f} | MODEL / MEASURED wall "
        f"{static / statistics.median(wall_ms):.3f}"
    )
    tasks = [t for q in p.queues for t in q]
    work = [sum(p.end[i, t] - p.start[i, t] for t in tasks if (i, t) in p.end) for i in iters]
    mw, sw = sum(price) / W / 1e3, statistics.median(work) / W / 1e6
    print(f"CALIB work/{W}: MODEL {mw:.3f} ms | MEASURED {sw:.3f} ms (median over iterations) | MODEL / MEASURED {mw / sw:.3f}")

    by: dict[str, list[int]] = defaultdict(list)
    for t in tasks:
        by[key[t]].append(t)
    on: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for (_, t), e, w, _, _ in path:
        on[key[t]][0] += e / 1e3
        on[key[t]][1] += w / 1e3
    rows = []
    for k, ts in by.items():
        each = sorted(p.end[i, t] - p.start[i, t] for i in iters for t in ts if (i, t) in p.end)
        if not each:
            continue
        per = statistics.median(sum(p.end[i, t] - p.start[i, t] for t in ts if (i, t) in p.end) for i in iters)
        mp = statistics.median(price[t] for t in ts)
        rows.append((per / 1e3, k, len(ts), mp, each, m["path"].get(k, [0, 0.0, 0.0])))
    rows.sort(key=lambda x: (-x[0], x[1]))
    priced = [x for x in rows if x[3] > 0 and statistics.median(x[4]) > 0]
    off = sum(not 0.8 <= x[3] / (statistics.median(x[4]) / 1e3) <= 1.25 for x in priced)
    zero = [x for x in rows if x[3] == 0]
    for per, k, n, mp, each, mpath in rows[: a.top or None]:
        md = statistics.median(each) / 1e3
        ratio = f"{mp / md:.2f}" if md > 0 and mp > 0 else "-"
        e, w = on.get(k, [0.0, 0.0])
        print(
            f"CALIB kind {k} x{n}: per task MODEL {mp:.2f} us | MEASURED median {md:.2f} us (p90 "
            f"{pct(each, 0.9) / 1e3:.2f}) | MODEL / MEASURED {ratio}; per iteration MODEL {mp * n / 1e3:.3f} ms | "
            f"MEASURED {per / 1e3:.3f} ms; on the path MODEL {mpath[1] / 1e3:.3f} + hops {mpath[2] / 1e3:.3f} ms | "
            f"MEASURED {e / 1e3:.3f} + latency {w / 1e3:.3f} ms"
        )
    unmeasured = sorted(k for k in by if k not in {x[1] for x in rows})
    if unmeasured:
        print(f"CALIB unmeasured kinds (no record in the kept iterations): {', '.join(unmeasured)}")
    if zero:
        print(
            "CALIB priced 0 by the model (tables/assumed-zero.tsv), MEASURED per iteration: "
            + ", ".join(f"{k} {per / 1e3:.3f} ms" for per, k, *_ in zero)
        )
    print(
        f"CALIB: PASS {len(rows)} kinds; {off} of the {len(priced)} priced ones off by more than 25% per task (MODEL / "
        f"MEASURED median outside 0.8..1.25)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
