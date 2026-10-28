"""R6SIM: a step-time MODEL of one rank's MPK task graph on 128 workers, from per-task prices.

    python scripts/model/r6sim.py GRAPH/task_graph_rank0.json [--rows 6] [--draft-rows 5] [--set KIND=US|KIND=*F ...]
    python scripts/model/r6sim.py --selftest

The graph is a register-only build's task graph (scripts/model/graphs.sh). Each task gets a price in us:
  - kinds run 3 timed (tables/h200-run3-r1.tsv, MEASURED on 4xH200 at R1): that median, moved to R rows by the 4070
    tables' difference, + (p<R> - p<1>) x SM89_TO_H200 (--scale-mode add, pic.sh's) or x p<R> / p<1> (mult);
  - other kinds: the 4070 table's price at R rows x SM89_TO_H200 (tables/sm89-cold-r<R>.tsv, MEASURED cold-L2 on an
    sm_89 card; every row names its source);
  - experts_w13 is bimodal under EP (--w13 busy,idle,frac: a task is busy with probability frac), and the oneshot
    allreduce tiles cost --ar exec + skew (attention and MoE calls alternate) + --ar-post for an hc_post tile;
  - --h200-tables DIR replaces covered part/kind/R pairs with h200-r<R>.tsv's per-task us directly (MODEL max over
    that part's MEASURED variants; missing part column means target part0 only), without sm89 scaling, W13 busy/idle
    modelling or historical --fallback-set corrections. Missing pairs
    retain the legacy MODEL; AR tasks, bookkeeping and event hops stay unchanged and are labelled. R7 needs direct
    prices or explicit overrides (the legacy tables have no R7).
  - --fallback-set supplies the historical corrections; --set is an explicit override after either price set:
    KIND=US replaces a kind's price, KIND=*F scales it. A key that names no kind of the graph is an error.
Parts 0 (the target) and 1 (the DSpark front) run at --rows, part 2 (the draft block) at --draft-rows, part 3 (the
Markov chain) at 1 row. The allreduce skew is the MoE one for an allreduce of moe_combine's partials.
Schedules: greedy (each ready task on the earliest free worker) and static (MPK's: task i on worker (i - first) % W,
each worker in position order; a task starts when its event has fired, + --hop us after its last trigger).
Prints `PATH static <ms>: ...`, the static run's critical path walked back from the last task: a task that started
after its event (its worker was busy) steps to the task its worker ran before it, which is on the path as a queue
blocker; any other task steps to its event's last trigger (+ a hop). So the path is exec + hops, the exec split out by
kind with the part that held a queued task's worker. Then `R6SIM <graph> ...: greedy <ms>, static <ms>; work/<W>
<ms>` (W = --workers), and with --kinds every kind's total work; --dump FILE writes every task's part, kind and price
and the static path by kind as JSON (scripts/model/calib.py compares it with a device profile). A kind with no price
(no table row, no --set and no tables/assumed-zero.tsv row), a --set key that names no kind (a NOTE with --absent-ok:
calib.sh prices a node's graph with the whole set), or --rows / --draft-rows outside the tables' rows is a FAIL.
--selftest checks the path walk on a 3-task graph. All numbers are MODEL: prices.sh and README.md list each
price's source.
"""

from __future__ import annotations

import argparse
import csv
import heapq
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from superinfer.mpk.adapters.mirage.event_audit import INVALID, NAMES, Rank, index  # noqa: E402

TABLES = Path(__file__).resolve().parent / "tables"
ROWS = (1, 2, 3, 4, 5, 6, 8)  # the 4070 tables' row counts
# 4070 cold -> H200 per task: ASSUMED, no measurement on file (README.md: the open factors)
SM89_TO_H200 = 1.333
ALLREDUCES = ("nvshmem_oneshot_allreduce", "nvshmem_tile_allreduce")


def norm(out: str) -> str:
    """A task's kind: its first output's name without the op/part prefix and with digits as #."""
    return re.sub(r"[0-9]+", "#", re.sub(r"^(p\d+_)?op\d+_", "", out))


def read_sm89(rows: int) -> dict[str, float]:
    """tables/sm89-cold-r<rows>.tsv: key (task_type/variant/out), us, source; the max over a kind's variants."""
    d: dict[str, float] = {}
    for line in (TABLES / f"sm89-cold-r{rows}.tsv").read_text().splitlines():
        if line.startswith("#") or line.startswith("key\t"):
            continue
        key, us = line.split("\t")[:2]
        kind = norm(key.split("/", 2)[2])
        d[kind] = max(d.get(kind, 0.0), float(us))
    return d


def read_zero() -> dict[str, str]:
    """tables/assumed-zero.tsv: kinds with no measurement, priced 0 us on purpose (kind, reason)."""
    d = {}
    for line in (TABLES / "assumed-zero.tsv").read_text().splitlines():
        if line.startswith("#") or line.startswith("kind\t"):
            continue
        kind, reason = line.split("\t")[:2]
        d[kind] = reason
    return d


def read_h200() -> dict[str, float]:
    """tables/h200-run3-r1.tsv: run 3's per-kind median us per task."""
    d = {}
    for line in (TABLES / "h200-run3-r1.tsv").read_text().splitlines():
        if line.startswith("#") or line.startswith("kind"):
            continue
        f = line.split("\t")
        d[norm(f[0].split("->")[1].rstrip(" *"))] = float(f[3])
    return d


def read_direct(directory: Path) -> dict[tuple[int, int, str], tuple[float, str]]:
    """H200 tables: key/us/source/part (default part0); max within a part's kind, never across parts."""
    result = {}
    for rows in range(1, 9):
        path = directory / f"h200-r{rows}.tsv"
        if not path.exists():
            continue
        with path.open() as f:
            reader = csv.DictReader((line for line in f if line.strip() and not line.startswith("#")), delimiter="\t")
            if not {"key", "us", "source"} <= set(reader.fieldnames or []):
                raise ValueError(f"{path}: expected key, us, source columns")
            seen = set()
            for row in reader:
                key, source = row["key"], row["source"]
                us = float(row["us"])
                if not key or len(key.split("/", 2)) != 3 or not source or not source.strip():
                    raise ValueError(f"{path}: key must be task_type/variant/output, source must be nonempty")
                part = int(row.get("part", "0"))
                if (part, key) in seen or part not in range(4) or not math.isfinite(us) or us < 0:
                    raise ValueError(f"{path}: duplicate key, invalid part or us: p{part} {key}={row['us']}")
                seen.add((part, key))
                k = (part, rows, norm(key.split("/", 2)[2]))
                if k not in result or us > result[k][0]:
                    result[k] = (us, f"MODEL part/kind max of MEASURED H200 inputs {path}: p{part} {key}; {source}")
    if not result:
        raise ValueError(f"{directory}: no measured rows in h200-r{{1..8}}.tsv")
    return result


def parse(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("graph", type=Path, nargs="?", help="a task_graph_rank<N>.json (omit with --selftest)")
    ap.add_argument("--selftest", action="store_true", help="the path walk on a 3-task, 2-worker graph")
    ap.add_argument("--rows", type=int, default=6)
    ap.add_argument("--draft-rows", type=int, default=5)
    ap.add_argument("--hop", type=float, default=0.96, help="us from an event's last trigger to its tasks' start")
    ap.add_argument("--scale-mode", choices=("add", "mult"), default="mult")
    ap.add_argument("--w13", default="22.3,1.66,0.25", help="experts_w13 at R1: busy us, idle us, busy fraction")
    ap.add_argument("--ar", default="6.8,6,52", help="allreduce tile: exec us, attention skew us, MoE skew us")
    ap.add_argument("--h200-tables", type=Path, help="direct measured H200 h200-r<R>.tsv tables (no sm89 scaling)")
    ap.add_argument("--fallback-set", nargs="*", default=[], help="legacy KIND=US|KIND=*F, superseded by H200 measurements")
    ap.add_argument("--set", nargs="*", default=[], help="explicit KIND=US|KIND=*F overrides, after either table set")
    ap.add_argument("--tp-experts", action="store_true", help="every w13 task frac x busy; MoE skew = attention's")
    ap.add_argument("--top", type=int, default=0, help="kinds listed on the path and by work")
    ap.add_argument("--ar-post", type=float, default=0.5, help="us an allreduce tile adds for its hc_post (0044)")
    ap.add_argument("--workers", type=int, default=128)
    ap.add_argument("--chain", type=int, nargs=2, default=None, metavar=("FROM", "N"), help="print path tasks")
    ap.add_argument("--unqueued", nargs="*", default=[], help="kinds on reserved workers (start when ready)")
    ap.add_argument("--path", action="store_true", help="the static run's critical path by kind")
    ap.add_argument("--zero-part", type=int, nargs="*", default=[], help="parts whose tasks take 0 us (hops stay)")
    ap.add_argument("--r1", nargs="*", default=[], help="kinds priced at 1 row whatever their part's rows")
    ap.add_argument("--kinds", action="store_true", help="print every kind's total work (all workers)")
    ap.add_argument("--absent-ok", action="store_true", help="a --set kind the graph lacks is a NOTE, not a FAIL")
    ap.add_argument("--dump", type=Path, help="write each task's part, kind and price and the static path (calib.py)")
    return ap.parse_args(argv)


SELFTEST = {  # begin, then q_b (100 us) and x (1 us); wv (1 us) waits on x's event but queues behind q_b on worker 0
    "all_tasks": [
        {"task_type": 10, "inputs": [], "outputs": [], "dependent_event": INVALID, "trigger_event": 0},
        {"task_type": 999, "inputs": [], "outputs": [{"base_ptr": "op1_selftest_qb"}], "dependent_event": 0, "trigger_event": 2},
        {"task_type": 999, "inputs": [], "outputs": [{"base_ptr": "op2_selftest_x"}], "dependent_event": 0, "trigger_event": 1},
        {"task_type": 999, "inputs": [], "outputs": [{"base_ptr": "op3_selftest_wv"}], "dependent_event": 1, "trigger_event": 2},
    ],
    "all_events": [
        {"event_type": 903, "num_triggers": 1, "first_task_id": 1, "last_task_id": 3},
        {"event_type": 901, "num_triggers": 1, "first_task_id": 3, "last_task_id": 4},
        {"event_type": 902, "num_triggers": 2, "first_task_id": 0, "last_task_id": 0},
    ],
}


def selftest() -> int:
    """q_b holds wv's worker, so the critical path is begin -> q_b -> wv, and q_b must be on it as a queue blocker."""
    import contextlib
    import io
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        g = Path(tmp) / "task_graph_rank0.json"
        g.write_text(json.dumps(SELFTEST))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main(
                [
                    str(g),
                    "--workers",
                    "2",
                    "--rows",
                    "1",
                    "--draft-rows",
                    "1",
                    "--path",
                    "--hop",
                    "0",
                    "--set",
                    "selftest_qb=100",
                    "selftest_x=1",
                    "selftest_wv=1",
                ]
            )
    out = buf.getvalue()
    qb = re.search(r"selftest_qb +x +1 exec +([0-9.]+) ms \( *([0-9.]+) as a queue blocker\)", out)
    ok = rc == 0 and qb is not None and float(qb[2]) == 0.1 and "PATH static 0.10 ms" in out
    print(
        f"R6SIM-SELFTEST: {'PASS' if ok else 'FAIL'} q_b (100 us) holding wv's worker is "
        f"{'on the path as its queue blocker' if ok else 'not on the path:'}" + ("" if ok else "\n" + out)
    )
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    a = parse(argv)
    if a.selftest:
        return selftest()
    if a.graph is None:
        print("R6SIM: FAIL no graph (or --selftest)")
        return 2
    allowed = tuple(range(1, 9)) if a.h200_tables else ROWS
    bad = [f"--{n} {v}" for n, v in (("rows", a.rows), ("draft-rows", a.draft_rows)) if v not in allowed]
    if bad:
        print(f"R6SIM: FAIL {', '.join(bad)}: the tables have {', '.join(map(str, allowed))} rows")
        return 2
    try:
        direct = read_direct(a.h200_tables) if a.h200_tables else {}
    except (OSError, ValueError, TypeError) as exc:
        print(f"R6SIM: FAIL H200 tables: {exc}")
        return 2
    p = {rows: read_sm89(rows) for rows in ROWS}
    h200, zero = read_h200(), read_zero()
    unpriced: set[str] = set()

    def per_task(o: str, rows: int) -> float:
        r1 = p[1].get(o)
        rr = p[rows].get(o) if rows in p else None
        if o in h200:
            base = h200[o]
            if r1 and rr:
                return base * rr / r1 if a.scale_mode == "mult" else base + (rr - r1) * SM89_TO_H200
            return base
        if rr is None and r1 is None and o not in zero:
            unpriced.add(o)
        return (rr if rr is not None else (r1 or 0.0)) * SM89_TO_H200

    r = Rank(a.graph)

    def out_of(t: int) -> str:
        return (r.tasks[t]["outputs"] or [{"base_ptr": "-"}])[0]["base_ptr"]

    def part(t: int) -> int:
        m = re.match(r"p(\d+)_", out_of(t))
        return int(m[1]) if m else 0

    def rows_of(t: int) -> int:
        # the DSpark step graph: parts 0 (target) and 1 (the front: features, main proj, the draft layers' q_a_kv and
        # stores, over the pass's rows) at --rows, 2 (the draft block) at --draft-rows, 3 (the Markov chain) at 1
        return a.rows if part(t) in (0, 1) else a.draft_rows if part(t) == 2 else 1

    busy1, idle, frac = (float(v) for v in a.w13.split(","))
    ar_exec, ar_attn, ar_moe = (float(v) for v in a.ar.split(","))
    if a.tp_experts:
        ar_moe = ar_attn
    over = dict(s.split("=", 1) for s in a.set)
    fallback = dict(s.split("=", 1) for s in a.fallback_set)
    sources: list[str] = []
    coverage: dict[tuple[int, int, str, str], int] = defaultdict(int)
    missing_rows: set[str] = set()
    dur: list[float] = []
    kinds: list[str] = []
    moe_ar: dict[int | None, bool] = {}
    for t, task in enumerate(r.tasks):
        o = norm(out_of(t))
        rows = 1 if o in a.r1 else rows_of(t)
        kinds.append(o)
        ar_task = NAMES.get(task["task_type"], "") in ALLREDUCES
        is_ar = ar_task and "argmax" not in o
        measured = direct.get((part(t), rows, o)) if not ar_task and o not in zero and o != "-" else None
        source = "MODEL legacy prices (prices.sh, run3/sm89; scaling/proxies unchanged)"
        if measured is not None:
            d, source = measured
        elif is_ar:
            # the MoE skew for an allreduce of moe_combine's partials, the attention one otherwise
            e = r.dependent(t)
            if e not in moe_ar:
                moe_ar[e] = any(norm(out_of(u)).startswith("moe_combine") for u in r.triggers.get(e, []))
            skew = ar_moe if moe_ar[e] else ar_attn
            d = ar_exec + skew + (a.ar_post if o == "hc_post_hc_trunk" else 0.0)
            source = f"MODEL retained AR exec/skew/post: --ar {a.ar}, --ar-post {a.ar_post} (prices.sh)"
        else:
            d = per_task(o, rows)
            replacement = over.get(o, fallback.get(o, "*1"))
            if rows not in p and o not in zero and o != "-" and not ar_task and replacement.startswith("*"):
                missing_rows.add(f"p{part(t)} R{rows} {o}")
            if o == "experts_w#_expert_act":
                rr, r1 = p.get(rows, p[1]).get(o, p[1][o]), p[1][o]
                busy = busy1 * rr / r1 if a.scale_mode == "mult" else busy1 + (rr - r1) * SM89_TO_H200
                # TP: every task the frac-weighted mean; EP: a task busy with probability frac (a fixed hash of t)
                d = frac * busy + (1 - frac) * idle if a.tp_experts else busy if (t * 2654435761) % 1000 < frac * 1000 else idle
            if o in zero:
                source = f"ASSUMED retained bookkeeping: {zero[o]}"
        if measured is None and o in fallback and o not in over:
            v = fallback[o]
            d = d * float(v[1:]) if v.startswith("*") else float(v)
            source += f"; legacy --fallback-set {o}={v}"
        if o in over:
            v = over[o]
            d = d * float(v[1:]) if v.startswith("*") else float(v)
            source += f"; MODEL explicit --set {o}={v}"
        if part(t) in a.zero_part:
            d = 0.0
            source += "; MODEL --zero-part"
        dur.append(d)
        sources.append(source)
        coverage[(part(t), rows, o, source)] += 1
    unknown = sorted((set(over) | set(fallback)) - set(kinds))
    if unknown and not a.absent_ok:
        print(f"R6SIM: FAIL --set names no kind of {a.graph}: {', '.join(unknown)}")
        return 2
    if unknown:
        print(f"R6SIM: NOTE --set prices no task of this graph (--absent-ok): {', '.join(unknown)}")
    unpriced -= set(over) | set(fallback)
    if missing_rows:
        print(f"R6SIM: FAIL no H200 or legacy row price for {', '.join(sorted(missing_rows))}")
        return 2
    if a.h200_tables:
        print(f"R6SIM: NOTE H200 direct us from {a.h200_tables}; no sm89 scale/delta or historical correction on measured kinds")
        print(f"R6SIM: NOTE MODEL retained event hop {a.hop} us (run3 proxy); AR and uncovered kinds retain legacy prices")
        for (q, rows, kind, source), count in sorted(coverage.items()):
            print(f"R6SIM: NOTE PRICE p{q} R{rows} {kind} x{count}: {source}")
    if unpriced:
        print(
            f"R6SIM: FAIL no price for {', '.join(sorted(unpriced))}: give a --set, a table row, or an "
            "ASSUMED-zero row (tables/assumed-zero.tsv)"
        )
        return 2

    W = a.workers
    deps: dict[int, list[int]] = defaultdict(list)
    for t in range(len(r.tasks)):
        e = r.dependent(t)
        if e is not None:
            deps[e].append(t)
    need = {e: len(v) for e, v in r.triggers.items()}
    launch = next(e for e in r.events if e["event_type"] == 903)
    first = launch["first_task_id"]
    on_path: dict[str, list[float]] = {}  # the static path by "p<part> <kind>": tasks, exec us, hops us (--dump)

    def run(mode: str) -> tuple[float, dict[str, float]] | None:
        left, lastfin, fire, lasttask = dict(need), defaultdict(float), {}, {}
        start: list[float | None] = [None] * len(r.tasks)
        prev_on_worker: list[int | None] = [None] * len(r.tasks)
        fin = [0.0] * len(r.tasks)

        def finish(t: int) -> None:
            f = r.tasks[t]["trigger_event"]
            if f != INVALID:
                f = index(f)
                if fin[t] >= lastfin[f]:
                    lastfin[f], lasttask[f] = fin[t], t
                left[f] -= 1
                if left[f] == 0:
                    fire[f] = lastfin[f] + a.hop

        def ready_at(t: int) -> float | None:
            return 0.0 if r.dependent(t) is None else fire.get(r.dependent(t))

        if mode == "static":
            queues: dict[object, list[int]] = defaultdict(list)
            for t in range(len(r.tasks)):
                queues[("u", t) if kinds[t] in a.unqueued else (t - first) % W].append(t)
            head = {w: 0 for w in queues}
            last_on_worker: dict[object, int] = {}
            free: dict[object, float] = defaultdict(float)
            progress = True
            while progress:
                progress = False
                for w, q in queues.items():
                    while head[w] < len(q):
                        t = q[head[w]]
                        rt = ready_at(t)
                        if rt is None:
                            break
                        start[t] = max(rt, free[w])
                        fin[t] = start[t] + dur[t]
                        free[w] = fin[t]
                        prev_on_worker[t] = last_on_worker.get(w)
                        last_on_worker[w] = t
                        head[w] += 1
                        finish(t)
                        progress = True
            stuck = sum(1 for s in start if s is None)
            if stuck:
                print(f"static: {stuck} tasks never ran")
                return None
        else:
            ready = [(0.0, t) for t in range(len(r.tasks)) if r.dependent(t) is None]
            heapq.heapify(ready)
            wheap = [(0.0, w) for w in range(W)]
            while ready:
                rt, t = heapq.heappop(ready)
                wf, w = heapq.heappop(wheap)
                start[t] = max(rt, wf)
                fin[t] = start[t] + dur[t]
                heapq.heappush(wheap, (fin[t], w))
                f = r.tasks[t]["trigger_event"]
                finish(t)
                if f != INVALID and left[index(f)] == 0:
                    for d in deps.get(index(f), []):
                        heapq.heappush(ready, (fire[index(f)], d))
        end = max(fin)
        if mode == "static" and a.path:
            # back from the last task: a task that waited for its worker (start after its event) steps to the task
            # its worker ran before it, which is then on the path; any other steps to its event's last trigger
            t: int | None = max(range(len(fin)), key=lambda i: fin[i])
            rows: dict[tuple[int, str], list[float]] = defaultdict(lambda: [0, 0.0, 0.0, 0.0])
            parts: dict[int, float] = defaultdict(float)
            chain: list[tuple[int, str]] = []
            via = "end"
            while t is not None:
                chain.append((t, via))
                e = r.dependent(t)
                rt = 0.0 if e is None else fire[e]
                k = rows[(part(t), kinds[t])]
                k[0] += 1
                k[1] += dur[t]
                if via == "queue":
                    k[2] += dur[t]
                if start[t] > rt + 1e-9 and prev_on_worker[t] is not None:
                    parts[part(t)] += fin[t] - start[t]
                    t, via = prev_on_worker[t], "queue"
                else:
                    k[3] += a.hop if e is not None else 0
                    parts[part(t)] += fin[t] - (rt - (a.hop if e is not None else 0))
                    t, via = (lasttask.get(e) if e is not None else None), "event"
            ex, qu, hp = (sum(v[i] for v in rows.values()) for i in (1, 2, 3))
            on_path.update({f"p{q} {k}": [v[0], v[1], v[3]] for (q, k), v in rows.items()})
            if a.chain:
                chain.reverse()
                for t, how in chain[a.chain[0] : a.chain[0] + a.chain[1]]:
                    print(f"CHAIN {start[t]:9.1f} p{part(t)} {kinds[t]:38s} exec {dur[t]:6.1f} then {how}")
            print(
                f"PATH static {end / 1e3:.2f} ms: {sum(v[0] for v in rows.values())} tasks, exec {ex / 1e3:.2f} "
                f"({qu / 1e3:.2f} of it holding a queued task's worker) + hops {hp / 1e3:.2f}; by part "
                + ", ".join(f"p{q} {v / 1e3:.2f}" for q, v in sorted(parts.items()))
            )
            for (q, k), v in sorted(rows.items(), key=lambda x: -x[1][1])[: a.top or 15]:
                print(f"   p{q} {k:40s} x{v[0]:4d} exec {v[1] / 1e3:6.3f} ms ({v[2] / 1e3:6.3f} as a queue blocker)")
        work: dict[str, float] = defaultdict(float)
        for t in range(len(r.tasks)):
            work[kinds[t]] += dur[t]
        return end, work

    res = {}
    for mode in ("greedy", "static"):
        out = run(mode)
        if out:
            res[mode] = out
    tot = sum(dur)
    print(
        f"R6SIM {a.graph.parent.name} rows {a.rows}/{a.draft_rows} {a.scale_mode} hop {a.hop} tp_experts {a.tp_experts} "
        f"set {a.set} r1 {a.r1} zero {a.zero_part}: "
        + ", ".join(f"{m} {v[0] / 1e3:.2f} ms" for m, v in res.items())
        + f"; work/{W} {tot / W / 1e3:.2f} ms"
    )
    if a.top:
        work = next(iter(res.values()))[1]
        for k, v in sorted(work.items(), key=lambda x: -x[1])[: a.top]:
            print(f"   {k:45s} {v / W / 1e3:6.3f} ms/128")
    if a.dump:
        a.dump.write_text(
            json.dumps(
                {
                    "graph": str(a.graph),
                    "argv": sys.argv[1:],
                    "workers": W,
                    "ms": {m: v[0] / 1e3 for m, v in res.items()},
                    "tasks": [[part(t), kinds[t], dur[t]] for t in range(len(r.tasks))],
                    "path": on_path,
                    **({"price_sources": sources, "h200_tables": str(a.h200_tables), "hop_us": a.hop} if a.h200_tables else {}),
                }
            )
        )
    if a.kinds:
        count: dict[str, int] = defaultdict(int)
        for k in kinds:
            count[k] += 1
        work = next(iter(res.values()))[1]
        for k, v in sorted(work.items(), key=lambda x: -x[1]):
            print(f"KIND {k:45s} x{count[k]:6d} {v / 1e3:9.3f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
