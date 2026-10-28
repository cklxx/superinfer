"""MPK-PROFILE: where one MPK iteration's time goes, from a device profile of a launch (MPK_PROFILE=1).

    python -m superinfer.mpk.adapters.mirage.mpk_profile DIR [DIR ...] [--workers N]

DIR holds a rank's task_graph_rank<N>.json and the profile_rank<N>.bin the launch wrote (wire.WiredKernel, a profiling
build: -DMPK_ENABLE_PROFILING). Every worker CTA records a START and an END entry around each task it runs
(persistent_kernel.cuh execute_worker; profiler.h: a uint64 = tag | %globaltimer_lo << 32, tag bits [10:2] the task
type, [1:0] begin/end), into its own slots of the buffer (1 + 2 * worker + 2 * workers * n; the schedulers write the
odd slots). Worker w runs its queue in order: the launch event's positions first + w + i * workers, once per iteration
(event_audit), so its k-th task record is a known task. Begin-task-graph records (type 10, one per iteration, on
whichever worker the scheduler picks) mark iteration starts.

Per iteration the critical path is walked back from the task that finishes last: a task started when its dependent
event had fired (the latest END among the event's triggers) and its worker had finished the task before it in its queue;
the later of the two is the step back. Each step's time is split into
- exec: the task's own START..END;
- latency: from the moment it could start (dependency fired and worker free) to its START (poll, fetch, syncthreads);
- queued: the worker was still busy with an earlier task of its queue after the dependency had fired.
Prints, for the median iteration (by wall time) of each rank, the iteration's wall time, the split, the op kinds that
take most critical-path time and the per-layer budget (layers delimited by attn_norm), then `MPK-PROFILE: PASS|FAIL`.
Before the budget, one `kind <name> x<tasks>: ...` line per kind (kind_of: the per-op prefixes and chain index
dropped) over every complete iteration: exec per task (median, p90), its sum per iteration, and its time on the
critical path split as above, each a median over the iterations, the kinds most on the path first.
A buffer that filled up (writes stop at its end, -DMPK_PROFILE_ENTRIES) leaves its iterations incomplete; only complete
iterations are read.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np

from superinfer.mpk.adapters.mirage.event_audit import LAUNCH_DEPENDENT, Rank, task_name

BEGIN, END = 0, 1
TASK_BEGIN_TASK_GRAPH, TASK_SCHD_EVENTS = 10, 201


def worker_records(buf: np.ndarray, workers: int) -> list[list[tuple[int, int, int]]]:
    """Per worker, its (task type, start ns, end ns) records in order. Times are %globaltimer_lo, unwrapped per
    worker (it wraps every 2^32 ns). The scheduler-event records a worker writes around event dispatch are dropped."""
    out = []
    for w in range(workers):
        slots = buf[1 + 2 * w::2 * workers]
        nz = np.flatnonzero(slots == 0)
        slots = slots[:nz[0]] if len(nz) else slots
        tag = (slots & 0xFFFFFFFF).astype(np.int64)
        t = (slots >> np.uint64(32)).astype(np.int64)
        t += np.concatenate([[0], np.cumsum(np.diff(t) < 0)]) << 32
        kind, typ = tag & 3, (tag >> 2) & 0x1FF
        recs, open_ = [], None
        for k, ty, ti in zip(kind.tolist(), typ.tolist(), t.tolist(), strict=True):
            if ty == TASK_SCHD_EVENTS:
                continue
            if k == BEGIN:
                open_ = (ty, ti)
            elif k == END and open_ is not None and open_[0] == ty:
                recs.append((ty, open_[1], ti))
                open_ = None
        out.append(recs)
    return out


class Profile:
    def __init__(self, r: Rank, buf: np.ndarray, workers: int) -> None:
        self.r, self.workers = r, workers
        (launch,) = [e for e in r.events if e["event_type"] == LAUNCH_DEPENDENT]
        first, last = launch["first_task_id"], launch["last_task_id"]
        self.queues = [list(range(first + w, last, workers)) for w in range(workers)]
        types = [tuple(r.tasks[t]["task_type"] for t in q) for q in self.queues]
        recs = worker_records(buf, workers)
        # writes stopped at the buffer's end: some worker's last slot is written
        self.full = any(buf[1 + 2 * w + 2 * workers * ((len(buf) - 2 - 2 * w) // (2 * workers))] != 0
                        for w in range(workers) if len(buf) > 1 + 2 * w)
        # iteration starts: the begin-task-graph records, in time order; a task of iteration i starts after begin i
        self.begins = sorted(s for w in recs for ty, s, _ in w if ty == TASK_BEGIN_TASK_GRAPH)
        self.start: dict[tuple[int, int], int] = {}  # (iteration, task) -> start ns
        self.end: dict[tuple[int, int], int] = {}
        self.prev: dict[tuple[int, int], tuple[int, int] | None] = {}  # the task before it on its worker
        self.mismatch = 0
        complete: dict[int, int] = defaultdict(int)
        for w, rs in enumerate(recs):
            rs = [x for x in rs if x[0] != TASK_BEGIN_TASK_GRAPH]
            # A worker runs one queue per iteration, in order: its records are consecutive chunks, chunk i the
            # iteration i. A scheduler's next_worker moves on by one each iteration it dispatches the begin task, so
            # position j's tasks may run on a neighbour of worker j: take worker w's own queue if the types match,
            # else the nearest queue whose types do.
            at, i, before = 0, 0, None
            while at < len(rs):
                j = next((j for d in range(workers) for j in ((w - d) % workers, (w + d) % workers)
                          if tuple(x[0] for x in rs[at:at + len(types[j])]) == types[j]), None)
                if j is None:
                    if len(rs) - at >= min(map(len, types)):  # a whole queue's worth left that matches none
                        self.mismatch += 1
                    break
                complete[i] += 1
                for t, (_, s, e) in zip(self.queues[j], rs[at:at + len(types[j])], strict=True):
                    self.start[i, t], self.end[i, t], self.prev[i, t] = s, e, before
                    before = (i, t)
                at, i = at + len(types[j]), i + 1
        # complete iterations: every worker's chunk matched a queue
        self.complete = [i for i, n in sorted(complete.items()) if n == workers]
        self.iterations = len(self.complete)

    def fired(self, i: int, e: int) -> tuple[int, tuple[int, int] | None]:
        """When event e fired in iteration i: its triggers' latest END, and that trigger; (0, None) when none of its
        triggers ran in iteration i (an event of the launch's start)."""
        ends = [(self.end[i, t], (i, t)) for t in self.r.triggers.get(e, []) if (i, t) in self.end]
        return max(ends) if ends else (0, None)

    def critical(self, i: int) -> list[tuple[tuple[int, int], int, int, str, str]]:
        """Iteration i's critical path, last task first: (task, exec, latency, via, ready) per step. A step is entered
        from the later task it held up: via 'dependency' (it triggered the event the later task waited on) or 'queue'
        (only its place before the later task in their worker's queue). latency: from the step before it finishing to
        its START; ready says which came last, its dependency firing or its worker finishing the task before it. The
        steps' exec + latency add up to the path's span."""
        tasks = [t for q in self.queues for t in q]
        cur = max(((i, t) for t in tasks if (i, t) in self.end), key=lambda k: self.end[k])
        path, seen, via = [], set(), "end"
        t0 = self.begins[i] if i < len(self.begins) else 0
        while cur is not None and cur not in seen:
            seen.add(cur)
            s, e = self.start[cur], self.end[cur]
            d = self.r.dependent(cur[1])
            dep_t, dep_who = self.fired(cur[0], d) if d is not None else (0, None)
            prev = self.prev.get(cur)
            prev_t = self.end[prev] if prev is not None and prev[0] == cur[0] else 0
            ready = max(dep_t, prev_t, t0)
            path.append((cur, e - s, max(0, s - ready), via, "dependency" if dep_t >= prev_t else "queue"))
            if ready == t0:
                break
            cur, via = (prev, "queue") if prev_t >= dep_t else (dep_who, "dependency")
        return path

    def hop_latency(self, i: int) -> list[int]:
        """Iteration i, every task whose dependency fired after its worker was free: dependency fired -> its START, the
        cost of one hop (event trigger, scheduler, worker poll) whatever the task."""
        out = []
        for (j, t), s in self.start.items():
            if j != i or (d := self.r.dependent(t)) is None:
                continue
            dep_t, _ = self.fired(i, d)
            prev = self.prev.get((i, t))
            prev_t = self.end[prev] if prev is not None and prev[0] == i else 0
            if dep_t and dep_t >= prev_t:
                out.append(s - dep_t)
        return out

    def wall(self, i: int) -> int | None:
        if i + 1 < len(self.begins):
            return self.begins[i + 1] - self.begins[i]
        return None


def kind(r: Rank, t: int) -> str:
    task = r.tasks[t]
    out = ",".join(re.sub(r"^op\d+_", "", o["base_ptr"]) for o in task["outputs"] or []) or "-"
    return f"{task_name(task)} -> {out}"


def kind_of(r: Rank, t: int) -> str:
    """kind() without the per-op names: the part (p<N>_) and op (op<N>_) prefixes and a trailing chain index (_<N>) go,
    so the five links of the Markov chain or every layer's lm_head part count as one kind."""
    task = r.tasks[t]
    out = ",".join(re.sub(r"_\d+$", "", re.sub(r"^(p\d+_)?op\d+_", "", o["base_ptr"])) for o in task["outputs"] or [])
    return f"{task_name(task)} -> {out or '-'}"


def report(p: Profile) -> list[str]:
    r = p.r
    walls = [(p.wall(i), i) for i in p.complete if p.wall(i)]
    if not walls:
        return [f"MPK-PROFILE rank {r.rank}: no complete iteration recorded ({len(p.begins)} begun"
                f"{', buffer full' if p.full else ''})"]
    ms = [w / 1e6 for w, _ in walls]
    _, i = sorted(walls)[len(walls) // 2]
    path = p.critical(i)
    ex = sum(x[1] for x in path if x[3] != "queue") / 1e6
    que = sum(x[1] for x in path if x[3] == "queue") / 1e6
    lat = sum(x[2] for x in path) / 1e6
    lines = [f"MPK-PROFILE rank {r.rank}: {len(walls)} complete iterations{' (buffer full: later ones lost)' if p.full else ''}; "
             f"wall per iteration median {statistics.median(ms):.3f} ms (min {min(ms):.3f}, max {max(ms):.3f}); "
             f"{p.mismatch} record/queue type mismatches",
             f"MPK-PROFILE rank {r.rank}: median iteration {i}: critical path {len(path)} tasks, "
             f"{ex + que + lat:.3f} ms = exec {ex:.3f} (on a dependency) + {que:.3f} (holding a later task of its "
             f"worker's queue) + latency {lat:.3f}"]
    hops = sorted(x[2] for x in path if x[4] == "dependency")
    every = sorted(p.hop_latency(i))
    if hops and every:
        def pct(xs: list[int], q: float) -> float:
            return xs[min(len(xs) - 1, int(q * len(xs)))] / 1e3
        lines.append(f"MPK-PROFILE rank {r.rank}: per hop (dependency fired -> dependent START): on the path median "
                     f"{pct(hops, 0.5):.2f} us, p90 {pct(hops, 0.9):.2f} us over {len(hops)} hops ({sum(hops) / 1e6:.3f} "
                     f"ms); every task of the iteration median {pct(every, 0.5):.2f} us, p90 {pct(every, 0.9):.2f} us "
                     f"over {len(every)}")
    by: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    for (_, t), e, wait, via, _ready in path:
        acc = by[kind(r, t)]
        acc[2 if via == "queue" else 0] += e
        acc[1] += wait
        acc[3] += 1
    for k, (e, wait, q, n) in sorted(by.items(), key=lambda kv: -sum(kv[1][:3]))[:12]:
        lines.append(f"MPK-PROFILE rank {r.rank}:   {(e + wait + q) / 1e6:7.3f} ms  {k} x{n} (exec {e / 1e6:.3f}, "
                     f"holding its queue {q / 1e6:.3f}, latency {wait / 1e6:.3f})")
    # every kind over every complete iteration, on the path or not (a DSpark pass's Markov chain, lm_head, ...): exec
    # per task, its sum per iteration, and its share of the critical path, each a median over the iterations
    kinds: dict[str, list[int]] = defaultdict(list)
    for t in (t for q in p.queues for t in q):
        kinds[kind_of(r, t)].append(t)
    on: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))
    for _, j in walls:
        for (_, t), e, wait, via, _ready in (path if j == i else p.critical(j)):
            acc = on[kind_of(r, t)][j]
            acc[1 if via == "queue" else 0] += e
            acc[2] += wait
    rows = []
    for k, ts in kinds.items():
        each = sorted(p.end[j, t] - p.start[j, t] for _, j in walls for t in ts if (j, t) in p.end)
        if not each:
            continue
        per = [sum(p.end[j, t] - p.start[j, t] for t in ts if (j, t) in p.end) for _, j in walls]
        crit = [on[k].get(j, [0, 0, 0]) for _, j in walls]
        e, q, wait = (statistics.median(c[n] for c in crit) for n in range(3))
        rows.append((statistics.median(sum(c) for c in crit), statistics.median(per), k, len(ts), each, e, q, wait))
    for c, per, k, n, each, e, q, wait in sorted(rows, key=lambda x: (-x[0], -x[1], x[2])):
        lines.append(f"MPK-PROFILE rank {r.rank}: kind {k} x{n}: exec per task median {each[len(each) // 2] / 1e3:.2f} "
                     f"us (p90 {each[min(len(each) - 1, int(0.9 * len(each)))] / 1e3:.2f}), {per / 1e6:.3f} ms per "
                     f"iteration; critical path {c / 1e6:.3f} ms (exec {e / 1e6:.3f}, holding its queue "
                     f"{q / 1e6:.3f}, latency {wait / 1e6:.3f}); medians over {len(walls)} iterations")
    # per-layer budget: the critical path's time between the tasks writing attn_norm (one per layer: the rmsnorm, or
    # the hc_pre_apply it is fused into, patch 0021)
    marks = sorted(p.start[i, t] for q in p.queues for t in q
                   if (i, t) in p.start and r.tasks[t]["task_type"] in (154, 186) and "attn_norm" in kind(r, t))
    if len(marks) > 1:
        layers = [(b - a) / 1e3 for a, b in zip(marks, marks[1:], strict=False)]
        lines.append(f"MPK-PROFILE rank {r.rank}: per layer (attn_norm to attn_norm, {len(layers)} layers) median "
                     f"{statistics.median(layers):.1f} us, min {min(layers):.1f}, max {max(layers):.1f}")
    return lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--workers", type=int, help="worker CTAs (default: the profile's meta json)")
    a = ap.parse_args(argv)
    try:
        found = 0
        for d in a.dirs:
            for g in sorted(d.glob("**/task_graph_rank*.json")):
                rank = re.search(r"rank(\d+)\.json$", g.name)[1]
                b = g.with_name(f"profile_rank{rank}.bin")
                if not b.exists():
                    continue
                meta = json.loads(b.with_suffix(".json").read_text()) if b.with_suffix(".json").exists() else {}
                workers = a.workers or meta.get("workers")
                if not workers:
                    raise ValueError(f"{b}: worker count unknown (--workers)")
                p = Profile(Rank(g), np.fromfile(b, dtype=np.uint64), workers)
                for line in report(p):
                    print(line)
                found += 1
                if not [i for i in p.complete if p.wall(i)]:
                    print(f"MPK-PROFILE: FAIL rank {rank}: no complete iteration in the profile")
                    return 1
                if p.mismatch:
                    print(f"MPK-PROFILE: FAIL rank {rank}: {p.mismatch} records do not match their worker queue")
                    return 1
        if not found:
            print("MPK-PROFILE: FAIL no profile_rank<N>.bin beside a task graph")
            return 1
        print(f"MPK-PROFILE: PASS {found} rank profile(s) decoded")
        return 0
    except Exception as exc:  # one verdict line, whatever failed
        print(f"MPK-PROFILE: FAIL {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
