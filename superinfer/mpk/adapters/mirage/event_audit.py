"""EVENT-AUDIT: can a compiled MPK task graph run to its end? Offline, over the task_graph_rank*.json files.

    python -m superinfer.mpk.adapters.mirage.event_audit GRAPH [GRAPH ...] [--workers 128]
    python -m superinfer.mpk.adapters.mirage.event_audit GRAPH [GRAPH ...] --critical-path

GRAPH is a task_graph_rank<N>.json (the persistent kernel's input, written by the compile next to test_rank<N>.cu), or
a directory holding them; all ranks of one run are audited together. The model is the runtime's
(runtime/include/mirage/persistent_kernel/persistent_kernel.cuh):

- event e fires when num_triggers[e] tasks with trigger_event e have finished (execute_worker, `count + 1 ==
  num_triggers * iteration`); a task with dependent_event e waits for that before it starts;
- the EVENT_LAUNCH_DEPENDENT_TASKS event hands its task range to the workers round-robin (execute_scheduler: position
  first + i * workers + j goes to worker j), and a worker runs its queue in order, so a task also waits for the one
  `workers` positions before it;
- TASK_NVSHMEM_TILE_ALLREDUCE (and patch 0030's TASK_NVSHMEM_ONESHOT_ALLREDUCE) blocks inside the task until the
  same allreduce (by its order among the rank's allreduce tasks) has started on every rank.

Checks, each printed as one line:
- triggers: every event has exactly num_triggers tasks that trigger it (the termination event excepted);
- allreduce: every rank has the same number of allreduce tasks, each the same width;
- hc: every input of the hc tasks (TaskType 185-189) is written, if at all earlier, by a task the hc task waits on
  (transitively), so it never reads a buffer before its producer finished;
- writes: every buffer the kernel allocates itself (cudaMalloc / nvshmem_malloc in test_rank<N>.cu beside the graph)
  and does not fill at load (cudaMemcpy*, cudaMemset*) is written by some task if any task reads it; a read of a buffer
  nothing writes is uninitialised memory (a fusion that dropped the producer of a tensor still read). Skipped without
  test_rank<N>.cu (a graph from --register-only alone);
- schedule: one iteration simulated on all ranks at once; every task finishes.
`EVENT-AUDIT: PASS` or `EVENT-AUDIT: FAIL <check>: <the first unsatisfiable event or stuck task, with its tasks>`.

--critical-path instead prints the longest dependency chain of one iteration (task -> its trigger event -> the tasks
that wait on it), the hop count every fusion reports: per rank its op kinds, then `CRITICAL-PATH: <hops> hops, <n>
single-task events; <tasks> tasks, <events> events` for the longest rank. A single-task event (num_triggers 1) is a
hop a fusion into the producer removes. Register-only graphs suffice; no device.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

INVALID = 0x7FFFFFFFFFFFFFFE
NVSHMEM_TAG = 0x1E00000000000000
LAUNCH_DEPENDENT = 903
TERMINATION = 911
ALLREDUCE = (302, 303)  # TASK_NVSHMEM_TILE_ALLREDUCE, TASK_NVSHMEM_ONESHOT_ALLREDUCE (patch 0030)
HC_TYPES = range(185, 190)  # TASK_V41_HC_*_SM90 (patch 0011)
NAMES = {0: "terminate", 10: "begin_task_graph", 101: "embedding", 111: "argmax_reduce", 118: "silu_mul",
         154: "rmsnorm", 155: "linear_swapAB",
         165: "v41_router_topk", 166: "v41_inverse_rope", 167: "v41_sparse_mla_split", 168: "v41_sparse_mla_merge",
         169: "v41_index_logits", 170: "v41_index_topk", 171: "v41_swa_kv_store", 172: "v41_kv_gather",
         173: "v41_index_q_prep", 174: "v41_index_k_store", 175: "v41_kv_compress", 176: "v41_linear_packed",
         177: "v41_moe_packed", 178: "v41_argmax_slots", 179: "v41_engram_hash", 180: "v41_engram_gather_host",
         181: "v41_engram_gate", 182: "v41_dspark_features", 183: "v41_dspark_confidence", 184: "v41_dspark_golden",
         185: "v41_hc_expand", 186: "v41_hc_pre_apply", 187: "v41_hc_prenorm", 188: "v41_hc_mixes", 189: "v41_hc_post",
         190: "v41_engram_ngram", 191: "v41_linear_packed_norm",
         192: "v41_dspark_accept", 193: "v41_dspark_collect", 194: "v41_prefetch", 195: "v41_dspark_conf_cap",
         259: "argmax_partial",
         261: "moe_mul_sum_add", 273: "mtp_token_scatter", 302: "nvshmem_tile_allreduce",
         303: "nvshmem_oneshot_allreduce",
         232: "copy (W4A8_DIAG_LOCAL_ALLREDUCE)"}


def _width(t: dict[str, Any]) -> int:
    return t["dims"][-1]


def task_name(task: dict[str, Any]) -> str:
    """The task's kind: NAMES, with the fused forms that share a task type named by their operands (the json carries
    no params): pre_apply with a norm weight (patch 0021); post with the next pre_apply [and its norm] (0022);
    prenorm as one K slice of G, its mixes plus a sum of squares (0023); split_mixes from those partials (0023) and
    with Sinkhorn on its comb, which takes the sinkhorn op's name (0034); experts_w2 + shared_w2 + combine (0031); the
    oneshot allreduce with the hc_post in its tiles and that post's norm on its own (0044); the oneshot argmax exchange with
    a Markov step's unpack, reduce and next embed in its tail (0048)."""
    t, ins, outs = task["task_type"], task["inputs"] or [], task["outputs"] or []
    kind = NAMES.get(t, f"type {t}")
    if t == 186 and len(ins) == 3:
        return "v41_hc_pre_apply_norm"
    if t == 189 and len(ins) > 4:
        return "v41_hc_post_pre_apply" + ("_norm" if len(ins) == 6 else "")
    if t == 187 and any((2 + h) * h + 1 == _width(outs[0]) for h in range(1, 17)):
        return "v41_hc_prenorm_partial"
    if t == 188:
        if len(outs) == 1:
            return "v41_hc_sinkhorn"
        hc = round(_width(outs[2]) ** 0.5)
        kind = "v41_hc_split_partial" if _width(ins[0]) != (2 + hc) * hc else "v41_hc_split_mixes"
        return kind + ("_sinkhorn" if "_hc_sinkhorn_" in outs[2]["base_ptr"] else "")
    if t == 177 and len(ins) == 8:
        return "v41_moe_w2_combine"
    if t == 189 and len(ins) == 2:
        return "v41_hc_norm"
    if t == 303 and len(ins) == 6:
        return "nvshmem_oneshot_allreduce_hc_post"
    if t == 303 and len(ins) == 3:
        return "nvshmem_oneshot_argmax_step"
    return kind


def index(event: int) -> int:
    return event & 0xFFFFFFFF


class Rank:
    def __init__(self, path: Path) -> None:
        g = json.loads(path.read_text())
        self.path, self.tasks, self.events = path, g["all_tasks"], g["all_events"]
        self.rank = int(re.search(r"rank(\d+)\.json$", path.name)[1])
        self.triggers: dict[int, list[int]] = defaultdict(list)  # event -> tasks that trigger it
        for t, task in enumerate(self.tasks):
            if task["trigger_event"] != INVALID:
                self.triggers[index(task["trigger_event"])].append(t)
        self.allreduces = [t for t, task in enumerate(self.tasks) if task["task_type"] in ALLREDUCE]

    def label(self, t: int) -> str:
        task = self.tasks[t]
        kind = task_name(task)
        out = ",".join(o["base_ptr"] for o in task["outputs"] or []) or "-"
        return f"rank {self.rank} task {t} ({kind} -> {out})"

    def dependent(self, t: int) -> int | None:
        e = self.tasks[t]["dependent_event"]
        return None if e == INVALID else index(e)


def check_triggers(ranks: list[Rank]) -> str | None:
    for r in ranks:
        for e, event in enumerate(r.events):
            if event["event_type"] == TERMINATION:
                continue
            got = len(r.triggers.get(e, []))
            if got != event["num_triggers"]:
                tasks = ", ".join(r.label(t) for t in r.triggers.get(e, [])[:4]) or "none"
                return (f"rank {r.rank} event {e} (type {event['event_type']}) needs {event['num_triggers']} triggers, "
                        f"{got} tasks trigger it: {tasks}")
        for t, task in enumerate(r.tasks):
            for key in ("trigger_event", "dependent_event"):
                if task[key] != INVALID and task[key] & NVSHMEM_TAG:
                    return f"{r.label(t)} {key} {task[key]:#x} is an NVSHMEM event; the audit models local events"
    return None


def check_allreduce(ranks: list[Rank]) -> str | None:
    counts = [len(r.allreduces) for r in ranks]
    if len(set(counts)) > 1:
        return f"allreduce tasks per rank {counts}: a rank would wait for a peer that never arrives"
    for k in range(counts[0]):
        dims = {tuple(r.tasks[r.allreduces[k]]["inputs"][0]["dims"]) for r in ranks}
        if len(dims) > 1:
            return f"allreduce #{k}: input dims differ across ranks {sorted(dims)}"
    return None


def _overlap(a: dict, b: dict) -> bool:
    """Whether two tensor views of one buffer may touch the same elements (bounding ranges)."""
    def span(v: dict) -> tuple[int, int]:
        hi = v["offset"] + sum((d - 1) * s for d, s in zip(v["dims"], v["strides"], strict=True))
        return v["offset"], hi
    (alo, ahi), (blo, bhi) = span(a), span(b)
    return alo <= bhi and blo <= ahi


def check_hc(ranks: list[Rank]) -> tuple[str | None, int]:
    checked = 0
    for r in ranks:
        writers: dict[str, list[tuple[int, dict]]] = defaultdict(list)
        for t, task in enumerate(r.tasks):
            for o in task["outputs"] or []:
                writers[o["base_ptr"]].append((t, o))
        for t, task in enumerate(r.tasks):
            if task["task_type"] not in HC_TYPES:
                continue
            checked += 1
            need = {w for i in task["inputs"] or [] for w, o in writers.get(i["base_ptr"], ())
                    if w < t and _overlap(i, o)}
            if not need:
                continue
            seen, todo = set(), deque([t])  # every task t transitively waits on
            lo = min(need)
            while todo and not need <= seen:
                e = r.dependent(todo.popleft())
                for u in r.triggers.get(e, []) if e is not None else []:
                    if u not in seen and u >= lo:
                        seen.add(u)
                        todo.append(u)
            missing = sorted(need - seen)
            if missing:
                return f"{r.label(t)} reads what {r.label(missing[0])} writes without waiting on it", checked
    return None, checked


def check_writes(ranks: list[Rank]) -> tuple[str | None, str]:
    """(why, what was checked): the first rank's buffers that tasks read and nothing writes, with their first reader."""
    checked = []
    for r in ranks:
        cu = r.path.with_name(f"test_rank{r.rank}.cu")
        if not cu.exists():
            return None, f"skipped, no {cu.name} beside the graph"
        text = cu.read_text()
        allocated = set(re.findall(r"cudaMalloc\(&(\w+)", text)) | set(re.findall(r"(\w+) = nvshmem_malloc\(", text))
        filled = set(re.findall(r"cudaMem(?:cpy|set)\w*\((?:reinterpret_cast<void \*>\()?(\w+)", text))
        written = {o["base_ptr"] for task in r.tasks for o in task["outputs"] or []}
        readers: dict[str, int] = {}
        for t, task in enumerate(r.tasks):
            for i in task["inputs"] or []:
                readers.setdefault(i["base_ptr"], t)
        unwritten = sorted((t, name) for name, t in readers.items()
                           if name in allocated and name not in filled and name not in written)
        if unwritten:
            return (f"rank {r.rank}: {len(unwritten)} allocated buffer(s) read and never written: "
                    + "; ".join(f"{name} (first read by {r.label(t)})" for t, name in unwritten[:3])), ""
        checked.append(sum(name in allocated for name in readers))
    return None, f"{sum(checked)} allocated buffers read over {len(ranks)} rank(s), each written by a task"


def simulate(ranks: list[Rank], workers: int, stuck: tuple[int, int] | None = None,
             counters: dict[int, list[int]] | None = None) -> str | None:
    """One iteration of every rank's LAUNCH_DEPENDENT_TASKS range, all ranks at once. `stuck` (rank, task): that task
    starts and never finishes, as a hung task would; `counters` then receives each rank's event counters."""
    state = []
    for r in ranks:
        launch = [e for e in r.events if e["event_type"] == LAUNCH_DEPENDENT]
        if len(launch) != 1:
            return f"rank {r.rank}: {len(launch)} EVENT_LAUNCH_DEPENDENT_TASKS events, the audit models one"
        first, last = launch[0]["first_task_id"], launch[0]["last_task_id"]
        queues = [deque(range(first + w, last, workers)) for w in range(workers)]
        state.append({"queues": queues, "count": Counter(), "arrived": set(), "left": last - first,
                      "order": {t: k for k, t in enumerate(r.allreduces)}})
    done_ar: set[int] = set()
    progress = True
    while progress:
        progress = False
        for r, s in zip(ranks, state, strict=True):
            for q in s["queues"]:
                while q:
                    t = q[0]
                    e = r.dependent(t)
                    if e is not None and s["count"][e] < r.events[e]["num_triggers"]:
                        break
                    if stuck == (r.rank, t):
                        break
                    k = s["order"].get(t)
                    if k is not None and k not in done_ar:
                        s["arrived"].add(k)
                        if all(k in o["arrived"] for o in state):
                            done_ar.add(k)
                        else:
                            break
                    q.popleft()
                    s["left"] -= 1
                    if r.tasks[t]["trigger_event"] != INVALID:
                        s["count"][index(r.tasks[t]["trigger_event"])] += 1
                    progress = True
    if counters is not None:
        for r, s in zip(ranks, state, strict=True):
            counters[r.rank] = [s["count"][e] for e in range(len(r.events))]
    if all(s["left"] == 0 for s in state):
        return None
    # the stuck task with the lowest position, and why
    r, s = min(((r, s) for r, s in zip(ranks, state, strict=True) if s["left"]),
               key=lambda rs: min(q[0] for q in rs[1]["queues"] if q))
    t = min(q[0] for q in s["queues"] if q)
    e = r.dependent(t)
    k = s["order"].get(t)
    if e is not None and s["count"][e] < r.events[e]["num_triggers"]:
        pending = [u for u in r.triggers.get(e, []) if any(u in q for q in s["queues"])]
        blockers = []
        for u in pending[:3]:
            q = next(q for q in s["queues"] if u in q)
            blockers.append(f"{r.label(u)} queued behind {r.label(q[0])}")
        return (f"{r.label(t)} waits on event {e}: {s['count'][e]} of {r.events[e]['num_triggers']} triggers; "
                f"pending {len(pending)}: " + "; ".join(blockers))
    if k is not None:
        absent = [o for o, rr in zip(state, ranks, strict=True) if k not in o["arrived"]]
        return (f"{r.label(t)} is allreduce #{k}; ranks {[rr.rank for rr, o in zip(ranks, state) if o in absent]} "
                "never reach it")
    return f"{r.label(t)} is stuck with its dependency met (audit model gap)"


def critical_path(r: Rank) -> list[int]:
    """The longest chain of tasks, each waiting on the event its predecessor triggers; its first task waits on
    nothing (or on an event no task triggers)."""
    depth = [0] * len(r.tasks)
    via: list[int | None] = [None] * len(r.tasks)
    best: dict[int, int] = {}  # event -> its deepest trigger so far
    pending = Counter({e: len(ts) for e, ts in r.triggers.items()})
    for t in range(len(r.tasks)):
        e = r.dependent(t)
        if e is not None and e in r.triggers:
            if pending[e]:
                raise ValueError(f"{r.label(t)} waits on event {e}, triggered by a later task {r.triggers[e][-1]}")
            via[t] = best[e]
            depth[t] = depth[best[e]] + 1
        f = r.tasks[t]["trigger_event"]
        if f != INVALID:
            f = index(f)
            if f not in best or depth[t] > depth[best[f]]:
                best[f] = t
            pending[f] -= 1
    t: int | None = max(range(len(r.tasks)), key=depth.__getitem__)
    path = []
    while t is not None:
        path.append(t)
        t = via[t]
    return path[::-1]


def _short(r: Rank, t: int) -> str:
    """A task's op without its layer: kind -> output name with the opN_ prefix dropped."""
    task = r.tasks[t]
    out = ",".join(re.sub(r"^op\d+_", "", o["base_ptr"]) for o in task["outputs"] or []) or "-"
    return f"{task_name(task)} -> {out}"


def _producers(r: Rank, e: int) -> str:
    kinds = Counter(_short(r, t) for t in r.triggers.get(e, []))
    return ", ".join(f"{k} x{n}" for k, n in kinds.most_common())


def _root(r: Rank, e: int, done: set[int]) -> int:
    """The unfired event at the head of the chain behind event e: while a task that triggers it waits itself on an
    unfired event, follow that one. The returned event's triggers have their dependencies met, so they are running (or
    queued behind their worker's earlier tasks): that is where the time goes."""
    seen = set()
    while e not in seen:
        seen.add(e)
        waiting = [d for t in r.triggers.get(e, []) if (d := r.dependent(t)) is not None and d not in done]
        if not waiting:
            return e
        e = min(waiting)
    return e


def positions(r: Rank, counters: list[int], workers: int) -> tuple[int, set[int], list[tuple[int | None, int | None]]]:
    """Where each worker of rank `r` is, from a snapshot of its event counters: (iteration, fired events, per worker
    (lower, blocked)). `lower` is its queue's first task whose trigger event has not fired: the worker has not
    finished it, or finished it while another trigger of a joined event (num_triggers > 1) is still out, so it is a
    lower bound. `blocked` is its queue's first task whose dependent event has not fired: the worker cannot start it,
    so it is at or before it; None when no task left in the queue waits. A worker runs its queue in order (module
    docstring), so it is between the two."""
    need = {e: ev["num_triggers"] for e, ev in enumerate(r.events) if ev["num_triggers"] > 0 and e in r.triggers}
    iteration = 1 + min(counters[e] // n for e, n in need.items())
    done = {e for e, n in need.items() if counters[e] >= n * iteration}
    (launch,) = [e for e in r.events if e["event_type"] == LAUNCH_DEPENDENT]
    first, last = launch["first_task_id"], launch["last_task_id"]
    at = []
    for w in range(workers):
        queue = range(first + w, last, workers)
        lower = next((t for t in queue
                      if r.tasks[t]["trigger_event"] != INVALID and index(r.tasks[t]["trigger_event"]) not in done), None)
        blocked = next((t for t in queue if (e := r.dependent(t)) is not None and e not in done), None)
        at.append((lower, blocked))
    return iteration, done, at


def diagnose(r: Rank, counters: list[int], workers: int) -> list[str]:
    """What the workers of rank `r` wait for, from a snapshot of its event counters (the watchdog's device read). Each
    group of workers blocked at the same task kind is one line, with the event it waits for and the tasks that
    trigger that event: a hung task shows as the producer many workers wait on. Workers no task of whose queue waits
    are running, at or after their lower bound (positions). The earliest first."""
    iteration, done, at = positions(r, counters, workers)
    need = {e: ev["num_triggers"] for e, ev in enumerate(r.events) if ev["num_triggers"] > 0 and e in r.triggers}
    blocked: dict[int, list[int]] = defaultdict(list)
    running: dict[str, list[int]] = defaultdict(list)
    idle = 0
    for lower, b in at:
        if b is not None:
            blocked[r.dependent(b)].append(b)
        elif lower is not None:
            running[_short(r, lower)].append(lower)
        else:
            idle += 1
    lines = [f"WATCHDOG rank {r.rank}: iteration {iteration}, {len(done)} of {len(need)} events complete; "
             f"{idle} of {workers} workers past the iteration's tasks"]
    for e, tasks in sorted(blocked.items(), key=lambda kv: min(kv[1])):
        root = _root(r, e, done)
        lines.append(f"WATCHDOG rank {r.rank}: {len(tasks)} workers blocked at {r.label(min(tasks))}: event {e} "
                     f"({counters[e]} of {need[e] * iteration}) waits for {_producers(r, e)}"
                     + ("" if root == e else f"; at the head of that chain, event {root} waits for "
                        f"{_producers(r, root)} (first {r.label(r.triggers[root][0])})"))
    for op, tasks in sorted(running.items(), key=lambda kv: min(kv[1])):
        lines.append(f"WATCHDOG rank {r.rank}: {len(tasks)} workers running, at or after {op} (tasks "
                     f"{min(tasks)}..{max(tasks)}), no unmet dependency left in their queues")
    return lines


def profile(r: Rank, readings: list[list[int]], workers: int) -> list[str]:
    """Where the workers of rank `r` wait, over many snapshots (the watchdog's readings of one launch): worker-samples
    per producer kind at the head of the chain each blocked worker waits behind (_root), layers merged; workers with
    nothing to wait for count as running."""
    waits: Counter[str] = Counter()
    for counters in readings:
        _, done, at = positions(r, counters, workers)
        for _, b in at:
            waits["running (no unmet dependency)" if b is None else _producers(r, _root(r, r.dependent(b), done))] += 1
    total = sum(waits.values())
    return [f"WATCHDOG-PROFILE rank {r.rank}: {n} of {total} worker-samples ({100 * n / total:.1f}%) wait for {k}"
            for k, n in waits.most_common()]


def readings_of(dump: Any) -> list[list[int]]:
    """A watchdog dump's readings, oldest first: {rank: [{"t": s, "counters": [...]}, ...]} or the one-reading
    {rank: [...]} of bb84cd9."""
    return [x["counters"] for x in dump] if dump and isinstance(dump[0], dict) else [dump]


def load(paths: list[Path]) -> list[Rank]:
    files = []
    for p in paths:
        files += sorted(p.glob("**/task_graph_rank*.json")) if p.is_dir() else [p]
    ranks = sorted((Rank(f) for f in files), key=lambda r: r.rank)
    if len({r.rank for r in ranks}) != len(ranks):
        raise ValueError(f"two graphs for one rank among {[str(f) for f in files]}")
    return ranks


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("graphs", nargs="+", type=Path)
    p.add_argument("--workers", type=int, default=128, help="worker CTAs (get_configurations_from_gpu: 128 on H200)")
    p.add_argument("--counters", type=Path, metavar="JSON",
                   help="a watchdog dump (watchdog_rank<N>.json): what each rank's workers wait for at its last "
                   "reading, and a profile over all its readings; no audit")
    p.add_argument("--critical-path", action="store_true", help="the longest dependency chain per rank (the hop "
                   "count fusions report); no audit")
    p.add_argument("--stall", metavar="RANK:TASK", help="simulate TASK on RANK never finishing, then print the "
                   "watchdog's reading of the counters it leaves (the watchdog, offline)")
    a = p.parse_args(argv)
    try:
        ranks = load(a.graphs)
        if a.critical_path:
            longest = None
            for r in ranks:
                path = critical_path(r)
                single = sum(r.events[r.dependent(t)]["num_triggers"] == 1 for t in path[1:])
                kinds = Counter(task_name(r.tasks[t]) for t in path)
                print(f"CRITICAL-PATH rank {r.rank}: {len(path)} hops, {single} single-task events; "
                      + ", ".join(f"{k} x{n}" for k, n in kinds.most_common()))
                if longest is None or len(path) > longest[0]:
                    longest = (len(path), single, r)
            n, single, r = longest
            print(f"CRITICAL-PATH: {n} hops, {single} single-task events; {len(r.tasks)} tasks, {len(r.events)} "
                  f"events (rank {r.rank})")
            return 0
        if a.counters or a.stall:
            if a.counters:
                readings = {int(k): readings_of(v) for k, v in json.loads(a.counters.read_text()).items()}
                for r in ranks:
                    if r.rank in readings:
                        for line in diagnose(r, readings[r.rank][-1], a.workers) + (
                                profile(r, readings[r.rank], a.workers) if len(readings[r.rank]) > 1 else []):
                            print(line)
                return 0
            else:
                rank, task = (int(x) for x in a.stall.split(":"))
                counters = {}
                print(f"EVENT-AUDIT stall {ranks[rank].label(task)}: {simulate(ranks, a.workers, (rank, task), counters)}")
            for r in ranks:
                for line in diagnose(r, counters[r.rank], a.workers):
                    print(line)
            return 0
        print(f"EVENT-AUDIT ranks {[r.rank for r in ranks]}: {len(ranks[0].tasks)} tasks, {len(ranks[0].events)} "
              f"events, {len(ranks[0].allreduces)} allreduce tasks per rank (rank 0); {a.workers} workers")
        failed = None
        for name, check in (("triggers", lambda: check_triggers(ranks)), ("allreduce", lambda: check_allreduce(ranks)),
                            ("hc", lambda: check_hc(ranks)), ("writes", lambda: check_writes(ranks)),
                            ("schedule", lambda: simulate(ranks, a.workers))):
            why = check()
            extra = ""
            if name == "hc":
                why, n = why
                extra = f" ({n} hc tasks)"
            elif name == "writes":
                why, what = why
                extra = f" ({what})" if what else ""
            print(f"EVENT-AUDIT {name}: {'ok' if why is None else 'FAIL'}{extra}{'' if why is None else ': ' + why}")
            failed = failed or (None if why is None else f"{name}: {why}")
    except Exception as exc:  # one verdict line, whatever failed
        print(f"EVENT-AUDIT: FAIL {type(exc).__name__}: {exc}")
        return 1
    print("EVENT-AUDIT: PASS" if failed is None else f"EVENT-AUDIT: FAIL {failed}")
    return 0 if failed is None else 1


if __name__ == "__main__":
    sys.exit(main())
