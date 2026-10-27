"""EVENT-AUDIT: can a compiled MPK task graph run to its end? Offline, over the task_graph_rank*.json files.

    python -m superinfer.mpk.adapters.mirage.event_audit GRAPH [GRAPH ...] [--workers 128]

GRAPH is a task_graph_rank<N>.json (the persistent kernel's input, written by the compile next to test_rank<N>.cu), or
a directory holding them; all ranks of one run are audited together. The model is the runtime's
(runtime/include/mirage/persistent_kernel/persistent_kernel.cuh):

- event e fires when num_triggers[e] tasks with trigger_event e have finished (execute_worker, `count + 1 ==
  num_triggers * iteration`); a task with dependent_event e waits for that before it starts;
- the EVENT_LAUNCH_DEPENDENT_TASKS event hands its task range to the workers round-robin (execute_scheduler: position
  first + i * workers + j goes to worker j), and a worker runs its queue in order, so a task also waits for the one
  `workers` positions before it;
- TASK_NVSHMEM_TILE_ALLREDUCE blocks inside the task until the same allreduce (by its order among the rank's
  allreduce tasks) has started on every rank.

Checks, each printed as one line:
- triggers: every event has exactly num_triggers tasks that trigger it (the termination event excepted);
- allreduce: every rank has the same number of allreduce tasks, each the same width;
- hc: every input of the hc tasks (TaskType 185-189) is written, if at all earlier, by a task the hc task waits on
  (transitively), so it never reads a buffer before its producer finished;
- schedule: one iteration simulated on all ranks at once; every task finishes.
`EVENT-AUDIT: PASS` or `EVENT-AUDIT: FAIL <check>: <the first unsatisfiable event or stuck task, with its tasks>`.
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
ALLREDUCE = 302  # TASK_NVSHMEM_TILE_ALLREDUCE
HC_TYPES = range(185, 190)  # TASK_V41_HC_*_SM90 (patch 0011)
NAMES = {101: "embedding", 111: "argmax_reduce", 118: "silu_mul", 154: "rmsnorm", 155: "linear_swapAB",
         176: "v41_linear_packed", 177: "v41_moe_packed", 185: "v41_hc_expand", 186: "v41_hc_pre_apply",
         187: "v41_hc_prenorm", 188: "v41_hc_mixes", 189: "v41_hc_post", 259: "argmax_partial",
         261: "moe_mul_sum_add", 302: "nvshmem_tile_allreduce",
         232: "copy (W4A8_DIAG_LOCAL_ALLREDUCE)"}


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
        self.allreduces = [t for t, task in enumerate(self.tasks) if task["task_type"] == ALLREDUCE]

    def label(self, t: int) -> str:
        task = self.tasks[t]
        kind = NAMES.get(task["task_type"], f"type {task['task_type']}")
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


def diagnose(r: Rank, counters: list[int], workers: int) -> list[str]:
    """What each worker of rank `r` is at, from a snapshot of its event counters (the watchdog's device read): its
    queue's first task whose trigger event is incomplete. That task either waits on its dependent event (named, with
    its count) or has its dependency met, so a worker is in it or just past it: a hung task shows as the place many
    workers stop. One line per group, the earliest first."""
    need = {e: ev["num_triggers"] for e, ev in enumerate(r.events) if ev["num_triggers"] > 0 and e in r.triggers}
    iteration = 1 + min(counters[e] // n for e, n in need.items())
    done = {e for e, n in need.items() if counters[e] >= n * iteration}
    (launch,) = [e for e in r.events if e["event_type"] == LAUNCH_DEPENDENT]
    first, last = launch["first_task_id"], launch["last_task_id"]
    inside: dict[tuple[int, str], list[int]] = defaultdict(list)
    waiting: dict[int, list[int]] = defaultdict(list)
    idle = 0
    for w in range(workers):
        head = next((t for t in range(first + w, last, workers)
                     if r.tasks[t]["trigger_event"] != INVALID and index(r.tasks[t]["trigger_event"]) not in done),
                    None)
        if head is None:
            idle += 1
            continue
        e = r.dependent(head)
        if e is not None and e not in done:
            waiting[e].append(head)
        else:
            task = r.tasks[head]
            out = ",".join(o["base_ptr"] for o in task["outputs"] or []) or "-"
            inside[(task["task_type"], out)].append(head)
    lines = [f"WATCHDOG rank {r.rank}: iteration {iteration}, {len(done)} of {len(need)} events complete; "
             f"{idle} of {workers} workers past the iteration's tasks"]
    for (kind, out), tasks in sorted(inside.items(), key=lambda kv: min(kv[1])):
        lines.append(f"WATCHDOG rank {r.rank}: {len(tasks)} workers at {NAMES.get(kind, f'type {kind}')} -> {out} "
                     f"(tasks {min(tasks)}..{max(tasks)}), dependency met: in it or just past it")
    for e, tasks in sorted(waiting.items(), key=lambda kv: min(kv[1])):
        pending = [t for t in r.triggers[e]][:1]
        lines.append(f"WATCHDOG rank {r.rank}: {len(tasks)} workers wait on event {e} ({counters[e]} of "
                     f"{need[e] * iteration}), first {r.label(min(tasks))}; it is triggered by "
                     f"{r.label(pending[0]) if pending else 'no task'}")
    return lines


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
                   help="a watchdog dump ({rank: event counters}): print what each rank's workers are at, no audit")
    p.add_argument("--stall", metavar="RANK:TASK", help="simulate TASK on RANK never finishing, then print the "
                   "watchdog's reading of the counters it leaves (the watchdog, offline)")
    a = p.parse_args(argv)
    try:
        ranks = load(a.graphs)
        if a.counters or a.stall:
            if a.counters:
                counters = {int(k): v for k, v in json.loads(a.counters.read_text()).items()}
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
                            ("hc", lambda: check_hc(ranks)), ("schedule", lambda: simulate(ranks, a.workers))):
            why = check()
            extra = ""
            if name == "hc":
                why, n = why
                extra = f" ({n} hc tasks)"
            print(f"EVENT-AUDIT {name}: {'ok' if why is None else 'FAIL'}{extra}{'' if why is None else ': ' + why}")
            failed = failed or (None if why is None else f"{name}: {why}")
    except Exception as exc:  # one verdict line, whatever failed
        print(f"EVENT-AUDIT: FAIL {type(exc).__name__}: {exc}")
        return 1
    print("EVENT-AUDIT: PASS" if failed is None else f"EVENT-AUDIT: FAIL {failed}")
    return 0 if failed is None else 1


if __name__ == "__main__":
    sys.exit(main())
