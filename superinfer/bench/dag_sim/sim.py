# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Trace-driven what-if replay of the verify and post-forward CUDA graphs.

Input: extract.py's npz (per rank, launch and graph node: measured start/end)
and the graph's edges. The replay walks the DAG in topological order on all
ranks at once and re-times every node from its predecessors:

  base   = latest end over the node's predecessors (event nodes: pass-through)
  lambda = start - base          (launch latency; < 0 = PDL early start)
  work   = end - max(start, base)  (time after the node could run; a PDL
                                    dependent's early-start time is waiting)
  plain node:      end' = base' + max(lambda, 0) + f(work)
  collective node: end' = T' + f(end - T), T = max over ranks of
                   max(start, base); the latest-arriving rank releases all
                   ranks (Lamport mHC collector, one-shot all-reduce, NCCL
                   all-gather: see COLLECTIVE)

lambda, work and end - T are MEASURED per rank and launch; f is the what-if
(scale, subtract, remove). Unmodified, the replay reproduces every measured
node end exactly (validate.py checks it). Limits:

- no SM co-residency, cache or bandwidth model: a node's time changes only by
  its own f, never because a neighbour got faster or slower;
- PDL edges are full dependencies on the primary's end, with the measured
  early-start offset (the early part counts as waiting, not work);
- graph topology and launch gaps are those of run 27; untraced event nodes
  have zero duration;
- collectives sync on arrival only; their post-arrival time is per rank as
  measured (scaled by f when matched).
"""

from dataclasses import dataclass, field

import numpy as np
import regex as re

COLLECTIVE = re.compile(
    r"kernel_cutlass_kernel_vllmmode_25|ncclDevKernel|oneshotAllreduceFusionKernel"
)
ROLES = ("target_verify_b1_k5", "draft_post_forward")


@dataclass
class Graph:
    names: np.ndarray
    traced: np.ndarray  # [node] bool
    preds: list  # node -> list of predecessor indices
    order: list  # topological order
    start: np.ndarray  # [rank, launch, node] ns, float
    end: np.ndarray
    collective: np.ndarray  # [node] bool
    lam: np.ndarray = field(init=False)
    work: np.ndarray = field(init=False)
    post: np.ndarray = field(init=False)  # collectives: end - T
    bad_collective: int = field(init=False, default=0)

    def __post_init__(self):
        shape = self.start.shape
        self.lam = np.zeros(shape)
        self.work = np.zeros(shape)
        self.post = np.full(shape, np.nan)
        end = self.end.copy()
        for i in self.order:
            base = self._base(end, i, self.start[:, :, i])
            if not self.traced[i]:
                end[:, :, i] = base
                continue
            s, e = self.start[:, :, i], self.end[:, :, i]
            self.lam[:, :, i] = s - base
            ready = np.maximum(s, base)
            self.work[:, :, i] = e - ready
            if self.collective[i]:
                t = ready.max(0, keepdims=True)
                post = e - t
                ok = (post >= 0).all(0)
                self.bad_collective += int((~ok).sum())
                self.post[:, :, i] = np.where(ok, post, np.nan)

    def _base(self, end, i, fallback):
        p = self.preds[i]
        if not p:
            return fallback
        return end[:, :, p].max(2)

    def replay(self, f=None, lam=None, work=None, post=None, root=None):
        """Re-time the graph. f(node, work) -> new work for the what-if;
        lam / work / post / root ([rank, launch, node] or broadcastable)
        replace the measured launch latencies, works, collective post-arrival
        times and root-node starts. Returns new end times and the span per
        rank and launch."""
        lam = self.lam if lam is None else lam
        work = self.work if work is None else work
        post = self.post if post is None else post
        root = self.start if root is None else root
        shape = np.broadcast_shapes(lam.shape, work.shape)
        end = np.zeros(shape)
        new_start = np.zeros(shape)
        for i in self.order:
            base = self._base(end, i, np.broadcast_to(root[:, :, i], shape[:2]))
            if not self.traced[i]:
                end[:, :, i] = base
                new_start[:, :, i] = base
                continue
            w = work[:, :, i] if f is None else f(i, work[:, :, i])
            ready = base + np.maximum(lam[:, :, i], 0)
            new_start[:, :, i] = base + lam[:, :, i]
            p = post[:, :, i]
            if self.collective[i] and not np.isnan(p).any():
                t = ready.max(0, keepdims=True)
                end[:, :, i] = t + (p if f is None else f(i, p))
            else:
                end[:, :, i] = ready + w
        traced = self.traced
        span = end[:, :, traced].max(2) - new_start[:, :, traced].min(2)
        return end, span

    def measured_span(self):
        t = self.traced
        return self.end[:, :, t].max(2) - self.start[:, :, t].min(2)


def load(path, first_launch=1):
    d = np.load(path)
    names, edges = d["names"], d["edges"]
    n = len(names)
    preds = [[] for _ in range(n)]
    succ = [[] for _ in range(n)]
    for a, b, _ in edges:
        preds[b].append(int(a))
        succ[a].append(int(b))
    indeg = [len(p) for p in preds]
    order, ready = [], [i for i in range(n) if indeg[i] == 0]
    while ready:
        i = ready.pop()
        order.append(i)
        for j in succ[i]:
            indeg[j] -= 1
            if indeg[j] == 0:
                ready.append(j)
    assert len(order) == n, "graph has a cycle"
    start = d["start"][:, first_launch:].astype(float)
    end = d["end"][:, first_launch:].astype(float)
    traced = start[0, 0] > 0
    collective = np.array([bool(COLLECTIVE.search(str(x))) for x in names])
    return Graph(names, traced, preds, order, start, end, collective)


def match(graph, pattern):
    rx = re.compile(pattern)
    return np.array([bool(rx.search(str(x))) for x in graph.names])


def scaler(graph, pattern, factor=1.0, minus_ns=0.0):
    """F for replay(): matched nodes' work -> max(0, work * factor - minus)."""
    hit = match(graph, pattern)

    def f(i, work):
        return np.maximum(work * factor - minus_ns, 0.0) if hit[i] else work

    return f
