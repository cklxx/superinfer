# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA graphs of the device half of a decode step's input preparation
(SUPERINFER_DECODE_PREP_GRAPH, default off).

On a uniform FULL-graph decode step, ``prepare_inputs`` and ``prepare_attn``
launch a fixed run of small kernels (expanded index mapping, positions and
seq_lens, input ids and logits indices, block tables, slot mappings), each one
an eager launch gap at small batch sizes. With the packed upload of
SUPERINFER_DECODE_PREP_LITE every input they read sits at a persistent address,
so the run is captured once per key and replayed. The key holds the batch
shape and the address of every input that can move, including the rotating
host-mapped buffers, so a moved buffer captures a new graph instead of
replaying a stale one. The first step of a key runs eagerly (it compiles the
kernels), the second captures, later ones replay. Outputs the run allocates
live in the graphs' private pool and are rewritten in place by each replay.

SUPERINFER_DECODE_PREP_GRAPH_CHECK=N: the first N replays also run the eager
sequence and compare every output and watched buffer with the replay's,
bitwise (a host sync per checked step; validation only).
"""

import os
from collections.abc import Callable, Hashable, Iterable, Iterator
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)


def _tensors(x: Any) -> Iterator[torch.Tensor]:
    if isinstance(x, torch.Tensor):
        yield x
    elif isinstance(x, (tuple, list)):
        for v in x:
            yield from _tensors(v)
    elif isinstance(x, dict):
        for v in x.values():
            yield from _tensors(v)


class DecodePrepGraphs:
    MAX_GRAPHS = 64

    def __init__(self) -> None:
        self.graphs: dict[Hashable, tuple[torch.cuda.CUDAGraph, Any]] = {}
        self.warmed_up: set[Hashable] = set()
        self.pool: Any = None
        self.checks_left = int(
            os.environ.get("SUPERINFER_DECODE_PREP_GRAPH_CHECK", "0")
        )
        self.checked = self.mismatched = 0

    def run(
        self, key: Hashable, fn: Callable[[], Any], watch: Iterable[torch.Tensor] = ()
    ) -> Any:
        """Run ``fn`` eagerly (first step of a key, or past the graph limit),
        capture it (second step), or replay its graph. ``watch``: buffers ``fn``
        writes besides its outputs, compared by the check."""
        entry = self.graphs.get(key)
        if entry is None:
            if key not in self.warmed_up:
                if len(self.warmed_up) < self.MAX_GRAPHS:
                    self.warmed_up.add(key)
                else:
                    logger.warning_once(
                        "Over %d decode-prep keys; new ones run eagerly.",
                        self.MAX_GRAPHS,
                    )
                return fn()
            if self.pool is None:
                self.pool = current_platform.graph_pool_handle()
            graph = torch.cuda.CUDAGraph()
            # Captured on torch's side stream (the step may run on the default
            # stream, which cannot capture) while other threads may use CUDA.
            with torch.cuda.graph(
                graph, pool=self.pool, capture_error_mode="thread_local"
            ):
                outputs = fn()
            entry = self.graphs[key] = (graph, outputs)
            logger.info_once(
                "SUPERINFER_DECODE_PREP_GRAPH live: decode input preparation "
                "replays a CUDA graph."
            )
        graph, outputs = entry
        graph.replay()
        if self.checks_left > 0:
            self.checks_left -= 1
            self._check(fn, outputs, list(watch))
        return outputs

    def _check(self, fn: Callable[[], Any], outputs: Any, watch: list) -> None:
        replayed = [t.clone() for t in [*_tensors(outputs), *watch]]
        eager = [*_tensors(fn()), *watch]
        bad = [
            i
            for i, (a, b) in enumerate(zip(replayed, eager))
            if a.shape != b.shape or not torch.equal(a, b)
        ]
        self.checked += 1
        self.mismatched += bool(bad) or len(replayed) != len(eager)
        if bad or self.checks_left == 0:
            logger.info(
                "SUPERINFER_DECODE_PREP_GRAPH check: %d of %d replays bitwise vs eager"
                "%s",
                self.checked - self.mismatched,
                self.checked,
                f"; mismatched tensors {bad} of {len(replayed)}" if bad else "",
            )
