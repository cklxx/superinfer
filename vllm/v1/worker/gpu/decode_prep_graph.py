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
"""

from collections.abc import Callable, Hashable
from typing import Any

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)


class DecodePrepGraphs:
    MAX_GRAPHS = 64

    def __init__(self) -> None:
        self.graphs: dict[Hashable, tuple[torch.cuda.CUDAGraph, Any]] = {}
        self.warmed_up: set[Hashable] = set()
        self.pool: Any = None

    def run(self, key: Hashable, fn: Callable[[], Any]) -> Any:
        """Run ``fn`` eagerly (first step of a key, or past the graph limit),
        capture it (second step), or replay its graph."""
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
        return outputs
