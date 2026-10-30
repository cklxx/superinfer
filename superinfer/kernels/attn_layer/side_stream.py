# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fork/join for an indexer layer: main(A) || side(K), join, main(B).

K is enqueued on ``stream`` before A on the current stream, so its CTAs are
queued first; B runs after the current stream waits for K. Graph-capturable
(the side stream rejoins before B), via vLLM's ``execute_in_parallel``.

Contract: K writes only caller-owned persistent buffers and allocates nothing;
A does not read what K writes; B may read both. With ``stream=None`` or under a
breakable CUDA graph capture, A, K and B run in order on the current stream.

A and K share SMs only if their shared-memory carveouts match: a small-carveout
CTA blocks its TPC partner from a large-smem CTA. So a kernel that waits on the
other's CTAs (spins, counters) can hang unless both set
cudaFuncAttributePreferredSharedMemoryCarveout to cudaSharedmemCarveoutMaxShared.
"""

from collections.abc import Callable
from typing import Any

import torch

from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphCapture
from vllm.utils.multi_stream_utils import execute_in_parallel


def fork_join(
    a: Callable[[], Any],
    k: Callable[[], Any],
    b: Callable[[], Any],
    stream: torch.cuda.Stream | None,
    start: torch.cuda.Event,
    done: torch.cuda.Event,
) -> Any:
    """Run A and K concurrently, then B; returns B's result."""
    enable = stream is not None and not BreakableCUDAGraphCapture.is_active()
    execute_in_parallel(a, [k], start, [done], [stream], enable=enable)
    return b()
