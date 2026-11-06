# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Diagnostic ``%globaltimer`` phase stamps for the Hopper decode kernels.

Off unless ``SUPERINFER_STAMPS_DIR`` names a directory. Then the kernels of
the layers in ``SUPERINFER_STAMPS_LAYERS`` (comma-separated layer indices,
default ``10,30``) are built with stamps. Per launch, thread 0 of each CTA
writes one 64-byte record into its buffer's ring of ``RING`` launches::

    [seq, t0, t1, ..., t6]   (u64; t* in ns of %globaltimer, 0 if unused)

``seq`` is the CTA's own launch count, so the records of one launch share it.
The buffer is ``[COUNTERS | ring]``: ``max_ctas`` u32 counters (the first
``8 * max_ctas`` bytes), then ``RING * max_ctas`` records. A daemon thread per
process copies every buffer every 5 s, on its own non-blocking stream, to
``<dir>/rank<r>-<name>.npy`` (u64 ``[RING, max_ctas, 8]``).
"""

import os
import threading
import time

import numpy as np
import regex as re
import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

DIR = os.environ.get("SUPERINFER_STAMPS_DIR", "")
LAYERS = {
    int(x)
    for x in os.environ.get("SUPERINFER_STAMPS_LAYERS", "10,30").split(",")
    if x.strip()
}
# DenseFp8Gemm only: "off" (default: over 3% on SXM even at "min"), "full",
# "min" (entry, grid wait and exit: t0, t1, t6) or "sampled" (t0, t1, t2, t6 in
# the first and last CTA only).
POINTS = os.environ.get("SUPERINFER_STAMPS_POINTS", "off")
# DenseFp8Gemm seams to stamp (comma-separated ``DISPATCH`` keys), default all.
SEAMS = {x for x in os.environ.get("SUPERINFER_STAMPS_SEAMS", "").split(",") if x}
RING = 64
RECORD = 8

_buffers: dict[str, tuple[torch.Tensor, int]] = {}
_lock = threading.Lock()
_thread: threading.Thread | None = None


def wanted(prefix: str) -> bool:
    """Whether the layer named ``prefix`` (``...layers.<i>...``) is stamped."""
    if not DIR:
        return False
    m = re.search(r"layers\.(\d+)\.", prefix + ".")
    return m is not None and int(m.group(1)) in LAYERS


def buffer(name: str, max_ctas: int, device: torch.device) -> torch.Tensor:
    """The zeroed stamp buffer ``name`` for launches of up to ``max_ctas``
    CTAs; its dump thread starts with the first buffer."""
    global _thread
    words = max_ctas + RING * max_ctas * RECORD
    buf = torch.zeros(words, dtype=torch.int64, device=device)
    with _lock:
        _buffers[name] = (buf, max_ctas)
        if _thread is None:
            os.makedirs(DIR, exist_ok=True)
            _thread = threading.Thread(target=_dump_loop, daemon=True)
            _thread.start()
            logger.info("SUPERINFER_STAMPS_DIR=%s: stamping layers %s", DIR, LAYERS)
    return buf


def _rank() -> int:
    if torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return os.getpid()


def _dump_loop() -> None:
    stream: torch.cuda.Stream | None = None
    while True:
        time.sleep(5)
        with _lock:
            items = list(_buffers.items())
        if not items:
            continue
        device = items[0][1][0].device
        if stream is None:
            stream = torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            host = [(n, b.to("cpu", non_blocking=True), c) for n, (b, c) in items]
        stream.synchronize()
        rank = _rank()
        for name, h, ctas in host:
            ring = h.numpy()[ctas:].view(np.uint64).reshape(RING, ctas, RECORD)
            path = os.path.join(DIR, f"rank{rank}-{name}.npy")
            np.save(path + ".tmp.npy", ring)
            os.replace(path + ".tmp.npy", path)
