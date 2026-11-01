# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measurement only (SUPERINFER_INDEXER_LEN_OUT=DIR): per indexer layer, the
decode context lengths its indexer sees, recorded on the device at every
replay. ``record`` runs where the layer reads its decode ``seq_lens``; under
capture it adds a few small kernels to the graph that write the row count and
the first ``ROWS`` rows' lengths into a ring at a device-side step counter. The
ring and counter are allocated by the first eager call, never inside a
capture (a tensor allocated inside a capture is re-zeroed by every replay).
Eager calls (prefills) also flush: rows recorded since the last flush go to
DIR/len_<layer>_<pid>.tsv (step, rows, comma-separated lengths, -1 past
the rows) through a pinned copy and an
event, with no host sync and no other thread."""

import os

import torch

OUT = os.environ.get("SUPERINFER_INDEXER_LEN_OUT")
RING = 1 << 15
ROWS = 16
_rings: dict[str, list] = {}


def _flush(name: str, entry: list) -> None:
    ring, count, host, event, written = entry
    if event is not None:
        if not event.query():
            return
        n = int(host[RING, 0])
        lo = max(written, n - RING)
        if n > lo:
            path = os.path.join(OUT, f"len_{name}_{os.getpid()}.tsv")
            with open(path, "a") as f:
                for s in range(lo, n):
                    rows, *lens = host[s % RING].tolist()
                    f.write(f"{s}\t{rows}\t{','.join(map(str, lens))}\n")
        entry[4] = max(written, n)
    host[:RING].copy_(ring, non_blocking=True)
    host[RING, 0].copy_(count[0], non_blocking=True)
    entry[3] = torch.cuda.Event()
    entry[3].record()


def record(name: str, lens: torch.Tensor | None) -> None:
    """Record ``lens`` (this layer's decode rows' context lengths, on the
    device; None on a step without decode rows)."""
    if not OUT:
        return
    capturing = torch.cuda.is_current_stream_capturing()
    entry = _rings.get(name)
    if entry is None:
        if capturing:
            return
        os.makedirs(OUT, exist_ok=True)
        dev = torch.accelerator.current_device_index()
        ring = torch.zeros(RING, ROWS + 1, dtype=torch.int64, device=dev)
        count = torch.zeros(1, dtype=torch.int64, device=dev)
        host = torch.zeros(RING + 1, ROWS + 1, dtype=torch.int64).pin_memory()
        _rings[name] = entry = [ring, count, host, None, 0]
    if not capturing:
        _flush(name, entry)
    if lens is None or lens.numel() == 0:
        return
    ring, count = entry[0], entry[1]
    flat = lens.reshape(-1)
    n = min(flat.numel(), ROWS)
    row = torch.full((1, ROWS + 1), -1, dtype=torch.int64, device=flat.device)
    row[0, 0].fill_(flat.numel())
    row[0, 1 : n + 1] = flat[:n]
    ring.index_copy_(0, count % RING, row)
    count += 1
