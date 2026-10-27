"""Local rank views of safetensors payloads; no checkpoint copies."""
from __future__ import annotations

import itertools
import json
import math
import os
from pathlib import Path


def ranges(shape, cut, width):
    """Contiguous byte intervals of a rectangular slice in row-major order."""
    if cut is None:
        return
    if not shape:
        yield 0, width
        return
    if any(s.start == s.stop for s in cut):
        return
    pivot = len(shape) - 1
    while pivot > 0 and cut[pivot].start == 0 and cut[pivot].stop == shape[pivot]:
        pivot -= 1
    stride = math.prod(shape[pivot + 1:]) * width
    strides = [math.prod(shape[i + 1:]) for i in range(pivot)]
    for coords in itertools.product(*(range(s.start, s.stop) for s in cut[:pivot])):
        base = sum(c * s for c, s in zip(coords, strides)) * width
        yield base + cut[pivot].start * stride, base + cut[pivot].stop * stride


def read_tensor(manifest, name):
    """Return packed stored bytes for the rank's slice, using only positional reads.

    Source paths are absolute, so a manifest remains usable from any working directory.
    Short reads fail rather than handing partially initialized weights to the loader.
    """
    from superinfer.mpk.builders.weights import _WIDTH

    if not isinstance(manifest, dict):
        manifest = json.loads(Path(manifest).read_text())
    entry = manifest['tensors'][name]
    cut = tuple(slice(*s) for s in entry['slice'])
    base = entry['data_start'] + entry['data_offsets'][0]
    fd = os.open(entry['source'], os.O_RDONLY)
    try:
        if entry.get('stored'):  # scripts/stored_rank_cache.py: the slice's bytes, contiguous
            lo, hi = entry['data_offsets']
            return bytes(_pread(fd, name, entry['data_start'] + lo, hi - lo))
        spans = list(ranges(entry['shape'], cut, _WIDTH[entry['dtype']]))
        if len(spans) <= 1:
            return bytes(_pread(fd, name, base + spans[0][0], spans[0][1] - spans[0][0])) if spans else b''
        # a strided cut (a column slice: under MPK_MOE_LAYOUT=tp each expert's w2 is 5120 runs of 288 bytes): one
        # read of the covering span, then the runs gathered in memory, instead of a positional read per run
        import numpy as np

        lo, hi = spans[0][0], spans[-1][1]
        run = spans[0][1] - spans[0][0]
        span = np.frombuffer(_pread(fd, name, base + lo, hi - lo), dtype=np.uint8)
        starts = np.fromiter((a - lo for a, _ in spans), dtype=np.int64, count=len(spans))
        return span[starts[:, None] + np.arange(run, dtype=np.int64)].tobytes()
    finally:
        os.close(fd)


def _pread(fd, name, offset, size):
    result = bytearray()
    while len(result) < size:
        chunk = os.pread(fd, min(8 * 1024 * 1024, size - len(result)), offset + len(result))
        if not chunk:
            raise ValueError(f'short manifest read: {name}')
        result.extend(chunk)
    return result
