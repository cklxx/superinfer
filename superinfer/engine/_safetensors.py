"""One safetensors loader for MPK: mapped shards or positional reads of rank manifests.

`shard_paths` decides whether the checkpoint is present and names the first missing
shard. `load_checkpoint` maps each shard once and hands every tensor to a consumer
as a read-only memoryview over the mapping; the consumer makes the only copy (to the
device). No torch, no safetensors package: the format is an 8-byte little-endian
header length, a JSON header, then the raw tensor bytes.
"""

from __future__ import annotations

import json
import mmap
import struct
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from superinfer.engine.mpk import _MPKUnavailable

INDEX = "model.safetensors.index.json"


@dataclass(frozen=True, slots=True)
class LoadReport:
    shards: int
    tensors: int
    bytes_read: int
    seconds: float


def shard_paths(model_dir: str | Path) -> list[Path]:
    """Every shard the checkpoint names, in index order; _MPKUnavailable names the first missing one."""
    root = Path(model_dir)
    if not root.is_dir():
        raise _MPKUnavailable(f"checkpoint missing: {root / INDEX} (directory {root} does not exist)")
    index = root / INDEX
    if index.is_file():
        names = list(dict.fromkeys(json.loads(index.read_text())["weight_map"].values()))
        paths = [root / name for name in names]
        missing = [path for path in paths if not path.is_file()]
        if missing:
            raise _MPKUnavailable(
                f"checkpoint shard missing: {missing[0]} ({len(missing)} of {len(paths)} shards "
                f"named by {INDEX} are absent)"
            )
        return paths
    paths = sorted(root.glob("*.safetensors"))
    if not paths:
        raise _MPKUnavailable(f"checkpoint missing: {index} (and no *.safetensors in {root})")
    return paths


def load_checkpoint(
    model_dir: str | Path,
    consume: Callable[[str, str, tuple[int, ...], memoryview], None],
    *,
    wanted: Callable[[str], bool] | None = None,
) -> LoadReport:
    """Call consume(name, dtype, shape, data) once per tensor, shard by shard.

    `data` is valid only during the call: it views the shard's mapping, which is
    closed when the shard is done. bytes_read counts tensor payload bytes.
    A directory with manifest.json instead supplies already sliced shapes and
    payloads; its consumer must not apply the rank cut a second time.
    `wanted`: a tensor it rejects is skipped before its bytes are read (a diagnostic plan of a few layers).
    """
    began = time.perf_counter()
    manifest_path = Path(model_dir) / "manifest.json"
    if manifest_path.is_file():
        from superinfer.engine._manifest import read_tensor

        manifest = json.loads(manifest_path.read_text())
        total = 0
        names = [n for n in manifest["tensors"] if wanted is None or wanted(n)]
        for name in names:
            entry = manifest["tensors"][name]
            data = read_tensor(manifest, name)
            shape = tuple(hi - lo for lo, hi in entry["slice"])
            with memoryview(data) as view:
                consume(name, entry["dtype"], shape, view)
            total += len(data)
        return LoadReport(len({manifest["tensors"][n]["source"] for n in names}),
                          len(names), total, time.perf_counter() - began)
    paths = shard_paths(model_dir)
    tensors = 0
    total = 0
    for path in paths:
        with path.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
            (length,) = struct.unpack("<Q", mapped[:8])
            header = json.loads(mapped[8:8 + length])
            base = 8 + length
            with memoryview(mapped) as whole:
                for name, entry in header.items():
                    if name == "__metadata__" or (wanted is not None and not wanted(name)):
                        continue
                    start, end = entry["data_offsets"]
                    with whole[base + start:base + end] as data:
                        consume(name, entry["dtype"], tuple(entry["shape"]), data)
                    tensors += 1
                    total += end - start
    return LoadReport(len(paths), tensors, total, time.perf_counter() - began)
