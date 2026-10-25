"""A tiny V4.1-shaped checkpoint on disk: the test config.json plus hand-written safetensors shards."""

from __future__ import annotations

import json
import shutil
import struct
from pathlib import Path

CONFIG = Path(__file__).resolve().parents[1] / "server/models/checkpoints/deepseek_v4_1/config.json"

# shard name -> {tensor name: (dtype, shape, payload)}
SHARDS = {
    "model-00001-of-00002.safetensors": {
        "model.embed_tokens.weight": ("BF16", (4, 2), bytes(range(16))),
        "model.norm.weight": ("F32", (2,), struct.pack("<2f", 1.0, 2.0)),
    },
    "model-00002-of-00002.safetensors": {
        "lm_head.weight": ("BF16", (2, 4), bytes(range(16, 32))),
    },
}


def write_shard(path: Path, tensors: dict) -> None:
    header, offset = {"__metadata__": {"format": "pt"}}, 0
    for name, (dtype, shape, payload) in tensors.items():
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + len(payload)]}
        offset += len(payload)
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"".join(payload for _, _, payload in tensors.values()))


def write_checkpoint(root: Path, *, skip: tuple[str, ...] = ()) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    shutil.copy(CONFIG, root / "config.json")
    weight_map = {}
    for shard, tensors in SHARDS.items():
        weight_map.update(dict.fromkeys(tensors, shard))
        if shard not in skip:
            write_shard(root / shard, tensors)
    (root / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    return root


def payload_bytes() -> int:
    return sum(len(payload) for tensors in SHARDS.values() for _, _, payload in tensors.values())


WEIGHTS_MODULE = "superinfer.mpk.builders.weights"


def stub_weights(monkeypatch) -> None:
    """Stand in for MPKWEIGHT's weights.py (I-2 names) until it merges: every index tensor maps, no op unmapped."""
    import sys
    import types

    module = types.ModuleType(WEIGHTS_MODULE)

    def open_checkpoint(path):
        weight_map = json.loads((Path(path) / "model.safetensors.index.json").read_text())["weight_map"]
        return types.SimpleNamespace(shards=sorted(set(weight_map.values())), tensors=sorted(weight_map))

    def map_parameters(index, plan):
        return types.SimpleNamespace(entries={name: (0, name) for name in index.tensors}, unmapped_ops=[],
                                     unused_tensors=[])

    module.open_checkpoint = open_checkpoint
    module.map_parameters = map_parameters
    monkeypatch.setitem(sys.modules, WEIGHTS_MODULE, module)
    import superinfer.mpk.builders as builders

    # `from superinfer.mpk.builders import weights` reads the package attribute once the real module was imported.
    monkeypatch.setattr(builders, "weights", module, raising=False)
