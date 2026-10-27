"""Independent NumPy oracle for the available rank-copy route.

This does not stand in for the absent rank-manifest implementation.
"""
import importlib.util
import json
from pathlib import Path
import struct
from types import SimpleNamespace

import numpy as np
import pytest

from superinfer.mpk.builders.tp_shard import rank_slice

ROOT = Path(__file__).resolve().parents[2]


def bench_module():
    spec = importlib.util.spec_from_file_location("crosscheck_bench", ROOT / "scripts/bench_eight_w4a8.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def synthetic():
    tensors = {"embed.weight": ("BF16", (16, 8)), "head.weight": ("BF16", (19, 8)),
               "norm.weight": ("BF16", (8,)), "mtp.0.norm.weight": ("BF16", (8,))}
    for layer in range(2):
        prefix = f"layers.{layer}"
        tensors.update({f"{prefix}.attn.wq_b.weight": ("BF16", (16, 8)),
                        f"model.{prefix}.attn.wo_a.weight": ("BF16", (16, 8)),
                        f"{prefix}.attn.wo_b.weight": ("BF16", (8, 19)),
                        f"{prefix}.attn.attn_sink": ("F32", (3,)),
                        f"{prefix}.attn.q_norm.weight": ("BF16", (8,)),
                        f"{prefix}.ffn.shared_experts.w1.weight": ("U8", (16, 8)),
                        f"{prefix}.ffn.shared_experts.w2.weight": ("U8", (8, 16)),
                        f"{prefix}.ffn.shared_experts.w3.scale": ("U8", (8, 2))})
        if layer == 1:  # release allowlist has Engram only at layers 1 and 14
            tensors[f"{prefix}.engram.embed.weight"] = ("BF16", (19, 8))
        for expert in range(4):
            for weight in ("w1", "w2", "w3"):
                tensors[f"{prefix}.ffn.experts.{expert}.{weight}.weight"] = ("U8", (4, 8))
    arrays = {}
    for i, (name, (dtype, shape)) in enumerate(tensors.items()):
        # BF16 is compared as raw uint16 bits; no numerical conversion is involved.
        storage = {"BF16": "<u2", "F32": "<f4", "U8": "u1"}[dtype]
        arrays[name] = (np.arange(np.prod(shape), dtype=np.uint32) * 37 + i * 53).astype(storage).reshape(shape)
    return tensors, arrays


@pytest.mark.parametrize("large", [False, True], ids=["many-tensors", "offset-over-int32"])
def test_copy_bytes_against_numpy(tmp_path, monkeypatch, large):
    bench = bench_module()
    tensors, arrays = synthetic()
    source = tmp_path / "source"
    source.mkdir()
    headers = {}
    locations = {}
    for shard_id in range(2):
        shard = f"model-{shard_id}.safetensors"
        header = {}
        offset = (2**31 + 123) if large and shard_id == 1 else 0
        if offset:
            header["unselected.padding"] = dict(dtype="U8", shape=[offset], data_offsets=[0, offset])
        for i, (name, (dtype, shape)) in enumerate(tensors.items()):
            if i % 2 != shard_id:
                continue
            data = arrays[name].tobytes()
            header[name] = dict(dtype=dtype, shape=list(shape), data_offsets=[offset, offset + len(data)])
            locations[name] = shard
            offset += len(data)
        raw = json.dumps(header).encode()
        base = 8 + len(raw)
        with (source / shard).open("wb") as file:
            file.write(struct.pack("<Q", len(raw)) + raw)
            for name, entry in header.items():
                if name in arrays:
                    file.seek(base + entry["data_offsets"][0])
                    file.write(arrays[name].tobytes())
        headers[shard] = (base, header)
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        (source / name).write_text("{}")
    (source / "model.safetensors.index.json").write_text(json.dumps({"weight_map": locations}))
    monkeypatch.setattr(bench, "LOCAL_DIR", str(source))
    cut = {"plan": SimpleNamespace(derived={"n_routed_experts": (4, "synthetic")})}
    bench.fetch(tmp_path / "copy", cut)
    checked = absent = empty = 0
    for rank in range(8):
        dest = tmp_path / "copy" / bench.REV / f"rank-{rank}"
        keys = [json.loads(line) for line in (dest / "completed.jsonl").read_text().splitlines()]
        expected_ranges = []
        for name, (_, shape) in tensors.items():
            sl = rank_slice(name, shape, rank, 8, 4)
            if name.startswith("mtp.") or sl is None:
                absent += 1
                continue
            want = arrays[name][sl].tobytes(order="C")
            base, header = headers[locations[name]]
            start, end = header[name]["data_offsets"]
            # Manifest mode serves the payload from the source snapshot; the copy route keeps a
            # rank-local shard. Read whichever file this rank actually points at.
            served = dest / locations[name]
            if not served.exists():
                served = source / locations[name]
            with served.open("rb") as file:
                file.seek(base + start)
                data = file.read(end - start)
            got = np.frombuffer(data, dtype=arrays[name].dtype).reshape(shape)[sl].tobytes(order="C")
            assert got == want, (rank, name, base + start)
            # Independent byte-position oracle: no bench.ranges() calls.
            positions = np.arange(arrays[name].nbytes).reshape(*shape, arrays[name].itemsize)[sl].ravel()
            if positions.size:
                breaks = np.flatnonzero(np.diff(positions) != 1)
                starts = np.r_[0, breaks + 1]
                stops = np.r_[breaks, len(positions) - 1]
                expected_ranges.extend([locations[name], base + start + int(positions[a]),
                                        base + start + int(positions[b]) + 1] for a, b in zip(starts, stops))
            else:
                empty += 1
            checked += 1
        assert sorted(keys) == sorted(expected_ranges), rank
    print(f"oracle large={large}: checked={checked}, omitted={absent}, empty={empty}")


def test_mtp_is_excluded_by_fetch_not_rank_slice():
    assert rank_slice("mtp.0.norm.weight", (8,), 0, 8, 4) == (slice(0, 8),)
    assert rank_slice("model.mtp.0.norm.weight", (8,), 7, 8, 4) == (slice(0, 8),)
