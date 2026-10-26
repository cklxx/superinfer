"""The decode-faithful single-card fixture (gate G3, docs/checklist-w4a8-mpk.md).

The whole W4A8 model is 277.89 GiB on the device (docs/reports/g0-storage-map.md, test_dtype_policy.py) and one
H200 holds 140.4 GiB, so the single-card smoke runs a subset of the release's 40 layers, at the release's widths,
dtypes and per-layer op sets. The subset is SMOKE_LAYERS. The release has six layer kinds by op set and shape, and
each one is in the subset:

    kind                                              release layers                 in SMOKE_LAYERS
    window only (compress ratio 0)                    0, 1                           0, 1
    ratio-2 KV + index source                         2, 8, 14                       2
    ratio-2 consumer (reads the nearest sources)      3-7, 9-13, 15-19               3
    ratio-1 consumer (18 more compressed pages)       21-23, 25-27, ..., 37-39       21 (reads 20), 25 (index from 24)
    ratio-1 KV + index + candidate source             20                             20
    ratio-1 index-only source                         24, 28, 32, 36                 24

A sparse layer reads the nearest KV and index sources at or before it (V41AttentionShape.kv_layer / index_layer).
The subset is closed under that: every source a subset layer reads is in the subset, so after renumbering
(release layer SMOKE_LAYERS[j] becomes fixture layer j) each fixture layer's plan ops equal its release layer's,
op for op, shape for shape, dtype for dtype (tests/mpk/test_fixture.py). Weights: 8 layers x 7.4 GB + 2.65 GB
embed/head = 61.8 GB in W4A8.

`fixture_config` defaults to the release config.json cut to the subset, without the Engram module. An explicitly
supplied config retains its Engram declarations, so unsupported Engram still refuses at wiring time.
`fixture_tensors` is the release's tensors for those
layers, renamed, at their release dtypes and shapes. Left out: the Engram tables (host-resident, read by no plan op,
98 GB each) and the MTP layers (the smoke plan has none). `write_fixture` writes them with seeded values: a
normal pool at std K^-0.5, quantised to the release format, tiled along the rows. The tiling makes 60 GB cheap to
write, and decode stays finite and deterministic.
"""

from __future__ import annotations

import argparse
import copy
import json
import struct
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from superinfer.mpk.builders import packed, weights
from superinfer.mpk.builders.v41_attention import V41AttentionShape

SMOKE_LAYERS = (0, 1, 2, 3, 20, 21, 24, 25)
SEQ_LEN, MAX_NEW = 2048, 256  # the smoke's request: in 2048, out 256 (G6)
_SOURCES = ("kv_source_layer_ids", "index_source_layer_ids", "engram_layer_ids", "dspark_target_layer_ids")


class FixtureError(ValueError):
    pass


def fixture_config(config: Mapping[str, Any] | None = None, layers: tuple[int, ...] = SMOKE_LAYERS) -> dict[str, Any]:
    """The release config cut to `layers` (renumbered 0..len-1). FixtureError when a subset layer reads a source
    layer that is not in the subset. The default fixture has no Engram; explicit configs are authoritative."""
    cfg = copy.deepcopy(dict(weights.release_index().config if config is None else config))
    t = cfg["text_config"]
    if config is None:
        # The generated smoke checkpoint omits the Engram tables. Do not inherit a module declaration from
        # the release template for those absent tables, or erase declarations in an operator-supplied config.
        for key in list(t):
            if key.startswith("engram_"):
                del t[key]
    n = t["num_hidden_layers"]
    if list(layers) != sorted(set(layers)) or not layers or layers[-1] >= n:
        raise FixtureError(f"layers {layers}: need increasing release layers in [0, {n})")
    shape = V41AttentionShape.from_config(cfg)
    for layer in layers:
        for what, source in (("KV", shape.kv_layer(layer)), ("index", shape.index_layer(layer))):
            if source is not None and source not in layers:
                raise FixtureError(f"layer {layer} reads the {what} source layer {source}, which the subset leaves out")
    new = {old: j for j, old in enumerate(layers)}
    engram = list(t.get("engram_layer_ids", ()))
    ratios = t["compress_ratios"]
    t["compress_ratios"] = [ratios[i] for i in layers] + ratios[n:]  # the MTP layers' entries stay at the end
    for key in _SOURCES:
        if key in t:
            t[key] = [new[i] for i in t[key] if i in new]
    if "engram_num_embeddings" in t:  # one table size per Engram layer, in engram_layer_ids order
        t["engram_num_embeddings"] = [rows for i, rows in zip(engram, t["engram_num_embeddings"], strict=True)
                                      if i in new]
    if "candidate_source_layer_id" in t:
        t["candidate_source_layer_id"] = new.get(t["candidate_source_layer_id"], -1)
    t["num_hidden_layers"] = len(layers)
    cfg["fixture"] = {"release_layers": list(layers), "note": "superinfer/mpk/builders/fixture.py"}
    return cfg


def fixture_tensors(layers: tuple[int, ...] = SMOKE_LAYERS) -> dict[str, tuple[str, tuple[int, ...], str]]:
    """{fixture name: (dtype, shape, release name)}: the release's tensors for `layers`, renamed to the fixture's
    layer numbers, plus the global ones. The Engram tables and the MTP layers are left out."""
    new = {old: j for j, old in enumerate(layers)}
    out = {}
    for name, info in weights.release_index().tensors.items():
        if name.startswith("mtp.") or ".engram.embed." in name:
            continue
        if name.startswith("layers."):
            layer = int(name.split(".")[1])
            if layer not in new:
                continue
            fixed = f"layers.{new[layer]}." + name.split(".", 2)[2]
        else:
            fixed = name
        out[fixed] = (info.dtype, info.shape, name)
    return dict(sorted(out.items()))


def fixture_index(config: Mapping[str, Any] | None = None) -> weights.CheckpointIndex:
    """A header-only CheckpointIndex of the fixture `config` describes (default: SMOKE_LAYERS), as `release_index` is
    of the release: it maps and sizes the fixture's plan, loads nothing."""
    cfg = dict(fixture_config() if config is None else config)
    layers = tuple(cfg["fixture"]["release_layers"])
    tensors, offset = {}, 0
    for name, (dtype, shape, _) in with_experts(fixture_tensors(layers), cfg["text_config"]["n_routed_experts"]).items():
        nbytes = int(np.prod(shape)) * weights._WIDTH[dtype]
        tensors[name] = weights.TensorInfo("fixture", dtype, shape, (offset, offset + nbytes))
        offset += nbytes
    return weights.CheckpointIndex(Path("."), cfg, ["fixture"], tensors)


_ROUTER = (".ffn.gate.weight", ".ffn.gate.bias", ".ffn.gate.bias_vl")  # one row per routed expert


def with_experts(tensors: Mapping[str, tuple[str, tuple[int, ...], str]], experts: int,
                 ) -> dict[str, tuple[str, tuple[int, ...], str]]:
    """`tensors` cut to the first `experts` routed experts: the other experts' tensors dropped, the router's rows
    cut to `experts` (tests only: a fixture that fits a small card)."""
    out = {}
    for name, (dtype, shape, source) in tensors.items():
        if (packed.expert_of(name) or 0) >= experts:
            continue
        if name.endswith(_ROUTER) and shape[0] > experts:
            shape = (experts, *shape[1:])
        out[name] = (dtype, shape, source)
    return out


# -- values --------------------------------------------------------------------------------------------------------

_POOL_ROWS = 64


def _pool(rng: np.random.Generator, k: int, std: float, shift: float = 0.0) -> np.ndarray:
    return (rng.standard_normal((_POOL_ROWS, k), dtype=np.float32) * std + shift).astype(np.float32)


def _tile(block: np.ndarray, rows: int) -> np.ndarray:
    return np.resize(block, (rows, *block.shape[1:]))


def _bf16(values: np.ndarray) -> bytes:
    return (np.ascontiguousarray(values, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16).tobytes()


def _payloads(tensors: Mapping[str, tuple[str, tuple[int, ...], str]], rng: np.random.Generator):
    """(name, bytes) in `tensors` order. A packed weight and its scale come from one quantised pool per (format,
    width); the experts of a layer share it, rolled by one row per expert."""
    pools: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
    done: set[str] = set()
    pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def pair(weight: str) -> tuple[np.ndarray, np.ndarray]:
        if weight not in pairs:
            dtype, shape, _ = tensors[weight]
            rows, k = shape[0], shape[1] * (2 if dtype == "I8" else 1)
            if (dtype, k) not in pools:
                pool = _pool(rng, k, k ** -0.5)
                pools[(dtype, k)] = (packed.quantize_fp8_block(pool) if dtype == "F8_E4M3"
                                     else packed.quantize_fp4_row(pool))
            codes, scale = pools[(dtype, k)]
            shift = (packed.expert_of(weight) or 0) % _POOL_ROWS
            if dtype == "F8_E4M3":  # 32-row scale blocks: keep codes and grid aligned, no roll
                pairs[weight] = (_tile(codes, rows), _tile(scale, -(-rows // packed.BLOCK)))
            else:
                pairs[weight] = (_tile(np.roll(codes, shift, axis=0), rows), _tile(np.roll(scale, shift, axis=0), rows))
        return pairs[weight]

    for name, (dtype, shape, _) in tensors.items():
        if name.endswith(".scale"):
            yield name, pair(name[: -len(".scale")] + ".weight")[1].tobytes()
        elif dtype in ("F8_E4M3", "I8"):
            yield name, pair(name)[0].tobytes()
        else:
            k = shape[-1]
            rows = int(np.prod(shape[:-1]))
            if dtype == "F32":
                yield name, _tile(_pool(rng, k, 0.02), rows).astype(np.float32).tobytes()
            elif name.endswith("norm.weight"):
                yield name, _bf16(_tile(_pool(rng, k, 0.02, 1.0), rows))
            else:
                yield name, _bf16(_tile(_pool(rng, k, k ** -0.5), rows))
        if name.endswith(".scale") or (name.endswith(".weight") and packed.scale_name(name) in tensors):
            weight = name[: -len(".scale")] + ".weight" if name.endswith(".scale") else name
            if sum(n in (weight, packed.scale_name(weight)) for n in done) == 1:
                pairs.pop(weight, None)  # both halves written
            done.add(name)


def write_fixture(root: str | Path, *, layers: tuple[int, ...] = SMOKE_LAYERS, seed: int = 0,
                  experts: int | None = None, values: bool = True) -> Path:
    """The fixture checkpoint: config.json (`fixture_config`), one shard per layer plus a global one, index,
    tokenizer. `experts` (tests only) keeps the first `experts` routed experts per layer and says so in config.json.
    `values=False` (dry runs) writes the headers and leaves every payload a hole: sparse files of the full size,
    all zero bytes (FP8 and FP4 code 0, scale 2^-127), no disk used."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    cfg = fixture_config(layers=layers)
    tensors = fixture_tensors(layers)
    if experts is not None:
        tensors = with_experts(tensors, experts)
        cfg["text_config"]["n_routed_experts"] = experts
        cfg["fixture"]["experts"] = experts
    if not values:
        cfg["fixture"]["values"] = False
    (root / "config.json").write_text(json.dumps(cfg, indent=2))
    groups: dict[str, dict[str, tuple[str, tuple[int, ...], str]]] = {}
    for name, value in tensors.items():
        key = f"layer-{int(name.split('.')[1]):03d}" if name.startswith("layers.") else "global"
        groups.setdefault(key, {})[name] = value
    rng = np.random.default_rng(seed)
    weight_map = {}
    for key, group in sorted(groups.items()):
        shard = f"model-fixture-{key}.safetensors"
        header: dict[str, Any] = {"__metadata__": {"format": "pt", "fixture": "w4a8-smoke"}}
        offset = 0
        for name, (dtype, shape, _) in group.items():
            nbytes = int(np.prod(shape)) * weights._WIDTH[dtype]
            header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + nbytes]}
            offset += nbytes
            weight_map[name] = shard
        raw = json.dumps(header).encode()
        raw += b" " * (-len(raw) % 8)
        with (root / shard).open("wb") as f:
            f.write(struct.pack("<Q", len(raw)) + raw)
            if not values:
                f.truncate(8 + len(raw) + offset)
                continue
            for _name, data in _payloads(group, rng):
                f.write(data)
    total = sum(int(np.prod(s)) * weights._WIDTH[d] for d, s, _ in tensors.values())
    (root / weights.INDEX).write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}))
    weights._write_tokenizer(root, cfg["text_config"], cfg)
    return root


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m superinfer.mpk.builders.fixture", description=__doc__.splitlines()[0])
    p.add_argument("--write", type=Path, metavar="DIR", help="write the fixture checkpoint into DIR")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--experts", type=int, help="tests only: fewer routed experts per layer")
    p.add_argument("--no-values", action="store_true", help="headers only, payloads sparse zero (dry runs)")
    a = p.parse_args(argv)
    cfg = fixture_config()
    tensors = fixture_tensors()
    total = sum(int(np.prod(s)) * weights._WIDTH[d] for d, s, _ in tensors.values())
    print(json.dumps({"release_layers": list(SMOKE_LAYERS), "tensors": len(tensors), "bytes": total,
                      "gib": round(total / 2**30, 2), "compress_ratios": cfg["text_config"]["compress_ratios"]}))
    if a.write:
        write_fixture(a.write, seed=a.seed, experts=a.experts, values=not a.no_values)
        print(f"FIXTURE written: {a.write}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
