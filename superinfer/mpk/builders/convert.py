"""Convert a DeepSeek-V4.1 checkpoint to the W4A8 layout the MPK engine loads (gate G1, docs/checklist-w4a8-mpk.md).

One contract, stated in RULES. Every tensor name matches exactly one rule, and a name that matches none is refused
(ConversionError), never skipped:

    fp4_row32    routed experts (main and MTP): I8 bytes, two E2M1 codes per byte, low nibble first, plus an F8_E8M0
                 `.scale` [N, K/32]: one scale per row and 32 values
    fp8_block32  dense projections: F8_E4M3 codes plus an F8_E8M0 `.scale` [ceil(N/32), ceil(K/32)]: one per 32x32 block
    fp8_row32    Engram n-gram tables: F8_E4M3 codes plus an F8_E8M0 `.scale` [N, K/32]; kept host-resident by the
                 runtime (superinfer/server/dryrun.py), carried here unchanged
    keep         norms, router, biases, embed/head, hyper-connection mixers, the vision tower: BF16 or F32 as stored

A value is code * 2 ** (scale_byte - 127), deepinfer `dequantize_checkpoint_weight`'s rule. The release already
stores every packed group in its target format (docs/reports/g0-storage-map.md), so on the release this is a
verified, re-sharded copy: lossless, byte-for-byte per tensor. Requantisation runs only when a source is wider than
its target:
  * a BF16/F32 dense matrix becomes FP8 32x32, and a BF16/F32 expert becomes FP4 row-32 (`packed.quantize_*`:
    power-of-two scale so the block max fits, round to nearest);
  * an F8_E4M3 expert (MXFP8, the case G0 ruled out for the release) becomes FP4 row-32.
Each of these is recorded in the manifest as lossy, with its measured max abs error, which is 0 when the source values were
already exact in the target.

Output: one shard per main layer, per MTP layer and per Engram table, plus `global` and `vision`, tensors in name
order, no timestamps. The same input therefore gives the same bytes (`w4a8-manifest.json` lists each shard's sha256).
config.json is copied with the release `quantization_config`, so `weights.releases_packed` holds and
`map_parameters` keeps every packed group packed.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import mmap
import re
import shutil
import struct
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from superinfer.mpk.builders import packed
from superinfer.mpk.builders.v41_attention import fp8_decode, fp8_encode

FP8_ROW = "fp8_row32"
KEEP = "keep"
MANIFEST = "w4a8-manifest.json"
INDEX = "model.safetensors.index.json"
QUANTIZATION = {"quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [32, 32],
                "scale_fmt": "ue8m0", "expert_dtype": "fp4"}
_WIDTH = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "F8_E8M0": 1, "I8": 1, "U8": 1}

_L = r"(?:layers|mtp)\.\d+\."
# (rule, pattern, kind). Order does not matter: the patterns are disjoint, and a test checks that each release
# name matches exactly one.
RULES: tuple[tuple[str, str, str], ...] = (
    ("routed expert", rf"^{_L}ffn\.experts\.\d+\.w[123]\.weight$", packed.FP4),
    ("attention projection", rf"^{_L}attn\.(?:wq_a|wq_b|wkv|wo_a|wo_b)\.weight$", packed.FP8),
    ("indexer query projection", rf"^{_L}attn\.indexer\.wq_b\.weight$", packed.FP8),
    ("shared expert", rf"^{_L}ffn\.shared_experts\.w[123]\.weight$", packed.FP8),
    ("mtp main projection", r"^mtp\.\d+\.main_proj\.weight$", packed.FP8),
    ("engram kv projection", r"^layers\.\d+\.engram\.wkv\.weight$", packed.FP8),
    ("engram n-gram table", r"^layers\.\d+\.engram\.embed\.weight$", FP8_ROW),
    ("norm", rf"^(?:{_L})?(?:attn_norm|ffn_norm|norm|main_norm)\.weight$|^{_L}attn\.(?:q_norm|kv_norm)\.weight$",
     KEEP),
    ("attention sink", rf"^{_L}attn\.attn_sink$", KEEP),
    ("compressor", rf"^{_L}attn\.compressor\.(?:wkv|wgate|norm)\.weight$", KEEP),
    ("indexer key / head weights", rf"^{_L}attn\.indexer\.(?:wk|weights_proj|k_norm)\.weight$", KEEP),
    ("router", rf"^{_L}ffn\.gate\.(?:weight|bias|bias_vl)$", KEEP),
    ("hyper-connection mixer", rf"^{_L}hc_(?:attn|ffn)_(?:base|fn|scale)$", KEEP),
    ("engram query / key", r"^layers\.\d+\.engram\.(?:q_weight|k_weight)$", KEEP),
    ("embedding / head", r"^(?:embed|head)\.weight$", KEEP),
    ("mtp heads", r"^mtp\.\d+\.(?:confidence_head\.proj|markov_head\.embed|markov_head\.head)\.weight$", KEEP),
    ("vision tower", r"^vision\.(?:blocks\.\d+\.(?:attn\.(?:wqkv|wo)\.(?:weight|bias)|mlp\.w[12]\.weight"
                     r"|norm[12]\.weight)|norm\.weight|patch_embed\.proj\.(?:weight|bias))$", KEEP),
    ("vision aligner", r"^aligner\.w[12]\.(?:weight|bias)$", KEEP),
    ("image tokens", r"^image_(?:start|end|newline)$", KEEP),
)
_COMPILED = [(rule, re.compile(pattern), kind) for rule, pattern, kind in RULES]
_RULE_TEXT = {
    packed.FP4: "v = E2M1[code & 7] * (-1 if code & 8) * 2**(scale[n, k // 32] - 127); two codes per byte, low first",
    packed.FP8: "v = E4M3(code) * 2**(scale[n // 32, k // 32] - 127)",
    FP8_ROW: "v = E4M3(code) * 2**(scale[n, k // 32] - 127)",
    KEEP: "stored value",
}


class ConversionError(RuntimeError):
    """One line naming the tensor that cannot be converted, and why."""


@dataclass(frozen=True)
class Source:
    dtype: str
    shape: tuple[int, ...]
    shard: str
    start: int  # absolute byte offset of the payload in the shard file
    nbytes: int


@dataclass
class Action:
    """What happens to one output tensor (a weight, or its scale), from which source tensors."""

    name: str
    rule: str
    kind: str
    dtype: str
    shape: tuple[int, ...]
    sources: tuple[str, ...]  # the weight, then its scale when it has one
    op: str  # copy | quantize | requantize
    part: str = "value"  # value | codes | scale

    @property
    def nbytes(self) -> int:
        return int(np.prod(self.shape)) * _WIDTH[self.dtype]


@dataclass
class Plan:
    actions: list[Action] = field(default_factory=list)
    groups: dict[str, dict[str, Any]] = field(default_factory=dict)  # folded name -> manifest row

    def shards(self) -> dict[str, list[Action]]:
        out: dict[str, list[Action]] = {}
        for a in sorted(self.actions, key=lambda a: a.name):
            out.setdefault(shard_of(a.name), []).append(a)
        return dict(sorted(out.items()))


def rule_of(name: str) -> tuple[str, str]:
    """(rule, kind) of a weight name, or ConversionError naming it."""
    bare = name.removeprefix("model.")
    found = [(rule, kind) for rule, pattern, kind in _COMPILED if pattern.match(bare)]
    if len(found) != 1:
        why = "no rule" if not found else f"{len(found)} rules ({', '.join(r for r, _ in found)})"
        raise ConversionError(f"tensor {name}: {why} in convert.RULES; an unknown tensor is refused, not skipped")
    return found[0]


def fold(name: str) -> str:
    name = re.sub(r"\.experts\.\d+\.", ".experts.{e}.", name.removeprefix("model."))
    name = re.sub(r"^vision\.blocks\.\d+\.", "vision.blocks.{b}.", name)
    return re.sub(r"^(layers|mtp)\.\d+\.", r"\1.{L}.", name)


def shard_of(name: str) -> str:
    bare = name.removeprefix("model.")
    if m := re.match(r"layers\.(\d+)\.engram\.embed\.", bare):
        return f"engram-{int(m[1]):03d}"
    if m := re.match(r"layers\.(\d+)\.", bare):
        return f"layer-{int(m[1]):03d}"
    if m := re.match(r"mtp\.(\d+)\.", bare):
        return f"mtp-{int(m[1])}"
    if re.match(r"vision\.|aligner\.|image_", bare):
        return "vision"
    return "global"


def _target_scale(kind: str, rows: int, cols: int) -> tuple[int, int]:
    if kind == packed.FP8:
        return -(-rows // packed.BLOCK), -(-cols // packed.BLOCK)
    return rows, cols // packed.BLOCK


def plan(tensors: Mapping[str, tuple[str, tuple[int, ...]]]) -> Plan:
    """Every output tensor and the manifest groups, from {name: (dtype, shape)}. Raises ConversionError on an unknown
    name, an orphan or misshapen scale, a dtype a rule does not take, or a matrix whose columns are not whole
    32-value groups."""
    out = Plan()
    scales = {n for n in tensors if n.endswith(".scale")}
    used: set[str] = set()
    for name in sorted(tensors):
        if name in scales:
            continue
        dtype, shape = tensors[name][0], tuple(tensors[name][1])
        rule, kind = rule_of(name)
        sname = packed.scale_name(name)
        has_scale = sname in tensors
        if kind == KEEP:
            if dtype not in ("BF16", "F32") or has_scale:
                raise ConversionError(f"tensor {name} ({rule}) is {dtype}{' with a scale' if has_scale else ''}; "
                                      "kept tensors are BF16 or F32 without one")
            out.actions.append(Action(name, rule, kind, dtype, shape, (name,), "copy"))
            _group(out, name, rule, kind, dtype, None, dtype, None, lossless=True)
            continue
        if len(shape) != 2:
            raise ConversionError(f"tensor {name} ({rule}) has shape {list(shape)}; packed tensors are matrices")
        rows = shape[0]
        cols = shape[1] * (2 if dtype in ("I8", "U8") else 1)
        if cols % packed.BLOCK:
            raise ConversionError(f"tensor {name} ({rule}) has {cols} columns, not whole {packed.BLOCK}-value groups")
        want = _target_scale(kind, rows, cols)
        sdtype, sshape = tensors[sname] if has_scale else (None, None)
        if has_scale:
            used.add(sname)
            if sdtype != packed.SCALE_DTYPE:
                raise ConversionError(f"scale {sname} is {sdtype}; scales are {packed.SCALE_DTYPE}")
        native = {packed.FP4: ("I8", "U8"), packed.FP8: ("F8_E4M3",), FP8_ROW: ("F8_E4M3",)}[kind]
        if dtype in native:
            if not has_scale or tuple(sshape) != want:
                raise ConversionError(f"tensor {name} ({rule}) is {dtype}; its scale {sname} must be "
                                      f"{packed.SCALE_DTYPE} {list(want)}, found "
                                      f"{'none' if not has_scale else f'{sdtype} {list(sshape)}'}")
            op = "copy"
        elif dtype in ("BF16", "F32") and not has_scale:
            op = "quantize"
        elif kind == packed.FP4 and dtype == "F8_E4M3" and has_scale and tuple(sshape) in (
                (rows, cols // packed.BLOCK), _target_scale(packed.FP8, rows, cols)):
            op = "requantize"  # MXFP8 experts: per-32 row scales or 32x32 blocks
        else:
            raise ConversionError(f"tensor {name} ({rule}) is {dtype}{' with scale ' + str(list(sshape)) if has_scale else ''}"
                                  f"; {kind} takes {'/'.join(native)} with its scale, or BF16/F32 to quantize")
        tdtype = "I8" if kind == packed.FP4 else "F8_E4M3"
        tshape = (rows, cols // 2) if kind == packed.FP4 else (rows, cols)
        sources = (name, sname) if has_scale else (name,)
        out.actions.append(Action(name, rule, kind, tdtype, tshape, sources, op, "codes"))
        out.actions.append(Action(sname, rule, kind, packed.SCALE_DTYPE, want, sources, op, "scale"))
        _group(out, name, rule, kind, dtype, list(sshape) if has_scale else None, tdtype, list(want),
               lossless=op == "copy")
    orphans = sorted(scales - used)
    if orphans:
        raise ConversionError(f"scale {orphans[0]} has no packed weight beside it ({len(orphans)} orphan scales)")
    return out


def _group(out: Plan, name: str, rule: str, kind: str, sdtype: str, sscale: list[int] | None, tdtype: str,
           tscale: list[int] | None, *, lossless: bool) -> None:
    key = fold(name)
    row = out.groups.setdefault(key, {"group": key, "rule": rule, "format": kind, "dequant": _RULE_TEXT[kind],
                                      "count": 0, "source": {"dtype": sdtype, "scale": sscale},
                                      "target": {"dtype": tdtype, "scale": tscale}, "lossless": lossless,
                                      "max_abs_error": 0.0 if lossless else None})
    if row["source"]["dtype"] != sdtype or row["target"]["dtype"] != tdtype:
        raise ConversionError(f"tensor {name}: group {key} mixes source dtypes {row['source']['dtype']} and {sdtype}")
    row["count"] += 1


# -- reading -------------------------------------------------------------------------------------------------------

def read_sources(root: Path) -> dict[str, Source]:
    """{name: Source} from every shard header of a checkpoint directory (the index's shards, else every
    *.safetensors), payload offsets made absolute."""
    index = root / INDEX
    shards = (sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.is_file()
              else sorted(p.name for p in root.glob("*.safetensors")))
    out: dict[str, Source] = {}
    for shard in shards:
        path = root / shard
        if not path.is_file():
            raise ConversionError(f"shard {shard} is listed in {INDEX} but missing from {root}")
        with path.open("rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(n))
        header.pop("__metadata__", None)
        for name, m in header.items():
            lo, hi = m["data_offsets"]
            if name in out:
                raise ConversionError(f"tensor {name} appears in two shards ({out[name].shard}, {shard})")
            out[name] = Source(m["dtype"], tuple(m["shape"]), shard, 8 + n + lo, hi - lo)
    return out


def read_headers(directory: Path) -> dict[str, tuple[str, tuple[int, ...]]]:
    """{name: (dtype, shape)} from header JSON files (scripts/v41-shard-headers.py's cache): the dry run's input."""
    out: dict[str, tuple[str, tuple[int, ...]]] = {}
    for path in sorted(directory.glob("*.safetensors.json")):
        for name, m in json.loads(path.read_text()).items():
            if name != "__metadata__":
                out[name] = (m["dtype"], tuple(m["shape"]))
    if not out:
        raise ConversionError(f"no *.safetensors.json headers in {directory}")
    return out


class _Payloads:
    """mmap views of source payloads, one map per shard."""

    def __init__(self, root: Path, sources: Mapping[str, Source]) -> None:
        self.root, self.sources, self._maps, self._files = root, sources, {}, []

    def view(self, name: str) -> memoryview:
        s = self.sources[name]
        if s.shard not in self._maps:
            f = (self.root / s.shard).open("rb")
            self._files.append(f)
            self._maps[s.shard] = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        return memoryview(self._maps[s.shard])[s.start:s.start + s.nbytes]

    def floats(self, name: str) -> np.ndarray:
        """A BF16 / F32 source as float32."""
        s = self.sources[name]
        raw = np.frombuffer(self.view(name), dtype=np.uint16 if s.dtype == "BF16" else np.float32)
        values = (raw.astype(np.uint32) << 16).view(np.float32) if s.dtype == "BF16" else raw
        return values.reshape(s.shape)

    def close(self) -> None:
        for m in self._maps.values():
            # a chunk view still referenced (an exception mid-write) keeps the map open until it is collected
            with contextlib.suppress(BufferError):
                m.close()
        for f in self._files:
            f.close()


def _mxfp8_values(codes: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """F8_E4M3 codes with per-row-32 or 32x32 UE8M0 scales -> float32."""
    s = np.ldexp(1.0, scale.astype(np.int32) - 127).astype(np.float32)
    if s.shape[0] != codes.shape[0]:
        s = np.repeat(s, packed.BLOCK, 0)[: codes.shape[0]]
    return fp8_decode(codes) * np.repeat(s, packed.BLOCK, 1)[:, : codes.shape[1]]


def _fp8_row(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """FP8 with one scale per row and 32 values (the Engram tables' format)."""
    rows, cols = values.shape
    groups = values.reshape(rows, cols // packed.BLOCK, packed.BLOCK)
    e = packed._exponents(np.abs(groups).max(axis=-1), 448.0)
    codes = fp8_encode(groups / np.ldexp(1.0, e)[..., None]).reshape(rows, cols)
    return codes.astype(np.uint8), (e + 127).astype(np.uint8)


def _packed_values(kind: str, codes: np.ndarray, scale: np.ndarray) -> np.ndarray:
    if kind == FP8_ROW:
        return _mxfp8_values(codes, scale)
    return packed.dequantize(kind, codes, scale)


def _encode(kind: str, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if kind == packed.FP4:
        return packed.quantize_fp4_row(values)
    if kind == packed.FP8:
        return packed.quantize_fp8_block(values)
    return _fp8_row(values)


def _produce(payloads: _Payloads, a: Action, cache: dict[str, tuple[np.ndarray, np.ndarray]],
             groups: dict[str, dict[str, Any]]) -> Iterator[memoryview | bytes]:
    """The bytes of output tensor `a`. A copy streams the source; a (re)quantisation encodes the weight once for its
    codes and scale and records its max abs error on the manifest group."""
    if a.op == "copy":
        src = a.sources[0] if a.part != "scale" else a.sources[1]
        view = payloads.view(src)
        nan_code = a.part == "codes" and a.kind != packed.FP4  # E4M3 0x7F / 0xFF; E2M1 has no NaN
        step = 1 << 26
        for i in range(0, len(view), step):
            chunk = view[i:i + step]
            if a.part == "scale" and (np.frombuffer(chunk, np.uint8) == 255).any():
                raise ConversionError(f"scale {src}: byte 255 is NaN in F8_E8M0; re-export finite scales")
            if nan_code and ((np.frombuffer(chunk, np.uint8) & 0x7F) == 0x7F).any():
                raise ConversionError(f"tensor {src}: E4M3 code 0x7F/0xFF is NaN; re-export finite weights")
            yield chunk
        return
    weight = a.sources[0]
    if weight not in cache:
        s = payloads.sources[weight]
        if a.op == "quantize":
            values = payloads.floats(weight)
        else:  # MXFP8 experts
            sc = payloads.sources[a.sources[1]]
            values = _mxfp8_values(np.frombuffer(payloads.view(weight), np.uint8).reshape(s.shape),
                                   np.frombuffer(payloads.view(a.sources[1]), np.uint8).reshape(sc.shape))
        codes, scale = _encode(a.kind, values)
        err = float(np.abs(_packed_values(a.kind, codes, scale) - values).max()) if values.size else 0.0
        row = groups[fold(weight)]
        row["max_abs_error"] = max(row["max_abs_error"] or 0.0, err)
        cache.clear()
        cache[weight] = (codes, scale)
    codes, scale = cache[weight]
    yield (codes if a.part == "codes" else scale).tobytes()


# -- writing -------------------------------------------------------------------------------------------------------

def convert(src: Path, out: Path, *, sha: bool = True) -> dict[str, Any]:
    """Write the W4A8 checkpoint of `src` into `out` (which must not exist or be empty) and return its manifest."""
    src, out = Path(src), Path(out)
    if out.exists() and any(out.iterdir()):
        raise ConversionError(f"output {out} is not empty; refusing to overwrite")
    sources = read_sources(src)
    work = plan({n: (s.dtype, s.shape) for n, s in sources.items()})
    out.mkdir(parents=True, exist_ok=True)
    payloads = _Payloads(src, sources)
    cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    weight_map: dict[str, str] = {}
    shard_rows = []
    try:
        for key, actions in work.shards().items():
            name = f"model-w4a8-{key}.safetensors"
            header: dict[str, Any] = {"__metadata__": {"format": "pt", "layout": "w4a8-v1"}}
            offset = 0
            for a in actions:
                header[a.name] = {"dtype": a.dtype, "shape": list(a.shape), "data_offsets": [offset, offset + a.nbytes]}
                offset += a.nbytes
                weight_map[a.name] = name
            raw = json.dumps(header, sort_keys=True).encode()
            raw += b" " * (-len(raw) % 8)
            digest = hashlib.sha256()
            with (out / name).open("wb") as f:
                for chunk in (struct.pack("<Q", len(raw)), raw):
                    f.write(chunk)
                    digest.update(chunk)
                for a in actions:
                    written = 0
                    for chunk in _produce(payloads, a, cache, work.groups):
                        f.write(chunk)
                        if sha:
                            digest.update(chunk)
                        written += len(chunk)
                    if written != a.nbytes:
                        raise ConversionError(f"tensor {a.name}: wrote {written} bytes, header says {a.nbytes}")
            shard_rows.append({"shard": name, "tensors": len(actions), "bytes": (out / name).stat().st_size,
                               "sha256": digest.hexdigest() if sha else None})
    finally:
        payloads.close()
    total = sum(a.nbytes for a in work.actions)
    (out / INDEX).write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))},
                                        indent=1, sort_keys=True))
    _copy_side_files(src, out)
    manifest = _manifest(work, sources, shard_rows)
    (out / MANIFEST).write_text(json.dumps(manifest, indent=1, sort_keys=True))
    return manifest


def _copy_side_files(src: Path, out: Path) -> None:
    """config.json with the release quantization_config; tokenizer and the other side files as they are."""
    for path in sorted(src.iterdir()):
        if path.is_file() and path.suffix != ".safetensors" and path.name not in (INDEX, MANIFEST):
            shutil.copyfile(path, out / path.name)
    cfg_path = out / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text())
        cfg["quantization_config"] = dict(QUANTIZATION)
        cfg_path.write_text(json.dumps(cfg, indent=2))


def _manifest(work: Plan, sources: Mapping[str, Any] | None, shard_rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups = sorted(work.groups.values(), key=lambda g: g["group"])
    out_bytes = sum(a.nbytes for a in work.actions)
    in_bytes = sum(s.nbytes for s in sources.values()) if sources and hasattr(next(iter(sources.values())), "nbytes") \
        else None
    return {"layout": "w4a8-v1", "contract": "scripts/convert-w4a8.py; superinfer/mpk/builders/convert.py RULES",
            "tensors_out": len(work.actions), "bytes_out": out_bytes, "bytes_in": in_bytes,
            "groups": groups, "lossless": all(g["lossless"] or g["max_abs_error"] == 0.0 for g in groups),
            "shards": shard_rows}


def dry_run(tensors: Mapping[str, tuple[str, tuple[int, ...]]]) -> dict[str, Any]:
    """The manifest a conversion would write, from shapes alone: every name classified, nothing read or written."""
    work = plan(tensors)
    return _manifest(work, None, [{"shard": f"model-w4a8-{k}.safetensors", "tensors": len(v),
                                   "bytes": sum(a.nbytes for a in v), "sha256": None}
                                  for k, v in work.shards().items()])
