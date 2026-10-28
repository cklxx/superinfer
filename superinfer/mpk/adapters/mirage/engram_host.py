"""Engram tables in pinned host memory, read zero-copy by the device (docs/reports/engram-host-resident.md).

    python -m superinfer.mpk.adapters.mirage.engram_host --config CONFIG [--world 8]   # byte accounting only
    python -m superinfer.mpk.adapters.mirage.engram_host --map CHECKPOINT_DIR          # map every table, no copy
    python -m superinfer.mpk.adapters.mirage.engram_host --stage CHECKPOINT_DIR --to SHM_DIR  # tables -> tmpfs, once
    python -m superinfer.mpk.adapters.mirage.engram_host --plan host|decoder --config CONFIG  # the wiring verdict
    python -m superinfer.mpk.adapters.mirage.engram_host --lut TOKENIZER_JSON --config CONFIG  # the compression lut

Each table stays where the checkpoint stores it: `layers.N.engram.embed.weight` (and its `.scale` when FP8) is mmapped
read-only out of its safetensors shard. Every rank process maps the same file, so the node holds one copy in the page
cache, whatever the world size. `register=True` page-locks that range for the device (cudaHostRegister, mapped,
portable, read-only). The task receives cudaHostGetDevicePointer's alias (often the host UVA itself); each tensor's
byte offset within its registered range is preserved. Nothing is uploaded to HBM.
A device that cannot register a read-only mapping (cudaDevAttrHostRegisterReadOnlySupported 0) cannot register a file
mapping either, only shared tmpfs pages: `stage_host_tables` then copies the tables once per node into one file on a
tmpfs (/dev/shm), and every rank maps that file shared and writable, still one copy for the node.

`token_table` builds the window's other host input, the tokenizer compression lut that engram_ngram reads as the
meta tensor `engram_token_table`.
"""

from __future__ import annotations

import argparse
import json
import mmap
import struct
import sys
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

GIB = 2**30
_WIDTH = {"BF16": 2, "F8_E4M3": 1, "F8_E8M0": 1}


@dataclass(frozen=True)
class TableBytes:
    layer: int
    rows: int
    dim: int
    codes: int  # stored table bytes: FP8 codes (w4a8) or BF16 values
    scales: int  # FP8's UE8M0 bytes, one per row and 32 columns; 0 for BF16
    bf16: int  # the same table widened to BF16

    @property
    def stored(self) -> int:
        return self.codes + self.scales


def table_bytes(config: Mapping[str, Any], *, weights: str = "w4a8") -> list[TableBytes]:
    """One entry per configured Engram layer, sized from engram_num_embeddings x engram_head_dim."""
    cfg = config.get("text_config", config)
    dim = int(cfg["engram_head_dim"])
    out = []
    for layer, rows in zip(cfg["engram_layer_ids"], cfg["engram_num_embeddings"], strict=True):
        rows = int(rows)
        packed = weights == "w4a8"
        out.append(TableBytes(int(layer), rows, dim, rows * dim * (1 if packed else 2),
                              rows * (dim // 32) if packed else 0, rows * dim * 2))
    return out


def accounting_lines(tables: list[TableBytes], *, world: int) -> list[str]:
    """Per layer, then the node total and what each of `world` ranks holds."""
    lines = [f"ENGRAM-TABLE layer {t.layer}: {t.rows} x {t.dim}, stored {t.stored:,} B ({t.stored / GIB:.2f} GiB: "
             f"codes {t.codes:,} + scales {t.scales:,}); as BF16 {t.bf16:,} B ({t.bf16 / GIB:.2f} GiB)" for t in tables]
    stored, bf16 = sum(t.stored for t in tables), sum(t.bf16 for t in tables)
    lines.append(f"ENGRAM-TABLES {len(tables)} layers, world {world}: {stored:,} B ({stored / GIB:.2f} GiB) in pinned "
                 f"host memory, one copy for all {world} ranks; per rank 0 B of HBM and a 1/{world} share of "
                 f"{stored // world:,} B ({stored / world / GIB:.2f} GiB); widened to BF16 {bf16:,} B "
                 f"({bf16 / GIB:.2f} GiB) = {bf16 // world:,} B ({bf16 / world / GIB:.2f} GiB) per rank")
    return lines


STAGED = "engram-tables.safetensors"  # stage_host_tables' file: every Engram table and scale, nothing else


@dataclass
class HostTable:
    layer: int
    codes: Any  # torch CPU tensor viewing the mmapped shard: uint8 (FP8 codes) or bfloat16, [rows, dim]
    scales: Any | None  # uint8 [rows, dim / 32] for FP8, else None
    path: Path
    registered: bool = False  # page-locked and mapped for the device (register=True)
    device_codes: Any | None = None  # attach_input views; retain CPU tensors above for ownership/accounting
    device_scales: Any | None = None


@dataclass(frozen=True)
class _DeviceAlias:
    """The attach_input tensor interface, retaining its CPU owner but exposing CUDA's mapped address."""

    tensor: Any
    pointer: int

    def data_ptr(self) -> int:
        return self.pointer

    def __getattr__(self, name: str) -> Any:
        return getattr(self.tensor, name)


def _header(path: Path) -> tuple[int, dict[str, Any]]:
    with path.open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        return 8 + n, json.loads(f.read(n))


def map_host_tables(checkpoint: Path, config: Mapping[str, Any] | None = None, *, register: bool = False,
                    log: Callable[[str], None] = print, world: int = 8) -> dict[int, HostTable]:
    """layer -> HostTable for every configured Engram layer of `checkpoint`, viewing its shard bytes, no copy.

    Shapes are checked against engram_num_embeddings x engram_head_dim; an FP8 table needs its `.scale`.
    `register` page-locks each table range with cudaHostRegister: read-only
    when the device supports it, else only a `stage_host_tables` directory (mapped shared and writable) registers.
    """
    import torch

    checkpoint = Path(checkpoint)
    config = config or json.loads((checkpoint / "config.json").read_text())
    cfg = config.get("text_config", config)
    index = checkpoint / "model.safetensors.index.json"
    where = (json.loads(index.read_text())["weight_map"] if index.is_file()
             else {name: p.name for p in checkpoint.glob("*.safetensors") for name in _header(p)[1]})
    maps: dict[str, mmap.mmap] = {}
    staged = (checkpoint / STAGED).is_file()
    read_only = True
    if register:
        attributes = _device_attributes(log)
        read_only = bool(attributes["HostRegisterReadOnlySupported"])
        if not read_only and not staged:
            raise RuntimeError(f"Engram host tables: this device cannot register a read-only mapping "
                               f"(cudaDevAttrHostRegisterReadOnlySupported 0), so {checkpoint}'s shards cannot be "
                               f"registered; stage them once per node with engram_host.stage_host_tables(checkpoint, "
                               f"<tmpfs dir>) and map that directory")

    def view(name: str) -> tuple[Any, str, Path]:
        shard = checkpoint / where[name]
        base, header = _header(shard)
        entry = header[name]
        if shard.name not in maps:
            with shard.open("r+b" if staged else "rb") as f:  # a staged tmpfs file is shared and writable
                maps[shard.name] = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_WRITE if staged else mmap.ACCESS_READ)
        lo, hi = entry["data_offsets"]
        dtype = torch.bfloat16 if entry["dtype"] == "BF16" else torch.uint8
        with warnings.catch_warnings():  # read-only by design: the tables are never written
            warnings.simplefilter("ignore", UserWarning)
            flat = torch.frombuffer(maps[shard.name], dtype=dtype, count=(hi - lo) // _WIDTH[entry["dtype"]],
                                    offset=base + lo)
        return flat.view(*entry["shape"]), entry["dtype"], shard

    tables: dict[int, HostTable] = {}
    for layer, rows in zip(cfg["engram_layer_ids"], cfg["engram_num_embeddings"], strict=True):
        prefix = next((p for p in (f"layers.{layer}.engram.embed", f"model.layers.{layer}.engram.embed")
                       if f"{p}.weight" in where), None)
        if prefix is None:
            raise KeyError(f"Engram layer {layer}: no engram.embed.weight in {checkpoint}")
        codes, dtype, shard = view(f"{prefix}.weight")
        if tuple(codes.shape) != (int(rows), int(cfg["engram_head_dim"])):
            raise ValueError(f"Engram layer {layer}: table {tuple(codes.shape)}, config "
                             f"{(int(rows), int(cfg['engram_head_dim']))}")
        scales = None
        if dtype == "F8_E4M3":
            if f"{prefix}.scale" not in where:
                raise KeyError(f"Engram layer {layer}: FP8 table without {prefix}.scale")
            scales = view(f"{prefix}.scale")[0]
            if tuple(scales.shape) != (codes.shape[0], codes.shape[1] // 32):
                raise ValueError(f"Engram layer {layer}: scale {tuple(scales.shape)} for table {tuple(codes.shape)}")
        elif dtype != "BF16":
            raise ValueError(f"Engram layer {layer}: table dtype {dtype}; the gather reads F8_E4M3 or BF16")
        table = HostTable(int(layer), codes, scales, shard)
        tables[int(layer)] = table
    if register:
        _register(list(tables.values()), read_only=read_only and not staged, log=log)
    weights = "w4a8" if any(t.scales is not None for t in tables.values()) else "bf16"
    for line in accounting_lines(table_bytes(config, weights=weights), world=world):
        log(line)
    return tables


def stage_host_tables(checkpoint: Path, out_dir: Path, config: Mapping[str, Any] | None = None, *,
                      log: Callable[[str], None] = print) -> Path:
    """Once per node, before the ranks map: every Engram table (and FP8 scale) of `checkpoint` copied into one
    safetensors file `out_dir`/engram-tables.safetensors, with config.json beside it, so `map_host_tables(out_dir)`
    maps it. `out_dir` is a tmpfs (/dev/shm) for a device without read-only registration. Written under a temporary
    name and renamed, so a rank never maps a half-written file. Returns the file."""
    import os
    import shutil
    import time

    checkpoint, out_dir = Path(checkpoint), Path(out_dir)
    config = config or json.loads((checkpoint / "config.json").read_text())
    cfg = config.get("text_config", config)
    index = checkpoint / "model.safetensors.index.json"
    where = (json.loads(index.read_text())["weight_map"] if index.is_file()
             else {name: p.name for p in checkpoint.glob("*.safetensors") for name in _header(p)[1]})
    names = [name for layer in cfg["engram_layer_ids"] for p in (f"layers.{layer}.engram.embed",
                                                                 f"model.layers.{layer}.engram.embed")
             for name in (f"{p}.weight", f"{p}.scale") if name in where]
    sources, header, offset = [], {}, 0
    for name in names:
        shard = checkpoint / where[name]
        base, entries = _header(shard)
        lo, hi = entries[name]["data_offsets"]
        header[name] = {"dtype": entries[name]["dtype"], "shape": entries[name]["shape"],
                        "data_offsets": [offset, offset + hi - lo]}
        sources.append((shard, base + lo, hi - lo))
        offset += hi - lo
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    out_dir.mkdir(parents=True, exist_ok=True)
    final, tmp = out_dir / STAGED, out_dir / f".{STAGED}.{os.getpid()}"
    t0 = time.monotonic()
    with tmp.open("wb") as out:
        out.write(struct.pack("<Q", len(raw)) + raw)
        for shard, start, size in sources:
            with shard.open("rb") as f:
                f.seek(start)
                left = size
                while left:
                    chunk = f.read(min(left, 64 << 20))
                    if not chunk:
                        raise OSError(f"{shard}: short read at {start + size - left:,}")
                    out.write(chunk)
                    left -= len(chunk)
    os.replace(tmp, final)
    shutil.copyfile(checkpoint / "config.json", out_dir / "config.json")
    log(f"ENGRAM-STAGE: {len(names)} tensors, {offset:,} B ({offset / GIB:.2f} GiB) -> {final} in "
        f"{time.monotonic() - t0:.1f} s")
    return final


def _device_attributes(log: Callable[[str], None]) -> dict[str, int]:
    """Query the current rank's CUDA device, never implicitly device zero."""
    from cuda.bindings import runtime as cudart

    err, device = cudart.cudaGetDevice()
    if err != cudart.cudaError_t.cudaSuccess:
        raise RuntimeError(f"Engram cudaGetDevice failed: {err}")
    attributes = {}
    for name in ("CanUseHostPointerForRegisteredMem", "PageableMemoryAccessUsesHostPageTables", "HostRegisterReadOnlySupported"):
        err, value = cudart.cudaDeviceGetAttribute(getattr(cudart.cudaDeviceAttr, f"cudaDevAttr{name}"), device)
        if err != cudart.cudaError_t.cudaSuccess:
            raise RuntimeError(f"Engram cudaDevAttr{name} on device {device} failed: {err}")
        attributes[name] = int(value)
    log(f"ENGRAM-REGISTER device {device}: " + ", ".join(f"{name}={value}" for name, value in attributes.items()))
    return attributes


def _register(tables: list[HostTable], *, read_only: bool = True, log: Callable[[str], None] = print) -> None:
    """Page-lock the union of table pages and retain CUDA's device alias for task attachment.
    `read_only` adds cudaHostRegisterReadOnly, which a read-only file mapping needs; a staged tmpfs file goes without."""
    from cuda.bindings import runtime as cudart

    flags = cudart.cudaHostRegisterMapped | cudart.cudaHostRegisterPortable
    if read_only:
        flags |= cudart.cudaHostRegisterReadOnly
    page = mmap.PAGESIZE
    ranges = []
    for table in tables:
        for tensor in (table.codes, table.scales):
            if tensor is None:
                continue
            lo = tensor.data_ptr() // page * page
            hi = -(-(tensor.data_ptr() + tensor.numel() * tensor.element_size()) // page) * page
            ranges.append((lo, hi))
    # Packed codes/scales (and adjacent layers) can share a page. Register it only once.
    merged = []
    for lo, hi in sorted(ranges):
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    aliases = []
    for lo, hi in merged:
        (err,) = cudart.cudaHostRegister(lo, hi - lo, flags)
        if err != cudart.cudaError_t.cudaSuccess:
            raise RuntimeError(f"cudaHostRegister of Engram tables ({hi - lo:,} B) failed: {err}")
        err, alias = cudart.cudaHostGetDevicePointer(lo, 0)
        if err != cudart.cudaError_t.cudaSuccess or not alias:
            raise RuntimeError(f"Engram cudaHostGetDevicePointer failed: {err}, pointer {alias}")
        aliases.append((lo, hi, int(alias)))
        log(f"ENGRAM-REGISTER range: host=0x{lo:x} device=0x{int(alias):x} bytes={hi - lo} identical={int(alias) == lo}")
    for table in tables:
        for name in ("codes", "scales"):
            tensor = getattr(table, name)
            if tensor is not None:
                pointer = tensor.data_ptr()
                lo, _, alias = next(r for r in aliases if r[0] <= pointer < r[1])
                device = alias + pointer - lo
                setattr(table, f"device_{name}", tensor if device == pointer else _DeviceAlias(tensor, device))
        table.registered = True
    log(f"ENGRAM-REGISTER total: {sum(hi - lo for lo, hi in merged)} bytes in {len(merged)} ranges")


def token_table(tokenizer: Path) -> Any:
    """The Engram compression lut, int32 [vocab]: raw token id -> compressed id, for meta `engram_token_table`.

    DeepInfer's CompressedVocabulary (deepinfer/model_executor/models/v4_modules/engram_metadata.py:24-52), which
    CompressedTokenizer.initialize (engram.py:45-53) takes as lookup_table: decode each id alone with its special
    tokens, normalize the text (NFKC, NFD, strip accents, lowercase, collapse whitespace, strip, a lone space kept),
    and number the distinct keys in id order. A piece that is not valid UTF-8 keys on its raw vocabulary spelling.
    """
    import numpy as np
    from tokenizers import Regex, Tokenizer, normalizers

    tok = Tokenizer.from_file(str(tokenizer))
    pad = tok.token_to_id("<\uff5c\u2581pad\u2581\uff5c>")
    if pad != 2:
        raise ValueError(f"{tokenizer}: the pad token is id {pad}; DeepInfer's compression expects 2")
    sentinel = "\ue000"
    normalizer = normalizers.Sequence([
        normalizers.NFKC(), normalizers.NFD(), normalizers.StripAccents(), normalizers.Lowercase(),
        normalizers.Replace(Regex(r"[ \t\r\n]+"), " "), normalizers.Replace(Regex(r"^ $"), sentinel),
        normalizers.Strip(), normalizers.Replace(sentinel, " ")])
    keys: dict[str, int] = {}
    table = []
    for token_id in range(tok.get_vocab_size()):
        text = tok.decode([token_id], skip_special_tokens=False)
        key = tok.id_to_token(token_id) if "\ufffd" in text else (normalizer.normalize_str(text) or text)
        table.append(keys.setdefault(key, len(keys)))
    return np.asarray(table, dtype=np.int32)


def _deepinfer_table(tokenizer: Path) -> Any:
    """DeepInfer's own lookup_table on the same file. engram_metadata imports tile_kernels at module level and never
    uses it for the vocabulary, so a missing one is stood in by an empty module for this import."""
    import importlib.util
    import types

    if importlib.util.find_spec("tile_kernels") is None:
        sys.modules.setdefault("tile_kernels", types.ModuleType("tile_kernels"))
    from deepinfer.model_executor.models.v4_modules.engram_metadata import CompressedVocabulary

    return CompressedVocabulary(str(tokenizer)).lookup_table


def _lut_verdict(tokenizer: Path, config: Mapping[str, Any]) -> int:
    """ENGRAM-LUT: PASS when token_table equals DeepInfer's computation on the same file and fits the config."""
    import hashlib

    import numpy as np

    cfg = config.get("text_config", config)
    ours, theirs = token_table(tokenizer), _deepinfer_table(tokenizer)
    ids = int(ours.max()) + 1
    digest = hashlib.sha256(ours.astype("<i4").tobytes()).hexdigest()
    want_ids, vocab = int(cfg.get("engram_compressed_vocab_size") or 0), int(cfg["vocab_size"])
    pad = int(cfg.get("engram_pad_token_id", 2))
    equal = ours.shape == theirs.shape and bool(np.array_equal(ours, theirs))
    off = []
    if not equal:
        off.append(f"differs from DeepInfer's CompressedVocabulary at "
                   f"{int((ours != theirs).sum()) if ours.shape == theirs.shape else 'every'} ids")
    if ids != want_ids:
        off.append(f"{ids} compressed ids, config engram_compressed_vocab_size {want_ids}")
    if len(ours) > vocab:
        off.append(f"{len(ours)} entries, config vocab_size {vocab}")
    print(f"ENGRAM-LUT: {'FAIL ' + '; '.join(off) + '; ' if off else 'PASS '}{len(ours):,} entries, compressed to "
          f"{ids:,} ids, sha256 {digest}; pad {pad} -> {int(ours[pad])}; DeepInfer's CompressedVocabulary "
          f"(engram_metadata.py:24-52) on the same file {'equal' if equal else 'NOT equal'}"
          f"; config vocab_size {vocab}, engram_compressed_vocab_size {want_ids}")
    return 1 if off else 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m superinfer.mpk.adapters.mirage.engram_host",
                                description=__doc__.splitlines()[0])
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--config", type=Path, help="config.json: the table byte accounting only")
    src.add_argument("--map", type=Path, metavar="DIR", help="a checkpoint: map every Engram table, no copy")
    src.add_argument("--stage", type=Path, metavar="DIR", help="a checkpoint: copy its Engram tables to --to, once")
    p.add_argument("--to", type=Path, metavar="SHM_DIR", help="with --stage: the tmpfs directory to write")
    p.add_argument("--lut", type=Path, metavar="TOKENIZER_JSON",
                   help="with --config: build the compression lut and check it against DeepInfer's on the same file")
    p.add_argument("--world", type=int, default=8)
    p.add_argument("--weights", choices=("w4a8", "bf16"), default="w4a8", help="with --config: the table format")
    p.add_argument("--plan", choices=("host", "decoder"),
                   help="with --config: plan the host-resident module or the decoder and print the SM90 wiring verdict")
    a = p.parse_args(argv)
    if a.lut:
        if not a.config:
            p.error("--lut needs --config")
        return _lut_verdict(a.lut, json.loads(a.config.read_text()))
    if a.plan:
        if not a.config:
            p.error("--plan needs --config")
        return _plan_verdict(json.loads(a.config.read_text()), a.plan, a.world)
    if a.config:
        for line in accounting_lines(table_bytes(json.loads(a.config.read_text()), weights=a.weights), world=a.world):
            print(line)
        return 0
    if a.stage:
        if not a.to:
            p.error("--stage needs --to")
        stage_host_tables(a.stage, a.to)
        return _stage_verdict(a.stage, a.to)
    map_host_tables(a.map, world=a.world)
    return 0


def _stage_verdict(checkpoint: Path, staged: Path) -> int:
    """ENGRAM-STAGE: PASS when every staged table and scale equals the checkpoint's, byte for byte."""
    import torch

    quiet: Callable[[str], None] = lambda _: None
    source, copy = map_host_tables(checkpoint, log=quiet), map_host_tables(staged, log=quiet)
    off = [f"layer {k} {part}" for k, t in source.items() for part, a, b in
           (("codes", t.codes, copy[k].codes if k in copy else None),
            ("scales", t.scales, copy[k].scales if k in copy else None))
           if (a is None) != (b is None) or a is not None and not torch.equal(a.view(torch.uint8), b.view(torch.uint8))]
    stored = sum(t.codes.numel() * t.codes.element_size() + (0 if t.scales is None else t.scales.numel())
                 for t in source.values())
    print(f"ENGRAM-STAGE: {'FAIL' if off else 'PASS'} layers {sorted(source)}, {stored:,} B staged in "
          f"{staged / STAGED}: " + (f"{', '.join(off)} differ from {checkpoint}'s" if off
                                    else f"equal to {checkpoint}'s tables byte for byte"))
    return 1 if off else 0


def _plan_verdict(config: Mapping[str, Any], which: str, world: int) -> int:
    """ENGRAM-PLAN: PASS when every Engram op wires to an SM90 kernel with no refusal; REFUSED with the wiring's
    reason. `decoder` is build_v41_graph with the hc trunk, the plan Engram is spliced into."""
    from superinfer.mpk.adapters.mirage import wire
    from superinfer.mpk.builders.engram import build_engram_host_plan

    if which == "host":
        plan = build_engram_host_plan(config)
    else:
        from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph

        plan = build_v41_graph(dict(config), seq_len=8, max_new=1)
    try:
        wire.require_engram_support(plan)
    except wire.WiringError as error:
        print(f"ENGRAM-PLAN: REFUSED {which}: {error}")
        return 1
    if which == "host":
        wire.resolve(plan)  # the module plan is all Engram: every op wires
    # the decoder's other kinds (the hc ops) wire or refuse on their own; this verdict is the Engram chain's
    for op in plan.ops:
        if op.name.startswith("engram_"):
            print(f"OP layer {op.layer} {op.name} -> {wire.kernel_of(op)} ({op.attrs.get('residency', 'device')})")
    for line in accounting_lines(table_bytes(config), world=world):
        print(line)
    names = sorted({op.name for op in plan.ops if op.name.startswith("engram_")})
    print(f"ENGRAM-PLAN: PASS {which}: layers {list(plan.engram_layer_ids)}, ops {', '.join(names)}, no refusal")
    return 0


if __name__ == "__main__":
    sys.exit(main())
