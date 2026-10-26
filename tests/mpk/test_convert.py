"""G1: scripts/convert-w4a8.py, one script, one contract (superinfer/mpk/builders/convert.py RULES).

- every release tensor matches exactly one rule, and on the release the conversion is a lossless copy of the same bytes;
- a BF16 checkpoint converts to the same codes and scales the release format holds, and the result maps packed;
- the same input gives the same bytes; an unknown name, an orphan or misshapen scale, or a NaN is refused by name;
- MXFP8 experts requantise to FP4, recorded as lossy with the measured error.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from superinfer.mpk.builders import convert, packed, weights
from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph
from tests.mpk._checkpoint import write_shard

REPO = Path(__file__).resolve().parents[2]


def _release_tensors() -> dict[str, tuple[str, tuple[int, ...]]]:
    return {n: (t.dtype, t.shape) for n, t in weights.release_index().tensors.items()}


@pytest.mark.portable
def test_every_release_tensor_has_exactly_one_rule_and_the_release_converts_losslessly() -> None:
    tensors = _release_tensors()
    manifest = convert.dry_run(tensors)
    assert manifest["tensors_out"] == len(tensors) and manifest["lossless"]
    assert manifest["bytes_out"] == weights.release_index().total_bytes  # the same bytes, re-sharded
    formats = {g["group"]: (g["format"], g["source"]["dtype"], g["target"]["dtype"]) for g in manifest["groups"]}
    assert formats["layers.{L}.ffn.experts.{e}.w1.weight"] == (packed.FP4, "I8", "I8")
    assert formats["layers.{L}.attn.wq_a.weight"] == (packed.FP8, "F8_E4M3", "F8_E4M3")
    assert formats["layers.{L}.attn.indexer.wq_b.weight"] == (packed.FP8, "F8_E4M3", "F8_E4M3")
    assert formats["layers.{L}.engram.embed.weight"] == (convert.FP8_ROW, "F8_E4M3", "F8_E4M3")
    assert formats["layers.{L}.ffn.gate.bias"] == (convert.KEEP, "F32", "F32")
    # tensors.tsv leaves the vision tower out; its names are still covered
    for name in ("vision.blocks.7.attn.wqkv.weight", "vision.patch_embed.proj.bias", "aligner.w2.weight", "image_end"):
        assert convert.rule_of(name)[1] == convert.KEEP
    shards = [s["shard"] for s in manifest["shards"]]
    assert "model-w4a8-layer-000.safetensors" in shards and "model-w4a8-engram-014.safetensors" in shards


@pytest.mark.portable
@pytest.mark.parametrize("bad, named", [
    ({"layers.0.attn.wq_c.weight": ("BF16", (64, 64))}, "layers.0.attn.wq_c.weight"),
    ({"layers.0.attn.wq_a.scale": ("F8_E8M0", (2, 2))}, "layers.0.attn.wq_a.scale"),
    ({"layers.0.attn.wq_a.weight": ("F8_E4M3", (64, 64)), "layers.0.attn.wq_a.scale": ("F8_E8M0", (64, 2))},
     "layers.0.attn.wq_a.weight"),
    ({"layers.0.ffn.experts.0.w1.weight": ("I8", (64, 32))}, "layers.0.ffn.experts.0.w1.weight"),
    ({"layers.0.attn_norm.weight": ("F8_E4M3", (64,))}, "layers.0.attn_norm.weight"),
    ({"layers.0.attn.wq_a.weight": ("BF16", (64, 48))}, "48 columns"),
])
def test_what_no_rule_takes_is_refused_by_name(bad, named) -> None:
    with pytest.raises(convert.ConversionError) as refused:
        convert.plan({"embed.weight": ("BF16", (8, 64)), **bad})
    assert named in str(refused.value) and "\n" not in str(refused.value)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """The tiny synthetic checkpoint in BF16 (the widened release values) and in the release layout, same draws."""
    root = tmp_path_factory.mktemp("convert")
    for quant in ("widened", "packed"):
        weights.write_synthetic(root / quant, layers=2, experts=8, tiny=True, quant=quant)
    return root


def _tensor(root: Path, name: str) -> bytes:
    src = convert.read_sources(root)[name]
    with (root / src.shard).open("rb") as f:
        f.seek(src.start)
        return f.read(src.nbytes)


def test_a_bf16_checkpoint_converts_to_the_release_codes_and_maps_packed(tiny, tmp_path) -> None:
    out = tmp_path / "w4a8"
    done = subprocess.run([sys.executable, str(REPO / "scripts/convert-w4a8.py"), str(tiny / "widened"), str(out)],
                          capture_output=True, text=True, cwd=REPO, timeout=300)
    assert done.returncode == 0 and done.stdout.startswith("CONVERT PASS"), done.stdout + done.stderr
    manifest = json.loads((out / convert.MANIFEST).read_text())
    quantised = [g for g in manifest["groups"] if not g["lossless"]]
    assert quantised and all(g["source"]["dtype"] == "BF16" for g in quantised)
    assert all(g["max_abs_error"] == 0.0 for g in quantised)  # the widened values are exact in the target format
    reference = convert.read_sources(tiny / "packed")
    converted = convert.read_sources(out)
    assert set(converted) == set(reference)
    exponents = 0
    for name, src in reference.items():
        if name.endswith(".scale"):
            continue
        if packed.scale_name(name) not in reference:  # kept tensors: byte-for-byte
            assert _tensor(out, name) == _tensor(tiny / "packed", name), name
            continue
        # packed: the same values. Not always the same bytes: where a block's max rounded onto a power of two, its
        # BF16 widening also fits one exponent lower, and the encoding with the smaller scale is just as exact.
        fmt = packed.FP4 if src.dtype == "I8" else packed.FP8
        sname = packed.scale_name(name)
        decoded = [packed.dequantize(fmt, np.frombuffer(_tensor(r, name), np.uint8).reshape(c[name].shape),
                                     np.frombuffer(_tensor(r, sname), np.uint8).reshape(c[sname].shape))
                   for r, c in ((out, converted), (tiny / "packed", reference))]
        assert np.array_equal(*decoded), name
        exponents += _tensor(out, sname) != _tensor(tiny / "packed", sname)
    assert exponents < len(reference) // 2  # the re-encoding differs only at those boundary blocks
    cfg = json.loads((out / "config.json").read_text())
    plan = build_v41_graph(cfg, seq_len=31, max_new=1)
    pmap = weights.map_parameters(weights.open_checkpoint(out), plan)
    assert pmap.unmapped_ops == [] and len(pmap.packed) == sum(g["count"] for g in quantised)


def test_the_release_layout_converts_to_itself_deterministically(tiny, tmp_path) -> None:
    first = convert.convert(tiny / "packed", tmp_path / "a")
    second = convert.convert(tiny / "packed", tmp_path / "b")
    assert first == second and first["lossless"]
    assert all(s["sha256"] for s in first["shards"])
    for row in first["shards"]:
        assert (tmp_path / "a" / row["shard"]).read_bytes() == (tmp_path / "b" / row["shard"]).read_bytes()
    for name in convert.read_sources(tiny / "packed"):
        assert _tensor(tmp_path / "a", name) == _tensor(tiny / "packed", name), name
    with pytest.raises(convert.ConversionError, match="not empty"):
        convert.convert(tiny / "packed", tmp_path / "a")


def _mxfp8_checkpoint(root: Path, *, nan: bool = False) -> np.ndarray | None:
    """One FP8 expert with per-row-32 scales (MXFP8) next to an embedding; returns its float values."""
    rng = np.random.default_rng(3)
    values = (rng.standard_normal((64, 64)) * np.exp2(rng.integers(-4, 3, (64, 1)))).astype(np.float32)
    groups = values.reshape(64, 2, 32)
    e = packed._exponents(np.abs(groups).max(axis=-1), 448.0)
    codes = packed.fp8_encode(groups / np.ldexp(1.0, e)[..., None]).reshape(64, 64).astype(np.uint8)
    scale = (e + 127).astype(np.uint8)
    if nan:
        scale[3, 1] = 255
    root.mkdir()
    write_shard(root / "model.safetensors", {
        "embed.weight": ("BF16", (4, 64), bytes(4 * 64 * 2)),
        "layers.0.ffn.experts.0.w1.weight": ("F8_E4M3", (64, 64), codes.tobytes()),
        "layers.0.ffn.experts.0.w1.scale": ("F8_E8M0", (64, 2), scale.tobytes())})
    return None if nan else convert._mxfp8_values(codes, scale)


def test_mxfp8_experts_requantise_to_fp4_and_the_error_is_recorded(tmp_path) -> None:
    values = _mxfp8_checkpoint(tmp_path / "src")
    manifest = convert.convert(tmp_path / "src", tmp_path / "out")
    (group,) = [g for g in manifest["groups"] if g["format"] == packed.FP4]
    assert (group["source"]["dtype"], group["target"]["dtype"], group["lossless"]) == ("F8_E4M3", "I8", False)
    codes = np.frombuffer(_tensor(tmp_path / "out", "layers.0.ffn.experts.0.w1.weight"), np.uint8).reshape(64, 32)
    scale = np.frombuffer(_tensor(tmp_path / "out", "layers.0.ffn.experts.0.w1.scale"), np.uint8).reshape(64, 2)
    err = np.abs(packed.dequantize(packed.FP4, codes, scale) - values)
    assert group["max_abs_error"] == pytest.approx(float(err.max())) and err.max() > 0
    # FP4 round to nearest: within half the widest E2M1 step (2, between 4 and 6) of each group's scale
    step = np.repeat(np.ldexp(1.0, scale.astype(np.int32) - 127), 32, 1)
    assert (err <= step + 1e-12).all()


def test_a_nan_scale_is_refused(tmp_path) -> None:
    _mxfp8_checkpoint(tmp_path / "src", nan=True)
    src = tmp_path / "src"
    # a copied FP8 dense weight whose scale holds 255
    write_shard(src / "model.safetensors", {
        "embed.weight": ("BF16", (4, 64), bytes(4 * 64 * 2)),
        "layers.0.attn.wq_a.weight": ("F8_E4M3", (64, 64), bytes(64 * 64)),
        "layers.0.attn.wq_a.scale": ("F8_E8M0", (2, 2), bytes([127, 127, 255, 127]))})
    with pytest.raises(convert.ConversionError, match=r"layers\.0\.attn\.wq_a\.scale: byte 255"):
        convert.convert(src, tmp_path / "out")
