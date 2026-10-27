"""G1, black-box: scripts/convert-w4a8.py on tiny synthetic checkpoints. What is asserted is its verdict line
(`CONVERT PASS` / `CONVERT FAIL`), its exit code, and the manifest and shards it writes.

- a BF16 checkpoint converts to the release format, every requantised group exact (the widened values fit);
- the release layout converts to itself losslessly, the same input giving the same bytes; a non-empty output is
  refused;
- MXFP8 experts requantise to FP4, recorded as lossy with a nonzero measured error;
- an unknown name, an orphan scale or a NaN scale is refused by name.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from superinfer.mpk.builders import packed, weights
from tests.mpk._checkpoint import write_shard

REPO = Path(__file__).resolve().parents[2]
MANIFEST = "w4a8-manifest.json"


def convert(*args: Path | str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(REPO / "scripts/convert-w4a8.py"), *map(str, args)],
                          capture_output=True, text=True, cwd=REPO, timeout=300)


def passed(done: subprocess.CompletedProcess, out: Path) -> dict:
    assert done.returncode == 0 and done.stdout.splitlines()[-1].startswith("CONVERT PASS: "), done.stdout + done.stderr
    return json.loads((out / MANIFEST).read_text())


def refused(done: subprocess.CompletedProcess) -> str:
    text = (done.stdout + done.stderr).strip()
    assert done.returncode != 0 and "CONVERT FAIL: " in text, text
    return text


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """The tiny synthetic checkpoint in BF16 (the widened release values) and in the release layout, same draws."""
    root = tmp_path_factory.mktemp("convert")
    for quant in ("widened", "packed"):
        weights.write_synthetic(root / quant, layers=2, experts=8, tiny=True, quant=quant)
    return root


@pytest.mark.portable
def test_a_bf16_checkpoint_converts_to_the_release_codes(tiny, tmp_path) -> None:
    manifest = passed(convert(tiny / "widened", tmp_path / "w4a8"), tmp_path / "w4a8")
    quantised = [g for g in manifest["groups"] if not g["lossless"]]
    assert quantised and all(g["source"]["dtype"] == "BF16" for g in quantised)
    assert {g["format"] for g in quantised} == {packed.FP4, packed.FP8}
    assert all(g["max_abs_error"] == 0.0 for g in quantised)  # the widened values are exact in the target format


@pytest.mark.portable
def test_the_release_layout_converts_to_itself_deterministically(tiny, tmp_path) -> None:
    first = passed(convert(tiny / "packed", tmp_path / "a"), tmp_path / "a")
    second = passed(convert(tiny / "packed", tmp_path / "b"), tmp_path / "b")
    assert first == second and first["lossless"]
    assert first["shards"] and all(s["sha256"] for s in first["shards"])
    for row in first["shards"]:
        assert (tmp_path / "a" / row["shard"]).read_bytes() == (tmp_path / "b" / row["shard"]).read_bytes()
    assert "is not empty; refusing to overwrite" in refused(convert(tiny / "packed", tmp_path / "a"))


def _mxfp8_checkpoint(root: Path, *, nan: bool = False) -> None:
    """One FP8 expert with per-row-32 scales (MXFP8) next to an embedding."""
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


@pytest.mark.portable
def test_mxfp8_experts_requantise_to_fp4_and_the_error_is_recorded(tmp_path) -> None:
    _mxfp8_checkpoint(tmp_path / "src")
    manifest = passed(convert(tmp_path / "src", tmp_path / "out"), tmp_path / "out")
    (group,) = [g for g in manifest["groups"] if g["format"] == packed.FP4]
    assert (group["source"]["dtype"], group["target"]["dtype"], group["lossless"]) == ("F8_E4M3", "I8", False)
    assert group["max_abs_error"] > 0


@pytest.mark.portable
@pytest.mark.parametrize("bad, named", [
    ({"layers.0.attn.wq_c.weight": ("BF16", (64, 64))}, "layers.0.attn.wq_c.weight"),
    ({"layers.0.attn.wq_a.scale": ("F8_E8M0", (2, 2))}, "layers.0.attn.wq_a.scale"),
    ({"layers.0.attn_norm.weight": ("F8_E4M3", (64,))}, "layers.0.attn_norm.weight"),
    ({"layers.0.attn.wq_a.weight": ("F8_E4M3", (64, 64)), "layers.0.attn.wq_a.scale": ("F8_E8M0", (2, 2), 255)},
     "layers.0.attn.wq_a.scale: byte 255"),
])
def test_what_no_rule_takes_is_refused_by_name(tmp_path, bad, named) -> None:
    tensors = {"embed.weight": ("BF16", (4, 64), bytes(4 * 64 * 2))}
    for name, (dtype, shape, *nan) in bad.items():
        n = int(np.prod(shape)) * (2 if dtype == "BF16" else 1)
        data = bytearray([127] * n if dtype == "F8_E8M0" else n)
        if nan:
            data[2] = nan[0]
        tensors[name] = (dtype, shape, bytes(data))
    (tmp_path / "src").mkdir()
    write_shard(tmp_path / "src" / "model.safetensors", tensors)
    assert named in refused(convert(tmp_path / "src", tmp_path / "out"))
