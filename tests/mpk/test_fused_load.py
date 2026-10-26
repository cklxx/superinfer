"""Loading straight into the fused buffers (`weights.FusedLoader`, used by MirageRuntime.load_weight).

The first H200 smoke reached 128 GB after loading the 61.8 GB fixture. MirageRuntime uploaded every checkpoint tensor
on its own and `fuse_weights` concatenated them on the device. The freed per-tensor parts stayed in torch's caching
allocator, so the weights were held twice (docs/reports/g6-single-card-memory.md). FusedLoader copies each tensor
from the host into its byte range of its plan weight's one buffer instead.

- the plan weights it builds equal `fuse_weights`' bit for bit (packed and BF16 checkpoints alike), and every one of
  them is a view of a loader buffer: one allocation per plan weight part, none per checkpoint tensor;
- a missing tensor, a NaN scale and a misshapen tensor are refused by name.
"""

from __future__ import annotations

import pytest
import torch

from superinfer.engine._safetensors import load_checkpoint
from superinfer.mpk.builders import weights
from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph
from superinfer.mpk.builders.packed_weight import PackedWeight

MARGIN = 64 << 20  # bytes torch may reserve past the fused weights on the card (see the GPU test)


def _setup(root):
    index = weights.open_checkpoint(root)
    plan = build_v41_graph(index.config, seq_len=31, max_new=1)
    return plan, weights.map_parameters(index, plan)


def _reference(root, plan, pmap):
    dtypes = {"BF16": torch.bfloat16, "F32": torch.float32, "F8_E4M3": torch.uint8, "I8": torch.uint8,
              "F8_E8M0": torch.uint8}
    tensors = {}

    def keep(name, dtype, shape, data):
        if name in pmap.entries or name in pmap.scale_of:
            tensors[name] = torch.frombuffer(bytearray(data), dtype=dtypes[dtype]).reshape(shape)

    load_checkpoint(root, keep)
    return weights.fuse_weights(plan, pmap, tensors)


def _load(root, pmap):
    loader = weights.FusedLoader(pmap, "cpu")

    def take(name, dtype, shape, data):
        assert loader.load(name, dtype, tuple(shape), data) or name in pmap.unused_tensors, name

    load_checkpoint(root, take)
    return loader


@pytest.fixture(scope="module", params=["packed", "widened"])
def checkpoint(request, tmp_path_factory):
    return weights.write_synthetic(tmp_path_factory.mktemp(request.param) / "ckpt", layers=2, experts=8, tiny=True,
                                   quant=request.param)


@pytest.mark.portable
def test_the_loaded_weights_equal_fuse_weights_and_are_views_of_one_buffer_per_part(checkpoint) -> None:
    plan, pmap = _setup(checkpoint)
    want = _reference(checkpoint, plan, pmap)
    loader = _load(checkpoint, pmap)
    got = loader.fused(plan)
    assert set(got) == set(want)
    for key, ref in want.items():
        value = got[key]
        if isinstance(ref, PackedWeight):
            assert isinstance(value, PackedWeight) and (value.fmt, value.shape) == (ref.fmt, ref.shape), key
            assert torch.equal(value.codes, ref.codes) and torch.equal(value.scale, ref.scale), key
            assert torch.equal(value.row_scales(), ref.row_scales()), key
        else:
            assert value.dtype == ref.dtype and torch.equal(value, ref), key
    # one buffer per plan weight part, exactly the layout's bytes, and every weight lives inside one of them
    assert {k: b.numel() for k, b in loader.buffers.items()} == loader.sizes
    spans = [(b.data_ptr(), b.data_ptr() + b.numel()) for b in loader.buffers.values()]
    for key, value in got.items():
        if key[1] in weights.COMPUTED_WEIGHTS:
            continue
        for t in (value.codes, value.scale) if isinstance(value, PackedWeight) else (value,):
            assert any(lo <= t.data_ptr() < hi for lo, hi in spans), key
    held = sum(loader.sizes.values())
    assert held == sum(pmap.nbytes[n] if loader.slots[n].part != "plain" else loader.slots[n].nbytes
                       for n in loader.slots)
    assert len(loader.buffers) == len({(s.group, s.part) for s in loader.slots.values()})
    w13 = [s for s in loader.slots.values() if s.group[1] == "experts.w13" and s.part != "scale"]
    assert len(w13) == 2 * 8 * 2 and len({s.group for s in w13}) == 2  # 8 experts' w1 and w3, 2 layers: 2 buffers


@pytest.mark.portable
def test_a_missing_tensor_a_nan_scale_and_a_misshapen_tensor_are_refused(tmp_path) -> None:
    root = weights.write_synthetic(tmp_path / "ckpt", layers=2, experts=8, tiny=True, quant="packed")
    plan, pmap = _setup(root)
    loader = weights.FusedLoader(pmap, "cpu")
    skipped = next(n for n in pmap.packed)

    def take(name, dtype, shape, data):
        if name != skipped:
            loader.load(name, dtype, tuple(shape), data)

    load_checkpoint(root, take)
    with pytest.raises(weights.FusionError, match=f"misses checkpoint tensor {skipped}"):
        loader.fused(plan)
    scale = pmap.packed[skipped].scale
    dtype, shape = pmap.shapes[scale]
    nan = memoryview(bytes([255]) * int(torch.Size(shape).numel()))
    with pytest.raises(weights.FusionError, match=f"{scale}: a scale byte 255 is NaN"):
        weights.FusedLoader(pmap, "cpu").load(scale, dtype, shape, nan)
    with pytest.raises(weights.FusionError, match=f"{scale} arrives as"):
        weights.FusedLoader(pmap, "cpu").load(scale, dtype, (1, *shape), nan)


@pytest.mark.gpu
def test_on_the_card_memory_reserved_after_fusion_is_the_fused_bytes_within_the_margin() -> None:
    """tests/mpk/_relaunch_memory_probe.py --load-fixture 2: the G3 fixture at release widths with 2 routed experts
    per layer, bound at 2048 + 256 on the local card, loaded and fused (no launch: the sm_90a image does not
    run on SM89; a 2-column router has no task split anyway), new path and old path. torch.cuda.memory_reserved
    after loading and after fusion must be within MARGIN of the fused bytes. The fixture is written once into
    ~/.cache/superinfer/loadprobe (about 4.3 GB; /tmp is too small)."""
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    if os.environ.get("SUPERINFER_RUN_GPU") != "1" or not torch.cuda.is_available():
        pytest.skip("needs SUPERINFER_RUN_GPU=1 and a CUDA device")
    from superinfer.mpk.adapters.mirage import BINDER
    reason = BINDER.unavailable()
    if reason:
        pytest.skip(f"needs the native Mirage build: {reason}")
    root = Path(__file__).resolve().parents[2]
    work = Path.home() / ".cache" / "superinfer" / "loadprobe"
    work.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(root), *filter(None, [os.environ.get("PYTHONPATH")])])}
    rows = {}
    for old in (False, True):
        done = subprocess.run([sys.executable, str(root / "tests/mpk/_relaunch_memory_probe.py"), str(work),
                               "--load-fixture", "2", *(["--old"] if old else [])], cwd=root, capture_output=True,
                              text=True, timeout=1800, env=env)
        assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
        for line in done.stdout.splitlines():
            if line.startswith("{"):
                row = json.loads(line)
                rows[(row["event"], old)] = row
    loaded, fused = rows[("loaded", False)], rows[("fused", False)]
    # the new path holds the weights once in torch's pool. After loading: the plan weights' buffers (stored bytes).
    # After fusion: the device weight bytes (FP8 scales expanded per row, as the tasks read them) plus the RoPE tables.
    # MARGIN covers the allocator's block rounding and those tables; a second copy would be gigabytes.
    assert 0 <= loaded["torch_reserved"] - loaded["buffer_bytes"] <= MARGIN, loaded
    assert 0 <= fused["torch_reserved"] - fused["weight_bytes"] <= MARGIN, fused
    assert fused["torch_peak_reserved"] - fused["weight_bytes"] <= MARGIN, fused
    # the old path (upload per tensor, then fuse_weights) kept the freed parts in torch's cache
    old = rows[("loaded", True)]
    assert old["torch_reserved"] - old["weight_bytes"] > 4 * MARGIN, old
