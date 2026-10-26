"""The device holds one copy of the weights: each checkpoint tensor is copied into its preallocated plan weight.

The first H200 run reached 128 GB before its first launch: `MirageRuntime` uploaded every checkpoint tensor on its
own, `fuse_weights` then torch.cat'ed each group into a new plan weight, and the uploads stayed in torch's cache
(docs/reports/g6-single-card-memory.md, defect 1: about +62 GB on the 57.56 GiB fixture). `PlanWeightBuffers` lays
the plan weights out once, at their fused shapes, and `load` copies each tensor from the host into its rows.

- CPU: on the tiny BF16 synthetic and the tiny packed (FP8 / FP4) one, `finish()` equals `fuse_weights` of the same
  tensors bit for bit, every weight and every packed code and scale byte, and returns the buffers themselves;
- a checkpoint tensor that does not fit its slot is refused when the buffers are laid out, naming it;
- GPU (`SUPERINFER_RUN_GPU=1`): loading the packed synthetic through `MirageRuntime` peaks at the plan weight
  bytes plus MARGIN of torch-allocated device memory. The old path on the same checkpoint (per-tensor uploads, then
  fuse_weights) peaks at the weights plus at least its largest concatenated group, because the uploads are still live
  while each group is concatenated; the freed uploads then stay in torch's cache (reserved, not allocated), which
  is how the 57.56 GiB fixture reached 128 GB on the H200.

    SUPERINFER_RUN_GPU=1 pytest tests/mpk/test_plan_weight_buffers.py
"""

from __future__ import annotations

import os

import pytest
import torch

from superinfer.engine._safetensors import load_checkpoint
from superinfer.mpk.builders import weights
from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph
from superinfer.mpk.builders.packed_weight import PackedWeight

SYNTHETICS = {"bf16": dict(layers=2, experts=8, tiny=True),
              "packed": dict(layers=2, experts=16, tiny=True, quant="packed")}
MARGIN = 1 << 20  # the RoPE tables and torch's block rounding, on a few-MB synthetic


def _setup(tmp_path, name):
    root = weights.write_synthetic(tmp_path / name, seed=5, **SYNTHETICS[name])
    index = weights.open_checkpoint(root)
    plan = build_v41_graph(index.config, seq_len=8, max_new=8)
    return root, plan, weights.map_parameters(index, plan, packed_weights=name == "packed")


def _host_tensors(root, pmap):
    out = {}

    def keep(name, dtype, shape, data):
        if name in pmap.entries or name in pmap.scale_of:
            out[name] = torch.frombuffer(bytearray(data), dtype=getattr(torch, weights._TORCH[dtype])).reshape(shape)

    load_checkpoint(str(root), keep)
    return out


def _bits(t):
    return t.view(torch.uint8) if t.dtype == torch.uint8 else t.view(torch.int16 if t.element_size() == 2 else
                                                                      torch.int32)


@pytest.mark.portable
@pytest.mark.parametrize("name", sorted(SYNTHETICS))
def test_buffers_equal_fuse_weights_bit_for_bit(tmp_path, name):
    root, plan, pmap = _setup(tmp_path, name)
    want = weights.fuse_weights(plan, pmap, _host_tensors(root, pmap))
    buffers = weights.PlanWeightBuffers(plan, pmap, "cpu")
    held = buffers.nbytes()
    load_checkpoint(str(root), lambda n, d, s, b: buffers.load(n, d, s, b) if not pmap.skips(n) else None)
    got = buffers.finish()
    assert got.keys() == want.keys()
    packed_seen = 0
    for key, w in want.items():
        g = got[key]
        if isinstance(w, PackedWeight):
            packed_seen += 1
            assert isinstance(g, PackedWeight) and (g.fmt, g.shape) == (w.fmt, w.shape), key
            assert torch.equal(g.codes, w.codes) and torch.equal(g.scale, w.scale), key
            assert torch.equal(g.row_scales(), w.row_scales()), key
        else:
            assert g.dtype == w.dtype and g.shape == w.shape and torch.equal(_bits(g), _bits(w)), key
    assert (packed_seen > 0) == (name == "packed")
    stored = sum(w.nbytes if isinstance(w, PackedWeight) else w.numel() * w.element_size()
                 for (_, k), w in got.items() if k not in weights.COMPUTED_WEIGHTS)
    assert held == stored  # the buffers are the weights: nothing was copied again


@pytest.mark.portable
def test_a_tensor_that_does_not_fit_its_slot_is_refused_before_loading(tmp_path):
    _, plan, pmap = _setup(tmp_path, "bf16")
    name = next(n for n in pmap.entries if n.endswith("attn.wq_b.weight"))
    dtype, shape = pmap.shapes[name]
    pmap.shapes[name] = (dtype, (shape[0] + 1, *shape[1:]))
    with pytest.raises(weights.FusionError, match="weight Wq.B has .* elements, plan shape"):
        weights.PlanWeightBuffers(plan, pmap, "cpu")


@pytest.mark.gpu
def test_mirage_loading_holds_the_weights_once(tmp_path):
    if os.environ.get("SUPERINFER_RUN_GPU") != "1" or not torch.cuda.is_available():
        pytest.skip("needs SUPERINFER_RUN_GPU=1 and a CUDA device")
    from superinfer.mpk.adapters.mirage import BINDER
    from superinfer.mpk.builders.bind import bind_runtime

    reason = BINDER.unavailable()
    if reason:
        pytest.skip(f"needs the native Mirage build: {reason}")
    root, plan, pmap = _setup(tmp_path, "packed")
    want = sum(pmap.nbytes.values())  # the stored codes, scales and bf16 tensors of every plan weight
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    rt = bind_runtime(plan, device="mirage", max_batch_size=1, max_model_len=16, weights=pmap, config=pmap.config)
    load_checkpoint(str(root), rt.load_weight)
    held = rt._buffers.nbytes()
    finished = rt._wire.finish_weights(rt._buffers)
    peak = torch.cuda.max_memory_allocated() - base
    assert held == want
    assert peak <= want + MARGIN, (peak, want)
    parts: dict[tuple[int, str], int] = {}
    for slot in pmap.entries.values():
        parts[slot] = parts.get(slot, 0) + 1
    # the largest weight fuse_weights concatenates (a single-tensor weight, embed or head, is never copied)
    largest = max(w.nbytes if isinstance(w, PackedWeight) else w.numel() * w.element_size()
                  for slot, w in finished.items() if parts.get(slot, 0) > 1)
    del rt, finished
    torch.cuda.empty_cache()

    # the old path on the same checkpoint, for contrast: per-tensor uploads, then fuse_weights
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    uploads = {n: t.to("cuda") for n, t in _host_tensors(root, pmap).items()}
    fused = weights.fuse_weights(plan, pmap, uploads)
    old_peak = torch.cuda.max_memory_allocated() - base
    del fused, uploads
    assert old_peak >= want + largest, (old_peak, want, largest)
