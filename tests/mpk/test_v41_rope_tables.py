"""Every weight the Mirage wiring reads exists after `fuse_weights`, the derived RoPE tables included.

Black box: the plan says which (op, key) weights exist and at what shape, the wiring's own registrars say which they
read; a synthetic `ParameterMap` stands for the checkpoint. On the CPU, no device: tensors on torch's meta device.
Not portable: it drives the Mirage adapter's registrars.
"""

from __future__ import annotations

import json
import math
from typing import Any

import pytest
import torch

from superinfer.mpk.adapters.mirage import wire
from superinfer.mpk.builders import weights
from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph

FULL = json.loads(weights.FIXTURE_CONFIG.read_text())


class _Tensor:
    def __init__(self, dims: tuple[int, ...]) -> None:
        self.dims = tuple(dims)

    def dim(self, i: int) -> int:
        return self.dims[i]


class _Kernel:
    """Stands where PersistentKernel stands: every tensor-making call returns a shaped stand-in, every layer call is
    accepted."""

    max_num_batched_tokens = max_num_batched_requests = 1

    def new_tensor(self, *, dims: tuple[int, ...], **_: Any) -> _Tensor:
        return _Tensor(dims)

    def attach_input(self, *, torch_tensor: Any, **_: Any) -> _Tensor:
        return _Tensor(torch_tensor.shape)

    def view(self, t: _Tensor, dims: list[int]) -> _Tensor:
        return _Tensor(tuple(dims))

    def narrow(self, t: _Tensor, dim: int, start: int, length: int) -> _Tensor:
        return _Tensor(t.dims[:dim] + (length,) + t.dims[dim + 1:])

    def split(self, t: _Tensor, n: int, dim: int) -> list[_Tensor]:
        return [_Tensor(t.dims[:dim] + (t.dims[dim] // n,) + t.dims[dim + 1:]) for _ in range(n)]

    def shuffle_tensors(self, tensors: list[_Tensor], dim: int, *_: Any) -> _Tensor:
        return _Tensor(tensors[0].dims[:dim] + (sum(t.dims[dim] for t in tensors),) + tensors[0].dims[dim + 1:])

    def __getattr__(self, method: str) -> Any:
        if not method.endswith("_layer"):
            raise AttributeError(method)
        return lambda **kw: None


class _Reads(dict):
    """The fused weights, recording each (op index, key) the wiring reads."""

    def __init__(self, fused: dict) -> None:
        super().__init__(fused)
        self.read: set[tuple[int, str]] = set()

    def get(self, key: Any, default: Any = None) -> Any:
        self.read.add(key)
        return super().get(key, default)


def _synthetic_map(plan: Any, cfg: dict) -> tuple[weights.ParameterMap, dict[str, Any]]:
    """One meta tensor per plan weight the checkpoint stores, at the plan's shape; none for the computed ones."""
    pmap, tensors = weights.ParameterMap(config=cfg), {}
    for op in plan.ops:
        for key, shape in op.weights.items():
            if key in weights.COMPUTED_WEIGHTS:
                continue
            name = f"op{op.index}.{key}"
            pmap.entries[name] = (op.index, key)
            tensors[name] = torch.empty((op.repeat * shape[0], *shape[1:]), dtype=torch.bfloat16, device="meta")
    return pmap, tensors


def _plan(layers: int = 4) -> tuple[Any, dict]:
    cfg = weights.synthetic_config(layers, 8)  # release widths, compressed layers kept: every RoPE glue kind
    return build_v41_graph(cfg, seq_len=32, max_new=8), cfg


def test_every_weight_the_wiring_reads_is_fused_at_the_declared_shape(monkeypatch) -> None:
    # grid sizing is not under test: q_b_proj's 32768 release columns have no linear task count today
    monkeypatch.setattr(wire, "_linear_tasks", lambda out_dim: 1)
    plan, cfg = _plan()
    pmap, tensors = _synthetic_map(plan, cfg)
    fused = _Reads(weights.fuse_weights(plan, pmap, tensors))
    pkm = type("pkm", (), dict.fromkeys(wire._PK_DTYPES.values()))
    meta = {k: torch.empty(1, 1, device="meta") for k in ("tokens", "input_tokens", "output_tokens")}
    w = wire._Wiring(_Kernel(), pkm, torch, plan, fused, meta)
    for op, _kernel, register in wire.resolve(plan):
        register(w, op)  # raises WiringError naming the first weight that was not loaded

    declared = {(op.index, key): op.weights[key] for op in plan.ops for key in op.weights}
    assert fused.read == declared.keys()  # the wiring reads every declared weight and nothing else
    computed = {k for k in declared if k[1] in weights.COMPUTED_WEIGHTS}
    assert computed, "the plan declares no derived weight"
    assert {plan.ops[i].name for i, _ in computed} >= {"swa_kv_store", "attn_inverse_rope", "kv_compress",
                                                       "index_k_store", "index_q_prep"}
    for (index, key), shape in declared.items():
        op = plan.ops[index]
        assert tuple(fused[(index, key)].shape) == (op.repeat * shape[0], *shape[1:]), (op.name, key)
        if key in weights.COMPUTED_WEIGHTS:
            assert fused[(index, key)].dtype == torch.float32


def test_map_parameters_does_not_report_the_derived_tables_unmapped(tmp_path) -> None:
    root = weights.write_synthetic(tmp_path / "ckpt", layers=2, experts=8, tiny=True)
    index = weights.open_checkpoint(root)
    plan = build_v41_graph(index.config, seq_len=8, max_new=8)
    assert any(weights.COMPUTED_WEIGHTS & op.weights.keys() for op in plan.ops)
    pmap = weights.map_parameters(index, plan)
    assert pmap.unmapped_ops == []
    assert not {key for _, key in pmap.entries.values()} & weights.COMPUTED_WEIGHTS
    assert pmap.config == index.config


def test_the_tables_rotate_by_position_from_zero() -> None:
    plan, cfg = _plan(layers=1)
    fused = weights.fuse_weights(plan, weights.ParameterMap(config=cfg), {})
    op = next(o for o in plan.ops if "cos" in o.weights)
    cos, sin = fused[(op.index, "cos")], fused[(op.index, "sin")]
    context = plan.seq_len + plan.max_new
    assert cos.shape == sin.shape == (context, cfg["text_config"]["qk_rope_head_dim"] // 2)
    assert torch.equal(cos[0], torch.ones_like(cos[0])) and torch.equal(sin[0], torch.zeros_like(sin[0]))
    torch.testing.assert_close(cos ** 2 + sin ** 2, torch.ones_like(cos))
    # pair 0 rotates at frequency 1 at any theta, below yarn's ramp: one radian per position
    torch.testing.assert_close(cos[:, 0], torch.tensor([math.cos(p) for p in range(context)]))
    torch.testing.assert_close(sin[:, 0], torch.tensor([math.sin(p) for p in range(context)]))


def test_no_config_is_refused_naming_the_op() -> None:
    plan, _ = _plan(layers=1)
    with pytest.raises(weights.FusionError, match=r"op swa_kv_store#\d+ .*qk_rope_head_dim"):
        weights.fuse_weights(plan, weights.ParameterMap(), {})
