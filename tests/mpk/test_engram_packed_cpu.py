"""Release Engram layouts through the real parameter map, safetensors loader and CPU port."""

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from superinfer.engine._safetensors import load_checkpoint
from superinfer.mpk.adapters.cpu.runtime import UnsupportedOpError
from superinfer.mpk.builders.bind import bind_runtime
from superinfer.mpk.builders.deepseek_v4_1 import GraphPlan
from superinfer.mpk.builders.engram import build_engram_gather_plan, build_engram_plan
from superinfer.mpk.builders.packed_weight import PackedWeight
from superinfer.mpk.builders.weights import (
    FIXTURE_CONFIG,
    PackedRefusalError,
    ParameterMap,
    map_parameters,
    open_checkpoint,
    release_index,
    synthetic_config,
)

pytestmark = pytest.mark.portable

WINDOWS = [[3, 2, 2, 2], [7, 3, 2, 2], [11, 7, 3, 2]]
HASHES = [[3, 6, 13, 29, 51, 67], [1, 7, 22, 35, 38, 66], [3, 6, 13, 23, 36, 66]]


def config() -> dict[str, Any]:
    cfg = synthetic_config(2, 8, tiny=True, widths={"hidden_size": 64, "vocab_size": 32})
    cfg["text_config"] |= dict(engram_layer_ids=[1, 14], engram_max_ngram_size=4, engram_n_heads=2,
                               engram_vocab_size=5, engram_head_dim=64, engram_num_embeddings=[72, 204],
                               engram_compressed_vocab_size=0)
    return cfg


def payload(rows: int, width: int, *, row_scales: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(rows + width)
    codes = torch.randn(rows, width, generator=generator).to(torch.float8_e4m3fn)
    scale_rows = rows if row_scales else -(-rows // 32)
    exponents = (torch.arange(scale_rows)[:, None] + 2 * torch.arange(width // 32)[None, :]) % 7 - 3
    scales = (exponents + 127).to(torch.uint8).view(torch.float8_e8m0fnu)
    # Widen independently with torch exponent arithmetic; never call the adapter's codecs.
    factors = torch.exp2(exponents.float())
    if not row_scales:
        factors = factors.repeat_interleave(32, 0)[:rows]
    widened = (codes.float() * factors.repeat_interleave(32, 1)).bfloat16()
    return codes, scales, widened


def bind(root: Path, cfg: dict[str, Any], plan: GraphPlan, tensors: dict[str, torch.Tensor]) -> tuple[Any, ParameterMap]:
    root.mkdir()
    (root / "config.json").write_text(json.dumps(cfg))
    save_file(tensors, root / "model.safetensors")
    pmap = map_parameters(open_checkpoint(root), plan)
    assert not pmap.unmapped_ops, pmap.reasons
    runtime = bind_runtime(plan, device="cpu", max_batch_size=plan.batch, max_model_len=8, weights=pmap, config=cfg)
    load_checkpoint(root, runtime.load_weight)
    return runtime, pmap


@pytest.mark.parametrize("layer,table_bytes", [(1, 101377628352), (14, 101380404048)])
def test_release_module_maps_both_scale_layouts_and_counts_exact_operand_bytes(layer: int, table_bytes: int) -> None:
    cfg = json.loads(FIXTURE_CONFIG.read_text())
    plan = build_engram_plan(cfg, layer=layer, weights="w4a8")
    pmap = map_parameters(release_index(), plan)
    assert not pmap.unmapped_ops, pmap.reasons
    table, projection = (pmap.packed[f"layers.{layer}.engram.{name}.weight"] for name in ("embed", "wkv"))
    assert table.fmt == "fp8_row32" and projection.fmt == "fp8_block32"
    assert [op.name for op in plan.ops] == ["engram_hash", "engram_gather", "engram_projection", "engram_gate"]
    assert [op.param_bytes for op in plan.ops] == [0, table_bytes, 157440000, 81920]
    assert [op.activation_bytes for op in plan.ops] == [112, 12384, 63488, 133120]
    assert plan.param_bytes == pmap.resident_bytes() == table_bytes + 157440000 + 81920


def test_bf16_module_counts_integer_windows_and_hash_ids_at_their_actual_width() -> None:
    plan = build_engram_plan(config(), layer=1, batch=3)
    assert plan.ops[0].activation_bytes == 3 * (4 + 6) * 4
    assert plan.ops[1].activation_bytes == 3 * 6 * (4 + 64 * 2)


def test_packed_hash_gather_projection_gate_execute_through_the_cpu_port(tmp_path: Path) -> None:
    cfg = config()
    plan = build_engram_plan(cfg, layer=1, batch=3, weights="w4a8")
    codes, scales, table = payload(72, 64, row_scales=True)
    pcodes, pscales, projection = payload(320, 384, row_scales=False)
    generator = torch.Generator().manual_seed(71)
    wh = torch.randn(4, 64, generator=generator).bfloat16()
    wk = torch.randn(4, 64, generator=generator).bfloat16()
    trunk = torch.randn(3, 4, 64, generator=generator).bfloat16()
    tensors = {"layers.1.engram.embed.weight": codes, "layers.1.engram.embed.scale": scales,
               "layers.1.engram.wkv.weight": pcodes, "layers.1.engram.wkv.scale": pscales,
               "layers.1.engram.q_weight": wh, "layers.1.engram.k_weight": wk}
    runtime, pmap = bind(tmp_path / "packed", cfg, plan, tensors)
    try:
        inputs = {"ngram_token_ids": torch.tensor(WINDOWS, dtype=torch.int32), "engram_hidden": trunk}
        result = runtime.execute(inputs)
        expected_rows = table[torch.tensor(HASHES)]
        kv = torch.nn.functional.linear(expected_rows.flatten(1), projection).reshape(3, 5, 64)
        x, k, v = (a.float().numpy().astype(np.float64) for a in (trunk, kv[:, :4], kv[:, 4]))
        q = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + cfg["text_config"]["rms_norm_eps"])
        k = k / np.sqrt(np.mean(k * k, axis=-1, keepdims=True) + cfg["text_config"]["rms_norm_eps"])
        dot = np.sum(q * wh.float().numpy() * k * wk.float().numpy(), axis=-1) / np.sqrt(64)
        gate = 1 / (1 + np.exp(-np.sign(dot) * np.sqrt(np.maximum(np.abs(dot), 1e-6))))
        expected = torch.from_numpy(x + gate[..., None] * v[:, None]).bfloat16()
        assert np.any(dot < 0) and np.any(dot > 0)
        assert torch.equal(result["engram_hash_ids"], torch.tensor(HASHES, dtype=torch.int32))
        assert torch.equal(result["engram_rows"], expected_rows)
        assert torch.equal(result["engram_kv"], kv)
        assert torch.equal(result["engram_output"], expected)
        assert not torch.equal(expected, trunk)
        assert torch.equal(result["engram_rows"][0, 0], result["engram_rows"][2, 0])
        inputs["image_token_mask"] = torch.tensor([False, True, False])
        masked = runtime.execute(inputs)
        assert (masked["engram_hash_ids"][1] == -1).all()
        assert torch.equal(masked["engram_rows"][1], torch.zeros_like(expected_rows[1]))
        assert torch.equal(masked["engram_output"][1], trunk[1])
        assert torch.equal(masked["engram_output"][[0, 2]], expected[[0, 2]])
        assert all(isinstance(runtime.weight(plan.ops[i]), PackedWeight) for i in (1, 2))
        assert runtime.resident_weight_bytes() == pmap.resident_bytes() == plan.param_bytes
        assert runtime.resident_weight_bytes() < table.numel() * 2 + projection.numel() * 2 + wh.numel() * 4
    finally:
        runtime.close()


def test_packed_local_block_uses_its_origin_and_refuses_every_remote_id(tmp_path: Path) -> None:
    cfg = config()
    plan = build_engram_gather_plan(cfg, layer=1, row_range=(64, 72), weights="w4a8")
    # An explicit row-gather subplan accepts IDs from the caller, as a rank does.
    plan = replace(plan, ops=[replace(plan.ops[1], index=0)])
    codes, scales, table = payload(72, 64, row_scales=True)
    runtime, pmap = bind(tmp_path / "block", cfg, plan,
                         {"layers.1.engram.embed.weight": codes[64:].contiguous(),
                          "layers.1.engram.embed.scale": scales[64:].contiguous()})
    try:
        ids = torch.tensor([[64, 71, 65, 65, -1, 70]], dtype=torch.int32)
        rows = runtime.execute({"engram_hash_ids": ids})["engram_rows"]
        assert torch.equal(rows[0, :4], table[torch.tensor([64, 71, 65, 65])])
        assert torch.equal(rows[0, 4], torch.zeros(64, dtype=torch.bfloat16))
        assert torch.equal(rows[0, 5], table[70])
        assert runtime.resident_weight_bytes() == pmap.resident_bytes() == 8 * (64 + 2)
        for row in (-2, 63, 72):
            with pytest.raises(UnsupportedOpError, match=rf"row {row} is outside local block.*engram_nvshmem_get"):
                runtime.execute({"engram_hash_ids": torch.full_like(ids, row)})
    finally:
        runtime.close()


@pytest.mark.parametrize("piece", ["engram_hash", "engram_gather", "engram_projection", "engram_gate"])
def test_packed_chain_cannot_bind_without_each_real_op(piece: str) -> None:
    cfg = config()
    plan = build_engram_plan(cfg, layer=1, weights="w4a8")
    plan = replace(plan, ops=[op for op in plan.ops if op.name != piece])
    with pytest.raises(UnsupportedOpError, match=f"Engram refused:.*{piece}"):
        bind_runtime(plan, device="cpu", max_batch_size=1, max_model_len=8, config=cfg)


def test_block_scales_cannot_be_used_for_the_row_scaled_table(tmp_path: Path) -> None:
    cfg = config()
    plan = build_engram_plan(cfg, layer=1, weights="w4a8")
    codes, scales, _ = payload(72, 64, row_scales=False)
    root = tmp_path / "wrong-scales"
    root.mkdir()
    (root / "config.json").write_text(json.dumps(cfg))
    save_file({"layers.1.engram.embed.weight": codes, "layers.1.engram.embed.scale": scales}, root / "model.safetensors")
    with pytest.raises(PackedRefusalError, match=r"engram.embed.scale.*fp8_row32 needs F8_E8M0 \[72, 2\]"):
        map_parameters(open_checkpoint(root), plan)
