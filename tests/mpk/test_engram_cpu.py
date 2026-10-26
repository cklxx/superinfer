"""Real safetensors -> ParameterMap -> CPU adapter -> torch index_select, without device imports."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from superinfer.engine._safetensors import load_checkpoint
from superinfer.mpk.adapters.cpu.runtime import UnsupportedOpError, engram_gate
from superinfer.mpk.builders.bind import bind_runtime
from superinfer.mpk.builders.engram import build_engram_gather_plan, build_engram_plan
from superinfer.mpk.builders.weights import map_parameters, open_checkpoint, synthetic_config

pytestmark = pytest.mark.portable

WINDOWS = [[3, 2, 2, 2], [7, 3, 2, 2], [11, 7, 3, 2]]
HASHES = [[3, 6, 13, 29, 51, 67], [1, 7, 22, 35, 38, 66], [3, 6, 13, 23, 36, 66]]


def module_config():
    cfg = synthetic_config(2, 8, tiny=True, widths={"hidden_size": 8, "vocab_size": 32})
    cfg["text_config"] |= dict(engram_layer_ids=[1, 14], engram_max_ngram_size=4, engram_n_heads=2,
                               engram_vocab_size=5, engram_head_dim=3, engram_num_embeddings=[72, 204],
                               engram_compressed_vocab_size=0)
    return cfg


def bind_module(root, cfg, plan, tensors):
    root.mkdir(exist_ok=True)
    (root / "config.json").write_text(json.dumps(cfg))
    save_file(tensors, root / "model.safetensors")
    pmap = map_parameters(open_checkpoint(root), plan)
    assert not pmap.unmapped_ops, pmap.reasons
    runtime = bind_runtime(plan, device="cpu", max_batch_size=plan.batch, max_model_len=8, weights=pmap, config=cfg)
    load_checkpoint(root, runtime.load_weight)
    return runtime


def test_engram_rows_are_gathered_by_the_cpu_adapter_from_real_bf16_weights(tmp_path):
    cfg = module_config()
    plan = build_engram_gather_plan(cfg, layer=1, batch=3)
    table = (torch.arange(72 * 3).reshape(72, 3) / 8 - 10).bfloat16()
    runtime = bind_module(tmp_path, cfg, plan, {"layers.1.engram.embed.weight": table})
    env = runtime.execute({"ngram_token_ids": torch.tensor(WINDOWS, dtype=torch.int32)})
    np.testing.assert_array_equal(env["engram_hash_ids"], HASHES)
    expected = table[torch.tensor(HASHES)]
    assert env["engram_rows"].dtype == torch.bfloat16
    assert torch.equal(env["engram_rows"], expected)
    assert torch.equal(env["engram_rows"][0, 0], env["engram_rows"][2, 0])  # distinct windows collide
    runtime.close()


def test_engram_row_block_subtracts_its_origin_and_refuses_remote_ids(tmp_path):
    cfg = module_config()
    plan = build_engram_gather_plan(cfg, layer=1, batch=1, row_range=(20, 24))
    gather = replace(plan.ops[1], index=0)
    plan = replace(plan, ops=[gather])
    block = torch.arange(12).reshape(4, 3).bfloat16()
    runtime = bind_module(tmp_path, cfg, plan, {"layers.1.engram.embed.weight": block})
    ids = torch.tensor([[20, 23, 21, 21, -1, 22]])
    result = runtime.execute({"engram_hash_ids": ids})["engram_rows"]
    assert torch.equal(result[0, :4], block[torch.tensor([0, 3, 1, 1])])
    assert torch.equal(result[0, 4], torch.zeros(3, dtype=torch.bfloat16))
    for row in (19, 24, -2):
        with pytest.raises(UnsupportedOpError, match=rf"row {row} is outside local block.*engram_nvshmem_get"):
            runtime.execute({"engram_hash_ids": torch.full((1, 6), row)})
    with pytest.raises(UnsupportedOpError, match="integer row IDs"):
        runtime.execute({"engram_hash_ids": ids.float()})
    runtime.close()


def numpy_gate(hidden, kv, wh, we, eps, clamp=1e-6):
    """Independent normalized-vector transcription of tile_kernels/torch/engram.py:183-248."""
    x, packed = hidden.float().numpy().astype(np.float64), kv.float().numpy().astype(np.float64)
    k, value = packed[:, :-1], packed[:, -1]
    q = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * wh.float().numpy()
    key = k / np.sqrt(np.mean(k * k, axis=-1, keepdims=True) + eps) * we.float().numpy()
    dot = np.sum(q * key, axis=-1) / np.sqrt(x.shape[-1])
    signed = np.sign(dot) * np.sqrt(np.maximum(np.abs(dot), clamp))
    gates = 1 / (1 + np.exp(-signed))
    return torch.from_numpy(x + gates[..., None] * value[:, None]).bfloat16(), dot


def test_engram_collision_fixture_runs_gather_projection_and_gate_through_cpu(tmp_path):
    cfg = module_config()
    plan = build_engram_plan(cfg, layer=1, batch=3)
    hc, hidden = cfg["text_config"]["hc_mult"], 8
    generator = torch.Generator().manual_seed(47)
    table = torch.randn(72, 3, generator=generator).bfloat16()
    projection = (torch.randn((hc + 1) * hidden, 18, generator=generator) / 4).bfloat16()
    wh = torch.linspace(-1.5, 1.0, hc * hidden).reshape(hc, hidden).bfloat16()
    we = torch.linspace(0.2, 1.7, hc * hidden).reshape(hc, hidden).bfloat16()
    trunk = torch.randn(3, hc, hidden, generator=generator).bfloat16()
    runtime = bind_module(tmp_path, cfg, plan, {"layers.1.engram.embed.weight": table,
                                              "layers.1.engram.wkv.weight": projection,
                                              "layers.1.engram.q_weight": wh, "layers.1.engram.k_weight": we})
    inputs = {"ngram_token_ids": torch.tensor(WINDOWS, dtype=torch.int32), "engram_hidden": trunk}
    env = runtime.execute(inputs)
    rows = table[torch.tensor(HASHES)]
    kv = torch.nn.functional.linear(rows.flatten(1), projection).reshape(3, hc + 1, hidden)
    expected, dot = numpy_gate(trunk, kv, wh, we, cfg["text_config"]["rms_norm_eps"])
    assert np.any(dot < 0) and np.any(dot > 0)
    assert torch.equal(env["engram_rows"], rows)
    assert torch.equal(env["engram_kv"], kv)
    assert torch.equal(env["engram_output"], expected)
    assert not torch.equal(expected, trunk)
    # Distinct windows hash to the same first bucket; gather and gate both execute.
    assert torch.equal(env["engram_rows"][0, 0], env["engram_rows"][2, 0])
    inputs["image_token_mask"] = torch.tensor([False, True, False])
    masked = runtime.execute(inputs)
    assert (masked["engram_hash_ids"][1] == -1).all()
    assert torch.equal(masked["engram_output"][1], trunk[1])
    assert torch.equal(masked["engram_output"][[0, 2]], expected[[0, 2]])
    runtime.close()


def test_engram_signed_sqrt_gate_handles_zero_negative_and_clamped_dots():
    x = torch.tensor([[[0., 0.], [1., 1.], [1., -1.], [1., 1.]]]).bfloat16()
    kv = torch.tensor([[[1., 1.], [-1., -1.], [1., -1.], [1., 1.], [2., -2.]]]).bfloat16()
    wh = torch.tensor([[1., 1.], [1., 1.], [1., 1.], [1e-8, 1e-8]]).bfloat16()
    we = torch.ones_like(wh)
    actual = engram_gate(x, kv, wh, we, eps=1e-5)
    expected, dot = numpy_gate(x, kv, wh, we, 1e-5)
    assert dot[0, 0] == 0 and dot[0, 1] < 0 and dot[0, 2] > 0 and 0 < dot[0, 3] < 1e-6
    assert torch.equal(actual, expected)
    assert torch.equal(actual[0, 0], torch.tensor([1., -1.]).bfloat16())  # sigmoid(0)=1/2


@pytest.mark.parametrize("piece", ["engram_hash", "engram_gather", "engram_projection", "engram_gate"])
def test_cpu_binder_refuses_incomplete_engram_module_before_loading_weights(piece):
    cfg = module_config()
    plan = build_engram_plan(cfg, layer=1)
    plan = replace(plan, ops=[op for op in plan.ops if op.name != piece])
    with pytest.raises(UnsupportedOpError, match=f"Engram refused:.*{piece}"):
        bind_runtime(plan, device="cpu", max_batch_size=1, max_model_len=8, config=cfg)
