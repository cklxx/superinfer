"""Real safetensors -> ParameterMap -> CPU adapter -> torch index_select, without device imports."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from superinfer.engine._safetensors import load_checkpoint
from superinfer.mpk.adapters.cpu.runtime import UnsupportedOpError
from superinfer.mpk.builders.bind import bind_runtime
from superinfer.mpk.builders.engram import build_engram_gather_plan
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
    runtime.close()
