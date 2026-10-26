"""Packed MPK loading: the release FP8/FP4 formats stay packed per rank, dequantised only in the GEMM operand path."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from superinfer.engine._mpk_ranks import RankGroup
from superinfer.engine._mpk_v41 import map_checkpoint, require_builder
from superinfer.engine._safetensors import load_checkpoint
from superinfer.engine.mpk import MPKEngineConfig
from superinfer.mpk.builders import packed, weights
from superinfer.mpk.builders.bind import RUNTIME_ENV, bind_runtime
from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph
from superinfer.mpk.builders.packed_measure import measure
from superinfer.mpk.builders.packed_weight import PackedWeight
from superinfer.mpk.builders.shard import shard_plan

MAX_LEN = 64
PROMPTS = ([5, 6, 7], [7, 8, 9], list(range(3, 40)))


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    root = tmp_path_factory.mktemp("packed")
    return tuple(weights.write_synthetic(root / quant, layers=2, experts=16, tiny=True, quant=quant)
                 for quant in ("packed", "widened"))


def _matrix() -> np.ndarray:
    w = (np.random.default_rng(1).standard_normal((96, 128)) * 0.05).astype(np.float32)
    w[:32, :32] = 0.0  # an all-zero block / row group: scale byte 127 - n, codes 0
    w[40, :32] = -np.linspace(0.01, 0.3, 32)  # every negative E2M1 magnitude
    return w


def test_codecs_decode_as_deepinfer_does_and_the_operand_tile_matches():
    # deepinfer's loader is the independent reference; it needs deep_cluster, which the portable copy leaves out
    from deepinfer.hugging_face.weights import dequantize_checkpoint_weight

    w = _matrix()
    for fmt, encode, view, fp4 in ((packed.FP8, packed.quantize_fp8_block, torch.float8_e4m3fn, False),
                                   (packed.FP4, packed.quantize_fp4_row, torch.int8, True)):
        codes, scale = encode(w)
        mine = packed.dequantize(fmt, codes, scale)
        theirs = dequantize_checkpoint_weight(torch.from_numpy(codes).view(view),
                                              torch.from_numpy(scale).view(torch.float8_e8m0fnu), fp4=fp4).numpy()
        assert np.array_equal(mine, theirs), fmt
        assert (mine[:32, :32] == 0).all() and (mine[40, :32] < 0).sum() >= 30, fmt
        assert np.array_equal(torch.from_numpy(mine).bfloat16().float().numpy(), mine), f"{fmt} is exact in BF16"
        record = packed.PackedTensor("w", "w.scale", fmt, w.shape)
        tile = PackedWeight.fuse([record], [torch.from_numpy(codes)], [torch.from_numpy(scale)], w.shape).rows(40, 72)
        assert torch.equal(tile, torch.from_numpy(mine[40:72]).bfloat16()), fmt


def _refusal(call, *names):
    with pytest.raises(packed.PackedLayoutError) as refused:
        call()
    message = str(refused.value)
    assert "\n" not in message and all(n in message for n in names), message


@pytest.mark.portable
def test_every_layout_refusal_names_the_tensor():
    w = "layers.0.attn.wq_a.weight"
    ok = (packed.SCALE_DTYPE, (2, 8))
    _refusal(lambda: packed.classify(w, "F8_E5M2", (64, 256), ok, "op x"), w, "F8_E5M2")
    _refusal(lambda: packed.classify(w, "F8_E4M3", (64, 256), None, "op x"), w, "layers.0.attn.wq_a.scale")
    _refusal(lambda: packed.classify(w, "F8_E4M3", (64, 256, 1), ok, "op x"), w, "matrices")
    _refusal(lambda: packed.classify(w, "F8_E4M3", (64, 256), ("F32", (2, 8)), "op x"), "layers.0.attn.wq_a.scale")
    _refusal(lambda: packed.classify(w, "F8_E4M3", (64, 250), (packed.SCALE_DTYPE, (2, 8)), "op x"), w, "250")
    a = packed.PackedTensor("a.weight", "a.scale", packed.FP8, (48, 256))
    b = packed.PackedTensor("b.weight", "b.scale", packed.FP4, (64, 256))
    _refusal(lambda: packed.check_fusable([a, None], "op y"), "a.weight", "plan dtype")
    _refusal(lambda: packed.check_fusable([a, b], "op y"), "a.weight", "b.weight")
    _refusal(lambda: packed.check_fusable([a, a], "op y"), "a.weight", "48 rows")
    codes, scale = packed.quantize_fp8_block(_matrix())
    _refusal(lambda: packed.dequantize(packed.FP8, codes, np.where(scale == scale[0, 0], 255, scale), w), w, "255")
    _refusal(lambda: packed.dequantize(packed.FP8, np.where(codes == codes[0, 0], 0x7F, codes), scale, w), w, "0x7F")
    record = packed.PackedTensor(w, "s", packed.FP8, (96, 128))

    def fuse(c, s, shape=(96, 128)):
        return lambda: PackedWeight.fuse([record], [torch.from_numpy(c)], [torch.from_numpy(s)], shape, label="op z")

    _refusal(fuse(codes, scale, (64, 128)), "op z", "[96, 128]")
    _refusal(fuse(codes, scale[:2]), "op z", "packed scales [2, 4]")
    _refusal(fuse(codes, np.where(scale == scale[0, 0], 255, scale).astype(np.uint8)), "op z", w, "255")
    _refusal(fuse(np.where(codes == codes[0, 0], 0xFF, codes).astype(np.uint8), scale), "op z", w, "0x7F/0xFF")


@pytest.mark.portable
def test_a_packed_tensor_a_gemm_does_not_read_is_refused_at_map_time(pair):
    model, _ = pair
    index = weights.open_checkpoint(model)
    plan = build_v41_graph(json.loads((model / "config.json").read_text()), seq_len=MAX_LEN - 1, max_new=1)
    norm = next(op for op in plan.ops if op.name == "attn_norm")
    norm.weights = {"Wq.A|Wkv.A": next(op for op in plan.ops if op.name == "q_a_kv_proj").weights["Wq.A|Wkv.A"]}
    norm.layer = 0
    with pytest.raises(weights.PackedRefusalError) as refused:
        weights.map_parameters(index, plan, packed_weights=True)
    assert f"op attn_norm#{norm.index}" in str(refused.value) and "layers.0.attn.wq_a.weight" in str(refused.value)
    with pytest.raises(weights.DtypeMismatchError):  # without packed loading the BF16 plan still refuses narrow storage
        weights.map_parameters(index, build_v41_graph(json.loads((model / "config.json").read_text()),
                                                      seq_len=MAX_LEN - 1, max_new=1), packed_weights=False)


def _rows(runner):
    rows = []
    for prompt in PROMPTS:
        out = [torch.as_tensor(runner.prefill(0, prompt))]
        while len(out) < 6:
            out.append(torch.as_tensor(runner.decode([0], [int(out[-1].argmax())], [len(prompt) + len(out) - 1])[0]))
        runner.free(0)
        rows.append(torch.stack(out))
    return rows


def _single(model):
    cfg = json.loads((model / "config.json").read_text())
    plan = build_v41_graph(cfg, seq_len=MAX_LEN - 1, max_new=1, device="cuda")
    pmap = weights.map_parameters(weights.open_checkpoint(model), plan, packed_weights=True)
    rt = bind_runtime(plan, device="cpu", max_batch_size=1, max_model_len=MAX_LEN, weights=pmap, config=cfg)
    load_checkpoint(model, rt.load_weight)
    return _rows(rt), rt.resident_weight_bytes(), pmap


@pytest.mark.portable
def test_packed_logits_equal_the_bf16_load_bit_for_bit_on_one_rank_and_on_two_pipeline_ranks(pair, monkeypatch):
    packed_dir, widened_dir = pair
    monkeypatch.setenv(RUNTIME_ENV, "cpu")
    bf16, bf16_bytes, bf16_map = _single(widened_dir)
    one, one_bytes, pmap = _single(packed_dir)
    config = MPKEngineConfig(model_path=str(packed_dir), served_model_name="v41", model_family="deepseek_v4_1",
                             max_model_len=MAX_LEN, rank_start_timeout_s=120.0)
    plan, _ = map_checkpoint(config, require_builder())
    group = RankGroup(config, plan, shard_plan(plan, 2))  # one spawned process per rank, each loading its shard
    try:
        two = _rows(group)
        shard_bytes = [info["resident_weight_bytes"] for info in group.ready]
    finally:
        group.close()
    assert not bf16_map.packed and len(pmap.packed) > 0 and all(info["packed_tensors"] for info in group.ready)
    for a, b, c in zip(bf16, one, two, strict=True):
        assert torch.equal(a, b) and torch.equal(a, c)
    assert one_bytes < bf16_bytes and sum(shard_bytes) == one_bytes and max(shard_bytes) < one_bytes, (
        bf16_bytes, one_bytes, shard_bytes)


@pytest.mark.portable
def test_peak_host_bytes_of_the_packed_load_are_below_the_bf16_load(pair):
    packed_dir, widened_dir = pair
    bf16 = measure(widened_dir, tokens=2)
    small = measure(packed_dir, tokens=2)
    assert small["streams"] == bf16["streams"] and small["logits_sha256"] == bf16["logits_sha256"]
    assert small["peak_host_bytes"] < bf16["peak_host_bytes"], (small, bf16)


def test_the_mirage_adapter_takes_packed_weights_and_refuses_by_name_where_no_packed_task_exists(pair, monkeypatch):
    from superinfer.mpk.adapters.mirage import wire
    from superinfer.mpk.adapters.mirage.bind import device_weight_bytes, packed_refusal

    model, _ = pair
    plan = build_v41_graph(json.loads((model / "config.json").read_text()), seq_len=MAX_LEN - 1, max_new=1)
    pmap = weights.map_parameters(weights.open_checkpoint(model), plan)  # the release quantization: packed by default
    assert pmap.packed and packed.OPERAND_KERNELS <= wire.PACKED_KERNELS
    assert packed_refusal(plan, pmap) is None  # every op map_parameters keeps packed has a packed SM90 task
    fp8_rows = sum(r.shape[0] * r.shape[1] // 32 - pmap.nbytes[r.scale] for r in pmap.packed.values()
                   if r.fmt == packed.FP8)
    assert device_weight_bytes(plan, pmap) == pmap.resident_bytes() + fp8_rows < plan.param_bytes
    monkeypatch.setattr(wire, "PACKED_KERNELS", wire.PACKED_KERNELS - {"linear_swapAB_hopper"})
    message = packed_refusal(plan, pmap)
    assert message is not None and "op q_a_kv_proj#" in message and "layers.0.attn.wq_a.weight" in message, message
    assert "linear_swapAB_hopper" in message and "\n" not in message
