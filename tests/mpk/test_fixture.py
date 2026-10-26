"""G3: the single-card fixture is decode-faithful (superinfer/mpk/builders/fixture.py).

1. Its plan is the release plan restricted to SMOKE_LAYERS: the same op sequence, the same per-op shapes and the
   same dtypes, layer for layer, with every cross-layer source mapped onto the renumbered layer, and all six of the
   release's layer kinds present. At release widths: hidden 5120, 64 heads, 1 KV head, head_dim 512, q_lora 1280,
   o_lora 1024, o_groups 8, moe_inter 2304, 384 experts, vocab 129280. Release dtypes, W4A8. In 2048, out 256.
2. The decode path consumes exactly one token per step: on the device wiring (one batched token, one new token per
   step) and on the CPU runtime (each step is one token at the next position).
"""

from __future__ import annotations

import importlib
import json
import sys
import types

import numpy as np
import pytest

from superinfer.mpk.builders import fixture, packed, weights
from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph
from superinfer.mpk.builders.v41_attention import V41AttentionShape

FIELDS = ("name", "stage", "kernel", "weights", "inputs", "outputs", "buffers", "repeat", "dtype", "weight_format",
          "param_bytes", "activation_bytes")


def _sig(op) -> str:
    return repr(tuple(getattr(op, f) for f in FIELDS))


def _kinds(plan, layers) -> dict[tuple, list[int]]:
    out: dict[tuple, list[int]] = {}
    for layer in layers:
        out.setdefault(tuple(_sig(op) for op in plan.ops if op.layer == layer), []).append(layer)
    return out


@pytest.fixture(scope="module")
def plans():
    release_cfg = weights.release_index().config
    release = build_v41_graph(release_cfg, seq_len=fixture.SEQ_LEN, max_new=fixture.MAX_NEW)
    cfg = fixture.fixture_config()
    return release_cfg, release, cfg, build_v41_graph(cfg, seq_len=fixture.SEQ_LEN, max_new=fixture.MAX_NEW)


@pytest.mark.portable
def test_default_fixture_does_not_inherit_the_release_engram_declaration() -> None:
    release_cfg = weights.release_index().config
    before = json.dumps(release_cfg, sort_keys=True)
    cfg = fixture.fixture_config()
    assert not any("engram" in key for key in cfg["text_config"])
    # Explicit configs must keep their declarations so the device guard can still refuse them.
    explicit = fixture.fixture_config(release_cfg)
    assert explicit["text_config"]["engram_layer_ids"] == [1]
    assert json.dumps(release_cfg, sort_keys=True) == before


@pytest.mark.parametrize("mode", ["absent", "empty", "present"])
@pytest.mark.parametrize("nested", [False, True])
def test_fixture_engram_declarations_survive_planning_without_insertion(mode, nested) -> None:
    from superinfer.mpk.adapters.mirage import wire

    cfg = fixture.fixture_config(weights.release_index().config)
    if mode == "absent":
        cfg["text_config"] = {key: value for key, value in cfg["text_config"].items() if "engram" not in key}
    elif mode == "empty":
        cfg["text_config"]["engram_layer_ids"] = []
    if not nested:
        cfg = {**cfg["text_config"], "quantization_config": cfg["quantization_config"]}
    before = json.dumps(cfg, sort_keys=True)
    plan = build_v41_graph(cfg, seq_len=2048, max_new=256)
    assert len(plan.ops) == 196
    assert json.dumps(cfg, sort_keys=True) == before
    if mode == "present":
        assert "engram_layer_ids" in plan.unmodeled
        with pytest.raises(wire.WiringError, match="Engram refused"):
            wire.require_engram_support(plan)
    else:
        assert "engram_layer_ids" not in plan.unmodeled
        wire.require_engram_support(plan)


@pytest.mark.portable
def test_the_fixture_plan_is_the_release_plan_on_its_layers_op_for_op(plans) -> None:
    release_cfg, release, cfg, plan = plans
    t, rt = cfg["text_config"], release_cfg["text_config"]
    widths = ("hidden_size", "num_attention_heads", "num_key_value_heads", "head_dim", "q_lora_rank", "o_lora_rank",
              "o_groups", "moe_intermediate_size", "n_routed_experts", "vocab_size")
    assert {k: t[k] for k in widths} == {"hidden_size": 5120, "num_attention_heads": 64, "num_key_value_heads": 1,
                                         "head_dim": 512, "q_lora_rank": 1280, "o_lora_rank": 1024, "o_groups": 8,
                                         "moe_intermediate_size": 2304, "n_routed_experts": 384, "vocab_size": 129280}
    assert {k: t[k] for k in widths} == {k: rt[k] for k in widths}
    assert (plan.weights, plan.dtype, plan.batch, plan.seq_len, plan.max_new) == ("w4a8", "bf16", 1, 2048, 256)
    # the op sequence: the release's globals, then each subset layer's ops in release order, then the head
    expected = [op for op in release.ops if op.layer is None and op.stage == "embed"]
    for old in fixture.SMOKE_LAYERS:
        expected += [op for op in release.ops if op.layer == old]
    expected += [op for op in release.ops if op.layer is None and op.stage != "embed"]
    assert [_sig(op) for op in plan.ops] == [_sig(op) for op in expected]
    assert [op.layer for op in plan.ops if op.layer is not None] == [
        j for j, old in enumerate(fixture.SMOKE_LAYERS) for op in release.ops if op.layer == old]
    # cross-layer reads land on the renumbered source; RoPE per layer kind follows the layer
    shape, rshape = V41AttentionShape.from_config(cfg), V41AttentionShape.from_config(release_cfg)
    new = {old: j for j, old in enumerate(fixture.SMOKE_LAYERS)}
    for j, old in enumerate(fixture.SMOKE_LAYERS):
        for method in ("kv_layer", "index_layer", "index_k_layer"):
            source = getattr(rshape, method)(old)
            assert getattr(shape, method)(j) == (None if source is None else new[source]), (j, old, method)
        assert weights.rope_layer(cfg, j) == weights.rope_layer(release_cfg, old)
    # every layer kind of the release is in the fixture
    kinds = _kinds(release, range(rt["num_hidden_layers"]))
    assert sorted(kinds.values())[2:4] == [[3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19], [20]]
    assert len(kinds) == 6 and set(kinds) == set(_kinds(plan, range(t["num_hidden_layers"])))
    # and the fixture fits one H200 under bind's 0.85 budget, the whole model does not
    assert plan.param_bytes < 0.85 * 143771 * 2**20 < release.param_bytes


@pytest.mark.portable
def test_a_subset_that_drops_a_source_is_refused() -> None:
    with pytest.raises(fixture.FixtureError, match="layer 3 reads the KV source layer 2"):
        fixture.fixture_config(layers=(0, 1, 3))
    with pytest.raises(fixture.FixtureError, match="layer 25 reads the index source layer 24"):
        fixture.fixture_config(layers=(0, 2, 20, 25))


@pytest.mark.portable
def test_the_fixture_tensors_are_the_release_dtypes_and_map_packed(plans) -> None:
    _, _, cfg, plan = plans
    tensors = fixture.fixture_tensors()
    release = weights.release_index().tensors
    assert all((d, s) == (release[r].dtype, release[r].shape) for d, s, r in tensors.values())
    index = fixture.fixture_index(cfg)
    assert {n: (t.dtype, t.shape) for n, t in index.tensors.items()} == {n: (d, s) for n, (d, s, _) in tensors.items()}
    pmap = weights.map_parameters(index, plan)
    assert pmap.unmapped_ops == [] and {r.fmt for r in pmap.packed.values()} == {packed.FP8, packed.FP4}
    assert round(index.total_bytes / 1e9, 2) == 61.95


@pytest.mark.portable
def test_a_values_free_fixture_is_sparse_and_opens_as_the_fixture(tmp_path) -> None:
    root = fixture.write_fixture(tmp_path / "fx", experts=2, values=False)
    index = weights.open_checkpoint(root)
    assert {n: (t.dtype, t.shape) for n, t in index.tensors.items()} == {
        n: (t.dtype, t.shape) for n, t in fixture.fixture_index(index.config).tensors.items()}
    held = sum(f.stat().st_blocks * 512 for f in root.glob("*.safetensors"))
    assert index.total_bytes > 3e9 and held < 1e7, (index.total_bytes, held)


@pytest.mark.portable
def test_the_fixture_values_decode_finite_and_aligned_to_their_scales() -> None:
    tensors = fixture.fixture_tensors()
    pick = ["layers.2.attn.wkv.weight", "layers.2.attn.wkv.scale", "layers.2.ffn.experts.5.w2.weight",
            "layers.2.ffn.experts.5.w2.scale", "layers.2.attn_norm.weight", "layers.2.ffn.gate.bias"]
    chosen = {n: tensors[n] for n in sorted(pick)}
    data = dict(fixture._payloads(chosen, np.random.default_rng(0)))
    assert set(data) == set(chosen)
    for weight, fmt in (("layers.2.attn.wkv.weight", packed.FP8), ("layers.2.ffn.experts.5.w2.weight", packed.FP4)):
        dtype, shape, _ = chosen[weight]
        sname = packed.scale_name(weight)
        values = packed.dequantize(fmt, np.frombuffer(data[weight], np.uint8).reshape(shape),
                                   np.frombuffer(data[sname], np.uint8).reshape(chosen[sname][1]))
        k = values.shape[1]
        assert np.isfinite(values).all() and 0.5 < values.std() * k ** 0.5 < 2.0, (weight, values.std())
    norm = np.frombuffer(data["layers.2.attn_norm.weight"], np.uint16).astype(np.uint32) << 16
    assert abs(norm.view(np.float32).mean() - 1.0) < 0.05


# -- 2. one token per step ---------------------------------------------------------------------------------------------

class _Stop(Exception):
    pass


def test_the_device_wiring_batches_one_token_and_feeds_one_new_token_per_step(plans, monkeypatch) -> None:
    from superinfer.mpk.adapters.mirage import wire

    _, _, _, plan = plans
    # Exercise the runtime's token metadata using the explicit head subplan.
    plan = wire.head_only(plan)
    seen = {}

    class PersistentKernel:
        def __init__(self, **kw):
            seen.update(kw)
            raise _Stop

    runtime = "superinfer.mpk.adapters.mirage.runtime"
    importlib.import_module(runtime)  # the package only: no CUDA, no native core
    stub = types.ModuleType(f"{runtime}.persistent_kernel")
    stub.PersistentKernel = PersistentKernel
    monkeypatch.setitem(sys.modules, f"{runtime}.persistent_kernel", stub)
    monkeypatch.setattr(sys.modules[runtime], "persistent_kernel", stub, raising=False)
    with pytest.raises(_Stop):
        wire._register(plan, wire.resolve(plan), {}, length=plan.seq_len + plan.max_new, device="cpu",
                       configuration=(128, 16))
    meta = seen["meta_tensors"]
    assert seen["max_num_batched_tokens"] == 1 and seen["max_num_batched_requests"] == 1
    assert int(meta["num_new_tokens"].item()) == 1 and tuple(meta["input_tokens"].shape) == (1, 1)
    assert seen["max_seq_length"] == fixture.SEQ_LEN + fixture.MAX_NEW
    embed = plan.ops[0]
    assert embed.name == "embedding" and embed.inputs["tokens"] == (1, 1)


@pytest.mark.portable
def test_the_cpu_decode_path_runs_one_token_per_step_at_the_next_position(tmp_path, monkeypatch) -> None:
    from superinfer.engine._safetensors import load_checkpoint
    from superinfer.mpk.adapters.cpu import runtime as cpu
    from superinfer.mpk.builders.bind import bind_runtime

    model = weights.write_synthetic(tmp_path / "tiny", layers=2, tiny=True)
    config = json.loads((model / "config.json").read_text())
    plan = build_v41_graph(config, seq_len=31, max_new=1, device="cuda")
    runtime = bind_runtime(plan, device="cpu", max_batch_size=1, max_model_len=32,
                           weights=weights.map_parameters(weights.open_checkpoint(model), plan), config=config)
    load_checkpoint(model, runtime.load_weight)
    steps: list[tuple[int, int]] = []
    real = type(runtime)._step

    def step(self, slot, token, position):
        assert isinstance(token, int)  # one token id, not a batch of them
        steps.append((token, position))
        return real(self, slot, token, position)

    monkeypatch.setattr(type(runtime), "_step", step)
    prompt = [5, 6, 7, 8]
    ids = [int(runtime.prefill(0, prompt).argmax())]
    for _ in range(3):
        ids.append(int(runtime.decode([0], [ids[-1]], [len(prompt) + len(ids) - 1])[0].argmax()))
    assert [p for _, p in steps] == list(range(len(steps)))  # one position per step, none skipped or repeated
    assert [t for t, _ in steps] == (prompt + ids[:-1])[: len(steps)]
    assert cpu  # the adapter module the runtime came from
