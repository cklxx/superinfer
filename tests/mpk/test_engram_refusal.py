"""Engram must fail by name before the Mirage adapter can run an incomplete decoder."""

from __future__ import annotations

import builtins
import json
from dataclasses import replace

import pytest

from superinfer.mpk.adapters.mirage import wire
from superinfer.mpk.adapters.mirage.bind import MirageBinder
from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph
from superinfer.mpk.builders.engram import build_engram_plan
from superinfer.mpk.builders.tp_shard import tp_shards
from superinfer.mpk.builders.weights import FIXTURE_CONFIG, synthetic_config


@pytest.fixture
def no_device_imports(monkeypatch):
    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name == "torch" or name.startswith("superinfer.mpk.adapters.mirage.runtime"):
            pytest.fail(f"Engram validation reached device dependency {name}")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)


def assert_engram_reason(message):
    # A decoder: the SM90 Engram tasks exist (patch 0008) but only the host-resident module plan reaches them
    assert "Engram refused" in message
    assert "no wired n-gram hash producer or row gather" in message
    assert "no SM90 task produces n-gram windows" in message and "hc_mult trunk" in message
    assert "build_engram_host_plan" in message
    assert "\n" not in message


@pytest.mark.parametrize("entry", ["wire", "binder"])
def test_engram_runtime_refuses_before_device_imports(entry, no_device_imports, tmp_path):
    # Small tables still lack a hash producer and gate: this is not just a capacity refusal.
    cfg = synthetic_config(2, 8, tiny=True)
    cfg["text_config"] |= {"engram_layer_ids": [1], "engram_num_embeddings": [17], "engram_head_dim": 8}
    plan = build_v41_graph(cfg, seq_len=8, max_new=1)
    with pytest.raises(wire.WiringError) as error:
        if entry == "wire":
            wire.wire_plan(plan, {}, device="cuda:0")
        else:
            MirageBinder().bind(plan, index=0, max_batch_size=1, max_model_len=9, runtime_root=tmp_path)
    assert_engram_reason(str(error.value))


def test_engram_eight_rank_plans_refuse_instead_of_running_without_gathers(no_device_imports):
    cfg = json.loads(FIXTURE_CONFIG.read_text())
    plan = build_v41_graph(cfg, seq_len=8, max_new=1)
    for shard in tp_shards(plan, world=8, config=cfg):
        assert len(shard.gathers) == len(cfg["text_config"]["engram_layer_ids"]) > 0
        with pytest.raises(wire.WiringError) as error:
            wire.wire_plan(shard.plan, {}, device=f"cuda:{shard.rank}")
        assert_engram_reason(str(error.value))


@pytest.mark.parametrize("world", [1, 8])
def test_engram_register_cli_fails_by_name_without_native_runtime(world, no_device_imports, capsys):
    result = wire.main(["--register-only", str(FIXTURE_CONFIG), "--world", str(world)])
    assert result == 1
    line = capsys.readouterr().out.strip()
    assert line.startswith("REGISTER-ONLY refused: ")
    assert_engram_reason(line)


def test_engram_coverage_reports_omitted_feature_despite_complete_op_coverage(no_device_imports, capsys):
    assert wire.main(["--coverage", str(FIXTURE_CONFIG)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["wired"] == report["ops"] > 0
    assert_engram_reason(report["refused"])


@pytest.mark.parametrize("mode", ["absent", "empty", "head-only"])
def test_non_engram_single_card_paths_pass_engram_validation(mode, monkeypatch):
    cfg = synthetic_config(2, 8, tiny=True)
    if mode == "absent":
        del cfg["text_config"]["engram_layer_ids"]
    elif mode == "empty":
        cfg["text_config"]["engram_layer_ids"] = []
    plan = build_v41_graph(cfg, seq_len=8, max_new=1)
    if mode == "head-only":
        whole = plan
        plan = wire.head_only(plan)
        assert "engram_layer_ids" in whole.unmodeled  # deriving the smoke plan does not weaken the decoder
    assert "engram_layer_ids" not in plan.unmodeled
    original = builtins.__import__

    class ReachedDeviceImport(Exception):
        pass

    def stop_at_device(name, *args, **kwargs):
        if name == "torch":
            raise ReachedDeviceImport
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", stop_at_device)
    with pytest.raises(ReachedDeviceImport):
        wire.wire_plan(plan, {}, device="cuda:0")


def cpu_engram_plan():
    cfg = synthetic_config(2, 8, tiny=True)
    cfg["text_config"] |= dict(engram_layer_ids=[1, 14], engram_num_embeddings=[72, 204],
                               engram_max_ngram_size=4, engram_n_heads=2, engram_vocab_size=5,
                               engram_head_dim=3, engram_compressed_vocab_size=0)
    return build_engram_plan(cfg, layer=1)


def test_complete_engram_module_is_authorized_only_for_the_cpu_adapter():
    plan = cpu_engram_plan()
    wire.require_engram_support(plan, adapter="cpu")
    # A stale descriptive gap is not a substitute for examining the now-complete chain.
    wire.require_engram_support(replace(plan, unmodeled={"engram_layer_ids": "old omission"}), adapter="cpu")


@pytest.mark.parametrize("piece", ["engram_hash", "engram_gather", "engram_projection", "engram_gate"])
def test_removing_any_engram_piece_is_refused_even_without_unmodeled_metadata(piece):
    plan = cpu_engram_plan()
    plan = replace(plan, ops=[op for op in plan.ops if op.name != piece])
    with pytest.raises(wire.WiringError, match=f"Engram refused:.*{piece}"):
        wire.require_engram_support(plan, adapter="cpu")


def test_engram_rejects_disconnected_shapes_and_unimplemented_cpu_dispatch():
    plan = cpu_engram_plan()
    reordered = replace(plan, ops=[plan.ops[0], plan.ops[2], plan.ops[1], plan.ops[3]])
    with pytest.raises(wire.WiringError, match="engram_projection input engram_rows has no matching earlier producer"):
        wire.require_engram_support(reordered, adapter="cpu")
    broken = replace(plan.ops[3], kernel="engram_gate_not_implemented")
    with pytest.raises(wire.WiringError, match="engram_gate.*CPU"):
        wire.require_engram_support(replace(plan, ops=[*plan.ops[:3], broken]), adapter="cpu")
    broken = replace(plan.ops[3], inputs={"engram_hidden": (1, 4, 7), "engram_kv": (1, 5, 7)})
    with pytest.raises(wire.WiringError, match="shapes or scalars do not match"):
        wire.require_engram_support(replace(plan, ops=[*plan.ops[:3], broken]), adapter="cpu")
    # An undeclared extra layer must also be checked, rather than ignored by the layer list.
    extra = replace(plan.ops[3], layer=14, index=4)
    with pytest.raises(wire.WiringError, match="layer 14: needs exactly one wired engram_hash"):
        wire.require_engram_support(replace(plan, ops=[*plan.ops, extra]), adapter="cpu")


def test_cpu_engram_does_not_authorize_device_wiring_or_import_native_code(no_device_imports):
    plan = cpu_engram_plan()
    # a module whose gather has no host residency reads a device-sharded block: off-rank rows need NVSHMEM
    expected = ("MPK wiring: Engram refused: layer 1: engram_gather reads a device-sharded table block [0, 72); "
                "off-rank rows need the unimplemented engram_nvshmem_get capability (NVSHMEM across the Engram "
                "group); build_engram_host_plan keeps the whole table in pinned host memory instead")
    with pytest.raises(wire.WiringError) as error:
        wire.wire_plan(plan, {}, device="cuda:0")
    assert str(error.value) == expected
