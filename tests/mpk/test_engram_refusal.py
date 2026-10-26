"""Engram must fail by name before the Mirage adapter can run an incomplete decoder."""

from __future__ import annotations

import builtins
import json

import pytest

from superinfer.mpk.adapters.mirage import wire
from superinfer.mpk.adapters.mirage.bind import MirageBinder
from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph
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
    assert "Engram refused" in message
    assert "no wired n-gram hash producer or row gather" in message
    assert "no SM90 engram_gate task" in message
    assert "engram_nvshmem_get" in message and "NVSHMEM" in message and "8xH200" in message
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
