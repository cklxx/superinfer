"""Host-resident Engram (docs/reports/engram-host-resident.md): the four ops plan and wire for SM90 with every table in
pinned host memory, the per-rank bytes are the brief's arithmetic, and what is still unwired is refused by name."""

from __future__ import annotations

import builtins
import json
import os
import resource
import struct
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from superinfer.mpk.adapters.mirage import wire
from superinfer.mpk.adapters.mirage.engram_host import accounting_lines, map_host_tables, table_bytes
from superinfer.mpk.builders.deepseek_v4_1 import build_v41_graph
from superinfer.mpk.builders.engram import (ENGRAM_OPS, HOST, NgramHashMapping, build_engram_host_plan,
                                            build_engram_plan)
from tests.mpk.test_engram_packed_cpu import WINDOWS, bind, payload

ROOT = Path(__file__).resolve().parents[2]
RELEASE = json.loads((ROOT / "tests/server/models/checkpoints/deepseek_v4_1/config.json").read_text())


def tiny(layers=(0, 1), rows=(72, 204), dim=64) -> dict:
    from superinfer.mpk.builders.weights import synthetic_config

    cfg = synthetic_config(2, 8, tiny=True, widths={"hidden_size": 64, "vocab_size": 32})
    cfg["text_config"] |= dict(engram_layer_ids=list(layers), engram_num_embeddings=list(rows),
                               engram_max_ngram_size=4, engram_n_heads=2, engram_vocab_size=5, engram_head_dim=dim,
                               engram_compressed_vocab_size=0)
    return cfg


@pytest.fixture
def no_device_imports(monkeypatch):
    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name == "torch" or name.startswith("superinfer.mpk.adapters.mirage.runtime"):
            pytest.fail(f"Engram validation reached device dependency {name}")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)


def test_two_engram_layers_plan_the_four_ops_and_wire_without_a_refusal():
    plan = build_engram_host_plan(tiny())
    assert [(op.name, op.layer) for op in plan.ops] == [(name, layer) for layer in (0, 1) for name in ENGRAM_OPS]
    assert plan.engram_layer_ids == (0, 1) and plan.unmodeled == {}
    gathers = [op for op in plan.ops if op.name == "engram_gather"]
    assert [(op.attrs["residency"], op.attrs["row_start"], op.attrs["row_end"]) for op in gathers] == [
        (HOST, 0, 72), (HOST, 0, 204)]
    wire.require_engram_support(plan)  # the Mirage adapter: no refusal
    kernels = [kernel for _, kernel, _ in wire.resolve(plan)]
    assert kernels == ["v41_engram_hash_sm90", "v41_engram_gather_host_sm90", "v41_engram_projection",
                       "v41_engram_gate_sm90"] * 2


def test_the_mirage_check_imports_no_device_code(no_device_imports):
    plan = build_engram_host_plan(tiny())
    wire.require_engram_support(plan)


def test_per_rank_table_bytes_are_the_brief_arithmetic():
    tables = table_bytes(RELEASE)
    assert [(t.layer, t.rows, t.dim) for t in tables] == [(1, 384006168, 256), (14, 384016682, 256)]
    bf16 = sum(t.bf16 for t in tables)
    assert bf16 == 393_227_699_200 and round(bf16 / 2**30, 2) == 366.22  # "366.22 GiB total"
    assert bf16 // 8 == 49_153_462_400 and round(bf16 / 8 / 2**30, 2) == 45.78  # "= 45.78 GiB per rank"
    # what the release stores: FP8 codes plus one UE8M0 scale per 32 columns
    stored = sum(t.stored for t in tables)
    assert stored == 202_758_032_400 and round(stored / 2**30, 2) == 188.83
    assert sum(t.scales for t in tables) == (384006168 + 384016682) * 8
    total = accounting_lines(tables, world=8)[-1]
    assert "188.83 GiB) in pinned host memory, one copy for all 8 ranks; per rank 0 B of HBM" in total
    assert "366.22 GiB) = 49,153,462,400 B (45.78 GiB) per rank" in total


def test_a_decoder_that_declares_engram_has_no_hash_producer_and_is_refused():
    plan = build_v41_graph(tiny(), seq_len=8, max_new=1)
    with pytest.raises(wire.WiringError) as error:
        wire.require_engram_support(plan)
    message = str(error.value)
    assert "no wired n-gram hash producer or row gather" in message
    assert "no SM90 task produces n-gram windows" in message


def test_a_module_without_its_hash_is_refused():
    plan = build_engram_host_plan(tiny())
    plan = replace(plan, ops=[op for op in plan.ops if not (op.name == "engram_hash" and op.layer == 1)])
    with pytest.raises(wire.WiringError, match="layer 1: needs exactly one wired engram_hash"):
        wire.require_engram_support(plan)


def test_a_device_sharded_table_still_needs_nvshmem():
    plan = build_engram_plan(tiny(), layer=1, row_range=(64, 204))
    with pytest.raises(wire.WiringError, match=r"device-sharded table block \[64, 204\).*engram_nvshmem_get"):
        wire.require_engram_support(plan)


def test_the_hash_constants_reproduce_the_host_hash():
    """The device task's loop (v41_engram_hopper.cuh), run in Python over the op's constants, gives the host ids."""
    cfg = tiny()
    plan = build_engram_host_plan(cfg)
    mapping = NgramHashMapping.from_config(cfg)
    for op in (op for op in plan.ops if op.name == "engram_hash"):
        mult, primes, offsets = op.attrs["multipliers"], op.attrs["primes"], op.attrs["offsets"]
        order, heads = len(mult), len(primes) // (len(mult) - 1)
        got = []
        for window in WINDOWS:
            row = []
            for slot in range(len(primes)):
                h = window[0] * mult[0]
                for j in range(1, slot // heads + 2):
                    h ^= window[j] * mult[j]
                row.append(h % primes[slot] + offsets[slot])
            got.append(row)
        layer = mapping.layer_ids.index(op.layer)
        assert np.array_equal(got, mapping.hash_ids(np.array(WINDOWS))[layer]), op.layer
        assert order == 4 and heads == 2


def test_the_host_plan_runs_on_the_cpu_port_as_each_layer_alone(tmp_path):
    cfg = tiny()
    tensors = {}
    for layer, rows in ((0, 72), (1, 204)):
        codes, scales, _ = payload(rows, 64, row_scales=True)
        pcodes, pscales, _ = payload(320, 384, row_scales=False)
        g = torch.Generator().manual_seed(layer)
        tensors |= {f"layers.{layer}.engram.embed.weight": codes, f"layers.{layer}.engram.embed.scale": scales,
                    f"layers.{layer}.engram.wkv.weight": pcodes, f"layers.{layer}.engram.wkv.scale": pscales,
                    f"layers.{layer}.engram.q_weight": torch.randn(4, 64, generator=g).bfloat16(),
                    f"layers.{layer}.engram.k_weight": torch.randn(4, 64, generator=g).bfloat16()}
    inputs = {"ngram_token_ids": torch.tensor(WINDOWS, dtype=torch.int32),
              "engram_hidden": torch.randn(3, 4, 64, generator=torch.Generator().manual_seed(5)).bfloat16()}
    host, _ = bind(tmp_path / "host", cfg, build_engram_host_plan(cfg, batch=3, weights="w4a8"), tensors)
    alone, _ = bind(tmp_path / "alone", cfg, build_engram_plan(cfg, layer=1, batch=3, weights="w4a8"), tensors)
    try:
        both, one = host.execute(dict(inputs)), alone.execute(dict(inputs))
        assert torch.equal(both["engram_output"], one["engram_output"])  # the last layer's chain, unchanged
        assert not torch.equal(both["engram_output"], inputs["engram_hidden"])
    finally:
        host.close()
        alone.close()


# --- the table loader: views of the shard, never a copy ---------------------------------------------------------------
def _checkpoint(root: Path, cfg: dict, *, fp8: bool = True) -> dict:
    root.mkdir()
    (root / "config.json").write_text(json.dumps(cfg))
    tensors = {}
    t = cfg["text_config"]
    for layer, rows in zip(t["engram_layer_ids"], t["engram_num_embeddings"], strict=True):
        if fp8:
            codes, scales, _ = payload(rows, t["engram_head_dim"], row_scales=True)
            tensors |= {f"layers.{layer}.engram.embed.weight": codes, f"layers.{layer}.engram.embed.scale": scales}
        else:
            tensors[f"layers.{layer}.engram.embed.weight"] = torch.randn(rows, t["engram_head_dim"]).bfloat16()
    save_file(tensors, root / "model.safetensors")
    return tensors


@pytest.mark.parametrize("fp8", [True, False])
def test_map_host_tables_views_each_table_and_prints_the_accounting(tmp_path, fp8):
    cfg = tiny()
    tensors = _checkpoint(tmp_path / "ck", cfg, fp8=fp8)
    lines = []
    tables = map_host_tables(tmp_path / "ck", log=lines.append)
    assert sorted(tables) == [0, 1]
    for layer, table in tables.items():
        stored = tensors[f"layers.{layer}.engram.embed.weight"]
        want = stored.view(torch.uint8) if fp8 else stored
        assert torch.equal(table.codes, want) and not table.registered
        if fp8:
            assert torch.equal(table.scales, tensors[f"layers.{layer}.engram.embed.scale"].view(torch.uint8))
        else:
            assert table.scales is None
    assert lines[-1].startswith("ENGRAM-TABLES 2 layers, world 8:")
    assert [line.split(":")[0] for line in lines[:2]] == ["ENGRAM-TABLE layer 0", "ENGRAM-TABLE layer 1"]


def test_map_host_tables_reads_no_payload(tmp_path):
    """A 1 GiB table maps without its bytes entering the process: a sparse shard, and resident memory unchanged."""
    rows, dim = 4 * 1024 * 1024, 256
    cfg = tiny(layers=(0,), rows=(rows,), dim=dim)
    ck = tmp_path / "ck"
    ck.mkdir()
    (ck / "config.json").write_text(json.dumps(cfg))
    header = {"layers.0.engram.embed.weight": {"dtype": "F8_E4M3", "shape": [rows, dim],
                                               "data_offsets": [0, rows * dim]},
              "layers.0.engram.embed.scale": {"dtype": "F8_E8M0", "shape": [rows, dim // 32],
                                              "data_offsets": [rows * dim, rows * dim + rows * dim // 32]}}
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    with (ck / "model.safetensors").open("wb") as f:
        f.write(struct.pack("<Q", len(raw)) + raw)
        f.truncate(8 + len(raw) + rows * dim + rows * dim // 32)  # holes: no disk, no page cache
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    tables = map_host_tables(ck, log=lambda line: None)
    grown = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) * 1024
    assert tuple(tables[0].codes.shape) == (rows, dim) and tables[0].codes.numel() == 2**30
    assert grown < 64 * 2**20, grown


def test_map_host_tables_refuses_a_wrong_shape_and_a_missing_scale(tmp_path):
    cfg = tiny()
    _checkpoint(tmp_path / "ck", cfg)
    wrong = json.loads(json.dumps(cfg))
    wrong["text_config"]["engram_num_embeddings"] = [72, 205]
    with pytest.raises(ValueError, match=r"Engram layer 1: table \(204, 64\), config \(205, 64\)"):
        map_host_tables(tmp_path / "ck", wrong, log=lambda line: None)
    codes, _, _ = payload(72, 64, row_scales=True)
    (tmp_path / "bare").mkdir()
    save_file({"layers.0.engram.embed.weight": codes}, tmp_path / "bare/model.safetensors")
    with pytest.raises(KeyError, match="FP8 table without layers.0.engram.embed.scale"):
        map_host_tables(tmp_path / "bare", tiny(layers=(0,), rows=(72,)), log=lambda line: None)


# --- the native registration: the new SM90 tasks, offline --------------------------------------------------------------
CORE = ROOT / "superinfer/mpk/adapters/mirage/runtime/_native/core.cpython-312-x86_64-linux-gnu.so"


def test_the_host_plan_registers_on_the_native_core(tmp_path):
    if not CORE.is_file():
        pytest.skip("needs a device build: the native core is not built here (scripts/build-mirage-native.sh)")
    cfg = tiny(dim=32)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    # a subprocess: a core built without patch 0008 aborts in register_task, which must fail this test, not pytest
    done = subprocess.run([sys.executable, "-m", "superinfer.mpk.adapters.mirage.wire", "--register-only",
                           str(tmp_path / "config.json"), "--engram-host", "--packed"], cwd=ROOT, capture_output=True,
                          text=True, timeout=300, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    assert "REGISTER-ONLY PASS: 8 of 8 ops registered" in done.stdout
    assert "REGISTER-ONLY Engram host tables (placeholders): layer 0 (72, 32), layer 1 (204, 32)" in done.stdout
