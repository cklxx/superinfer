"""--engine mpk fails in one line, before any tokenizer load, when the checkpoint or the V41BUILD builder is absent."""

from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path

import pytest

from superinfer.engine import _mpk_v41, deepinfer_adapter
from superinfer.engine.mpk import _MPKUnavailable
from superinfer.server.args import parse_args
from superinfer.server.launch import build_runtime
from tests.mpk._checkpoint import SHARDS, write_checkpoint

_REPO = Path(__file__).resolve().parents[2]
SECOND = list(SHARDS)[1]


@pytest.fixture
def tokenizer_loads(monkeypatch):
    calls = []
    monkeypatch.setattr(deepinfer_adapter, "load_tokenizer", lambda *a, **k: calls.append(a))
    return calls


def build(model):
    return build_runtime(parse_args(["--engine", "mpk", "--model", str(model), "--max-model-len", "64"]))


def test_missing_shard_is_named(tmp_path, tokenizer_loads):
    model = write_checkpoint(tmp_path / "v41", skip=(SECOND,))
    with pytest.raises(_MPKUnavailable) as failure:
        build(model)
    message = str(failure.value)
    assert "\n" not in message
    assert message.startswith(f"checkpoint shard missing: {model / SECOND}")
    assert "1 of 2 shards" in message
    assert tokenizer_loads == []


def test_missing_checkpoint_directory_is_named(tmp_path, tokenizer_loads):
    model = tmp_path / "DeepSeek-V4.1-Flash"
    with pytest.raises(_MPKUnavailable, match=f"checkpoint missing: {model / 'config.json'}"):
        build(model)
    assert tokenizer_loads == []


def test_index_without_shards_and_bare_directory(tmp_path, tokenizer_loads):
    bare = tmp_path / "bare"
    bare.mkdir()
    (bare / "config.json").write_text((write_checkpoint(tmp_path / "src") / "config.json").read_text())
    with pytest.raises(_MPKUnavailable, match="checkpoint missing: .*model.safetensors.index.json"):
        build(bare)
    assert tokenizer_loads == []


def test_absent_builder_says_so_and_does_not_fall_back(tmp_path, tokenizer_loads, monkeypatch):
    monkeypatch.setattr(_mpk_v41, "BUILDER_MODULE", "third_party.absent_for_test.deepseek_v4_1")
    with pytest.raises(_MPKUnavailable) as failure:
        build(write_checkpoint(tmp_path / "v41"))
    assert "V41BUILD builder absent" in str(failure.value) and "\n" not in str(failure.value)
    assert tokenizer_loads == []


def test_builder_without_runtime_binding_names_the_change_request(tmp_path, tokenizer_loads, monkeypatch):
    module = types.ModuleType(_mpk_v41.BUILDER_MODULE)
    module.build_v41_graph = lambda cfg, **kw: None
    monkeypatch.setitem(sys.modules, _mpk_v41.BUILDER_MODULE, module)
    with pytest.raises(_MPKUnavailable, match=r"no bind_runtime\(\).*CR-V41SERVE-1"):
        build(write_checkpoint(tmp_path / "v41"))
    assert tokenizer_loads == []


@pytest.mark.parametrize("case", ["shard", "directory"])
def test_cli_exits_nonzero_with_one_line(tmp_path, case):
    if case == "shard":
        model = write_checkpoint(tmp_path / "v41", skip=(SECOND,))
        expected = f"superinfer: checkpoint shard missing: {model / SECOND}"
    else:
        model = tmp_path / "DeepSeek-V4.1-Flash"
        expected = f"superinfer: checkpoint missing: {model / 'config.json'}"
    result = subprocess.run(
        [sys.executable, "-m", "superinfer.server", "--engine", "mpk", "--model", str(model), "--port", "0"],
        cwd=_REPO, capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 1
    lines = result.stderr.strip().splitlines()
    assert len(lines) == 1 and lines[0].startswith(expected), result.stderr
    assert "Traceback" not in result.stderr
