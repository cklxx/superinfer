from dataclasses import replace

import pytest

from superinfer.engine.mpk import MPKEngine
from superinfer.engine.types import EngineRole
from superinfer.models import registry, tokenizer
from superinfer.server.args import ServerArgs
from superinfer.server.launch import build_runtime


@pytest.fixture
def tokenizers(monkeypatch):
    calls = []
    def load(path, trust_remote_code):
        calls.append((path, trust_remote_code))
        return tokenizer.ByteTokenizer()
    monkeypatch.setattr(tokenizer, "load_hf_tokenizer", load)
    return calls


def args(**changes):
    return replace(ServerArgs(engine="mpk", model="fake", model_family="glm_5_3", max_model_len=32), **changes)


def test_build_runtime_maps_explicit_args_without_device_imports(tokenizers):
    runtime = build_runtime(args(served_model_name="served"))
    assert isinstance(runtime.engine, MPKEngine)
    assert runtime.engine.info.model_id == "served"
    assert runtime.engine.info.model_family == "glm_5_3"
    assert runtime.engine.info.max_model_len == 32
    assert runtime.engine._config.max_batch_size == 1
    assert runtime.spec.family == registry.ModelFamily.GLM_5_3
    assert tokenizers == [("fake", True)]


def test_local_config_resolution_and_nested_context(tokenizers, monkeypatch, tmp_path):
    (tmp_path / "config.json").write_text('{"text_config":{"max_position_embeddings":48},"architectures":["fake"]}')
    configs = []
    def resolve(config):
        configs.append(config)
        return registry.spec_for(registry.ModelFamily.KIMI_K3)
    monkeypatch.setattr(registry, "resolve_family", resolve)
    runtime = build_runtime(args(model=str(tmp_path), model_family=None, max_model_len=None))
    assert runtime.engine.info.max_model_len == 48
    assert runtime.engine.info.model_family == "kimi_k3"
    assert configs[0]["architectures"] == ["fake"]
    assert tokenizers == [(str(tmp_path), True)]


def test_explicit_context_overrides_config(tokenizers, tmp_path):
    (tmp_path / "config.json").write_text('{"max_position_embeddings":48}')
    runtime = build_runtime(args(model=str(tmp_path)))
    assert runtime.engine.info.max_model_len == 32


@pytest.mark.parametrize("changes,match", [
    ({"model": None}, "requires --model"),
    ({"role": EngineRole.DECODE}, "UNIFIED"),
    ({"dp": 2}, "one device"),
    ({"ep": 2}, "one device"),
    ({"cp": 2}, "one device"),
    ({"nnodes": 2}, "one device"),
    ({"node_rank": 1}, "one device"),
    ({"model_family": None}, "--model-family"),
    ({"max_model_len": None}, "--max-model-len"),
    ({"max_model_len": 0}, "positive"),
])
def test_invalid_mpk_configuration_fails_before_tokenizer_load(tokenizers, changes, match):
    with pytest.raises(ValueError, match=match):
        build_runtime(args(**changes))
    assert tokenizers == []
