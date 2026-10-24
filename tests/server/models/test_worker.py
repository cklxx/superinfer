from __future__ import annotations

import multiprocessing
import sys
import traceback
import types

import pytest

from superinfer.models.ports.worker import register_models
from tests.server.models.helpers import RecordingRuntime


class FakeModule:
    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)


class FakeRuntime(RecordingRuntime, FakeModule):
    pass


def _registration_worker(pipe):
    try:
        # Fake only the import/Module/registry boundary. No fake numerical GPU assertions.
        nn = types.ModuleType("torch.nn")
        nn.Module = FakeModule
        torch = types.ModuleType("torch")
        torch.nn = nn
        sys.modules["torch"] = torch
        sys.modules["torch.nn"] = nn
        module = types.ModuleType("deepinfer.model_executor.models")
        original = object()

        class ModelRegistry:
            @staticmethod
            def load_model_cls(arch):
                return original if arch == "DeepseekV41ForCausalLM" else None

            @staticmethod
            def get_supported_archs():
                return ["DeepseekV41ForCausalLM"]

        module.ModelRegistry = ModelRegistry
        sys.modules[module.__name__] = module
        calls = []

        def factory(path, cfg, skip, plan, profile):
            calls.append((path, cfg, skip, plan.family, profile.family))
            return FakeRuntime()

        classes = register_models(factory)
        assert register_models(factory) == classes
        assert ModelRegistry.load_model_cls("DeepseekV41ForCausalLM") is original
        assert ModelRegistry.load_model_cls("unknown") is None
        assert len(ModelRegistry.get_supported_archs()) == 3
        from pathlib import Path

        for architecture, family, count in (("Glm5NextForConditionalGeneration", "glm_5_3", 45),
                                             ("KimiK3ForConditionalGeneration", "kimi_k3", 93)):
            cls = ModelRegistry.load_model_cls(architecture)
            assert cls is classes[architecture]
            assert cls.__name__ == architecture
            checkpoint = str(Path(__file__).with_name("fixtures") / family)
            model = cls.load_model(checkpoint, {"worker_config": True}, skip_load=True)
            assert isinstance(model, nn.Module)
            assert model(None, None, hidden_states=0) == 2 * count
            assert model.allocate_output(2) == [None, None]
            assert model.sample("logits", seed=7) == (("logits",), {"seed": 7})
            assert calls[-1] == (checkpoint, {"worker_config": True}, True, family, family)
        try:
            register_models(lambda *args: None)
        except RuntimeError as exc:
            assert "different runtime factory" in str(exc)
        else:
            raise AssertionError("a second factory silently replaced registered models")
        pipe.send("ok")
    except BaseException:
        pipe.send(traceback.format_exc())
    finally:
        pipe.close()


def test_registration_is_worker_only():
    with pytest.raises(RuntimeError, match="spawned engine worker"):
        register_models(lambda *args: None)


def test_spawned_worker_registers_and_loads_both_ports_without_editing_deepinfer():
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(target=_registration_worker, args=(child,))
    process.start()
    child.close()
    try:
        assert parent.poll(15), "worker did not reply"
        assert parent.recv() == "ok"
        process.join(5)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.terminate()
            process.join(5)
        parent.close()
