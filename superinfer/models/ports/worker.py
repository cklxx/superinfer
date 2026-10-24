"""In-memory DeepInfer registration, called only after the engine worker is spawned.

The adapter supplies ``runtime_factory(model_path, model_cfg, skip_load, plan, profile)``.
It must return a torch module implementing PortRuntime plus allocate_output/sample, with loaded
parameters registered as torch parameters. There is deliberately no default pretending to load
these families through DeepInfer's V4.1-only HF loader.

TODO(h200): implement and validate the checkpoint/quantization/cache runtime factory with C/G.
TODO(h200): validate SM90 kernels, recurrent-state lifecycle, HF logits and full-model serving.
"""

from __future__ import annotations

import json
import multiprocessing
from pathlib import Path
from typing import Callable


def register_models(runtime_factory: Callable, *, expert_parallel: bool = False) -> dict[str, type]:
    """Extend ModelRegistry in this worker's memory; never modify deepinfer files.

    Repeated registration with the same factory is safe. A different factory is rejected so
    a second engine cannot silently replace the first engine's checkpoint/cache implementation.
    """
    if multiprocessing.parent_process() is None:
        raise RuntimeError("Model ports must be registered inside a spawned engine worker")
    if not callable(runtime_factory):
        raise TypeError("runtime_factory must load the family's checkpoint and GPU cache runtime")

    import torch.nn as nn

    from deepinfer.model_executor.models import ModelRegistry

    from superinfer.models.ports.glm53 import Glm5NextForConditionalGeneration
    from superinfer.models.ports.h200 import profile_for
    from superinfer.models.ports.kimi_k3 import KimiK3ForConditionalGeneration

    registered = getattr(ModelRegistry, "_superinfer_ports", None)
    if registered is not None:
        factory, ep, classes = registered
        if factory is not runtime_factory or ep != expert_parallel:
            raise RuntimeError("Model ports already registered with a different runtime factory")
        return dict(classes)

    def make_model_class(port_class):
        class WorkerModel(nn.Module):
            def __init__(self, hf_config, runtime):
                super().__init__()
                if not isinstance(runtime, nn.Module):
                    raise TypeError("Port runtime must be a torch module owning its checkpoint parameters")
                self.runtime = runtime
                self.port = port_class(hf_config, runtime)

            @classmethod
            def load_model(cls, model_path, model_cfg, skip_load=False):
                hf_config = json.loads((Path(model_path) / "config.json").read_text())
                # Construct/validate the entire plan before any large checkpoint allocation.
                from superinfer.models.ports import glm53, kimi_k3

                builder = glm53.build_plan if port_class is Glm5NextForConditionalGeneration else kimi_k3.build_plan
                plan = builder(hf_config)
                profile = profile_for(plan.family, expert_parallel=expert_parallel)
                runtime = runtime_factory(model_path, model_cfg, skip_load, plan, profile)
                return cls(hf_config, runtime)

            def forward(self, kv_caches, input_metadata, hidden_states=None):
                return self.port.forward(kv_caches, input_metadata, hidden_states)

            def allocate_output(self, num_tokens):
                return self.runtime.allocate_output(num_tokens)

            def sample(self, *args, **kwargs):
                return self.runtime.sample(*args, **kwargs)

        WorkerModel.__name__ = port_class.__name__
        WorkerModel.__qualname__ = port_class.__name__
        return WorkerModel

    ports = (Glm5NextForConditionalGeneration, KimiK3ForConditionalGeneration)
    classes = {port.__name__: make_model_class(port) for port in ports}
    load_original = ModelRegistry.load_model_cls
    supported_original = ModelRegistry.get_supported_archs
    collisions = classes.keys() & set(supported_original())
    if collisions:
        raise RuntimeError(f"Refusing to replace existing model architectures: {sorted(collisions)}")

    def load_model_cls(architecture):
        return classes[architecture] if architecture in classes else load_original(architecture)

    def get_supported_archs():
        return list(dict.fromkeys([*supported_original(), *classes]))

    ModelRegistry.load_model_cls = staticmethod(load_model_cls)
    ModelRegistry.get_supported_archs = staticmethod(get_supported_archs)
    ModelRegistry._superinfer_ports = (runtime_factory, expert_parallel, classes)
    return dict(classes)
