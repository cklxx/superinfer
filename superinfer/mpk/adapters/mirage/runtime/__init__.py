# Copied from mirage-project/mirage@63af900 (Apache-2.0) and modified in place; see NOTICE.
"""Superinfer-owned MPK runtime; importing the package does not initialize CUDA."""

from pathlib import Path

RUNTIME_ROOT = Path(__file__).resolve().parent


def load_runner(*, builder, **config):
    """Build the device runner when the engine starts."""
    from .engine.model_runner import ModelRunner, RunnerConfig
    from .model_registry import get_builder, register_model_builder

    register_model_builder(config["model"])(get_builder(builder))
    return ModelRunner(RunnerConfig(**config))
