# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Switches for superinfer's serving paths, on by default on SM90.

vllm#64893's latency-specialized decode (``decode_backend=latency_specialized``)
owns the FULL-graph decode steps it runs. A superinfer path that would act inside
one of those steps, or on the metadata such a deployment builds, stands down
unless its switch is explicitly ``1`` (``stands_down``).
"""

import importlib.util
import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)


def flag(name: str, needs_superinfer: bool = False, default_on: bool = True) -> bool:
    """Return whether the path behind env var ``name`` is on.

    ``name=1`` turns it on and any other value off. Unset, it is on for SM90
    if ``default_on``, unless the path needs the ``superinfer`` package and that
    is not importable.
    """
    value = os.environ.get(name)
    if value is not None:
        return value == "1"
    if not default_on or not current_platform.is_device_capability(90):
        return False
    if needs_superinfer and importlib.util.find_spec("superinfer") is None:
        logger.info("%s off: the superinfer package is not importable", name)
        return False
    return True


_in_specialized_step = False


@contextmanager
def specialized_decode_step() -> Iterator[None]:
    """Mark a forward the specialized decode executor runs."""
    global _in_specialized_step
    previous, _in_specialized_step = _in_specialized_step, True
    try:
        yield
    finally:
        _in_specialized_step = previous


def specialized_decode_requested(vllm_config: Any) -> bool:
    extra = getattr(vllm_config, "additional_config", None)
    return isinstance(extra, dict) and (
        extra.get("decode_backend") == "latency_specialized"
    )


def stands_down(name: str, vllm_config: Any = None) -> bool:
    """Whether the path behind ``name`` yields to the specialized decode: inside
    one of its steps, or, given ``vllm_config``, anywhere in a deployment that
    requests it. ``name=1`` keeps the path on."""
    if os.environ.get(name) == "1":
        return False
    if not _in_specialized_step and not (
        vllm_config is not None and specialized_decode_requested(vllm_config)
    ):
        return False
    logger.info_once("%s stands down for the specialized decode", name)
    return True
