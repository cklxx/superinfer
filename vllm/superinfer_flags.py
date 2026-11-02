# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Switches for superinfer's serving paths, on by default on SM90."""

import importlib.util
import os

from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)


def flag(name: str, needs_superinfer: bool = False) -> bool:
    """Return whether the path behind env var ``name`` is on.

    ``name=1`` turns it on and any other value off. Unset, it is on for SM90,
    unless the path needs the ``superinfer`` package and that is not importable.
    """
    value = os.environ.get(name)
    if value is not None:
        return value == "1"
    if not current_platform.is_device_capability(90):
        return False
    if needs_superinfer and importlib.util.find_spec("superinfer") is None:
        logger.info("%s off: the superinfer package is not importable", name)
        return False
    return True


def opt_in(name: str) -> bool:
    """Return whether candidate path ``name`` is on: only ``name=1`` enables it."""
    return os.environ.get(name) == "1"
