# SPDX-License-Identifier: Apache-2.0
"""The DSpark sharded-Markov switch: default reproduces shipped behaviour, veto works, bad value fails.

The module is loaded from its path so this test runs on a CPU-only machine: importing the vllm
package pulls torch, and the switch itself needs nothing but `os`.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

FLAGS = (
    Path(__file__).resolve().parents[2]
    / "vllm/v1/worker/gpu/spec_decode/dspark/flags.py"
)
_spec = importlib.util.spec_from_file_location("dspark_flags", FLAGS)
flags = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(flags)

SHARDED_MARKOV_ENV = flags.SHARDED_MARKOV_ENV
sharded_markov_enabled = flags.sharded_markov_enabled


def test_unset_keeps_the_configuration_answer():
    assert sharded_markov_enabled(True, {}) is True
    assert sharded_markov_enabled(False, {}) is False
    assert sharded_markov_enabled(True, {SHARDED_MARKOV_ENV: ""}) is True


@pytest.mark.parametrize("value", ["0", "false", "OFF", " off "])
def test_veto_turns_it_off_even_when_installable(value):
    assert sharded_markov_enabled(True, {SHARDED_MARKOV_ENV: value}) is False


@pytest.mark.parametrize("value", ["1", "true", "ON"])
def test_force_on_works_only_when_installable(value):
    assert sharded_markov_enabled(True, {SHARDED_MARKOV_ENV: value}) is True
    with pytest.raises(RuntimeError, match="not installable"):
        sharded_markov_enabled(False, {SHARDED_MARKOV_ENV: value})


def test_a_value_that_is_neither_side_fails_loudly():
    with pytest.raises(RuntimeError, match="not understood"):
        sharded_markov_enabled(True, {SHARDED_MARKOV_ENV: "maybe"})
