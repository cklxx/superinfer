# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A renamed serve flag must fail before the weights, not after."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location(
        "check_serve_argv", ROOT / "scripts/check_serve_argv.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


check = _load().check

# The rendered argv is one token per line: flag, then its value.
ARGV = "\n".join(
    [
        "--host",
        "127.0.0.1",
        "--tensor-parallel-size",
        "4",
        "--safetensors-load-strategy",
        "eager",
    ]
)

# Shaped like the pinned build's `vllm serve --help=all`.
HELP = """
Config Groups:
  --host HOST           Host name.
  --tensor-parallel-size, -tp TENSOR_PARALLEL_SIZE
                        Number of tensor parallel replicas.
  --safetensors-load-strategy SAFETENSORS_LOAD_STRATEGY
                        How to load safetensors.
"""


def test_a_plan_whose_flags_all_exist_passes():
    unknown, used, known = check(ARGV, HELP)
    assert unknown == []
    assert used == 3
    assert known >= 3


def test_a_flag_this_build_dropped_is_named():
    help_without = HELP.replace(
        "--safetensors-load-strategy SAFETENSORS_LOAD_STRATEGY", ""
    )
    unknown, _, _ = check(ARGV, help_without)
    assert unknown == ["--safetensors-load-strategy"]


def test_values_are_not_mistaken_for_flags():
    # Values live on their own lines; only tokens starting with -- are flags.
    _, used, _ = check("--host\n127.0.0.1\n", HELP)
    assert used == 1


def test_an_unparsable_help_text_is_not_silently_a_pass():
    # If the probe returns nothing, every flag would look unknown. The caller
    # must be able to tell that apart, so known is 0 and unknown is empty.
    unknown, _, known = check(ARGV, "")
    assert known == 0
    assert unknown == []
