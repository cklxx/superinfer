# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Environment switches for the DSpark draft path.

Kept free of torch and vllm imports so a CPU test can pin the semantics: every switch is read
once, the default reproduces the shipped behaviour, and an unparsable value fails loudly rather
than silently picking a side.
"""

from __future__ import annotations

import os

SHARDED_MARKOV_ENV = "SUPERINFER_DSPARK_SHARDED_MARKOV"


def sharded_markov_enabled(available: bool, env: dict | None = None) -> bool:
    """Whether the vocabulary-sharded Markov chain runs this session.

    ``available`` is the configuration's own answer (the model exposes the head and the group has
    more than one rank). The environment can only veto it or force it; forcing it on when the
    configuration cannot support it raises, because a forced chain that has no head would hang the
    draft step across ranks.
    """
    raw = (env if env is not None else os.environ).get(SHARDED_MARKOV_ENV)
    if raw is None or raw == "":
        return available
    value = raw.strip().lower()
    if value in ("1", "true", "on"):
        if not available:
            raise RuntimeError(
                f"{SHARDED_MARKOV_ENV}=1 but the sharded chain is not installable in this "
                "configuration (no Markov head, or a single rank); unset it or fix the config"
            )
        return True
    if value in ("0", "false", "off"):
        return False
    raise RuntimeError(f"{SHARDED_MARKOV_ENV}={raw!r} is not understood; use 1, 0, or unset")
