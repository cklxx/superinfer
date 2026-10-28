"""The confidence cap's prefix rule (patch 0051), shared by the device wiring and the CPU reference.

The device task keeps the longest prefix of draft rows whose confidence score stays at or above the sigmoid of the logit
threshold, and the verify pass runs that many drafts plus the bonus row. The stored scores are sigmoids and the threshold
is a logit, so the cut is sigmoid(threshold) = 1 / (1 + exp(-threshold)). A score exactly on the cut is kept. Every rank
verifies rank 0's count: the task broadcasts it, so two ranks with different scores still agree.
"""

from __future__ import annotations

import math
import os

DEFAULT_THRESHOLD = -0.75


def cap_threshold() -> float:
    """The logit threshold, MPK_CONF_CAP_THR, defaulting to -0.75."""
    raw = os.environ.get("MPK_CONF_CAP_THR", str(DEFAULT_THRESHOLD))
    try:
        return float(raw)
    except ValueError:
        raise ValueError(f"MPK_CONF_CAP_THR={raw!r}; expected a logit threshold") from None


def capped_prefix(scores: list[float], threshold: float) -> int:
    """The drafts kept: the longest prefix with every score at or above sigmoid(threshold)."""
    cut = 1.0 / (1.0 + math.exp(-threshold))
    for i, score in enumerate(scores):
        if score < cut:
            return i
    return len(scores)


def verify_rows(scores: list[float], threshold: float) -> int:
    """The device's cap_rows: the kept drafts plus the bonus row."""
    return capped_prefix(scores, threshold) + 1
