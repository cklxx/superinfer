"""Private PD limits and coded failures; no additions to the frozen transfer seam."""

from __future__ import annotations

import math
import os


class PDError(RuntimeError):
    def __init__(self, code: str, detail: str):
        self.code = code
        super().__init__(f"{code}: {detail}")


def seconds(name: str, default: float) -> float:
    try:
        value = float(os.environ.get(name, default))
    except ValueError as exc:
        raise PDError("PD_INVALID_LIMIT", f"{name} must be a positive finite number") from exc
    if not math.isfinite(value) or value <= 0:
        raise PDError("PD_INVALID_LIMIT", f"{name} must be a positive finite number")
    return value
