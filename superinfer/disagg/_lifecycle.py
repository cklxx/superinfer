"""Private PD limits and coded failures; no additions to the frozen transfer seam."""

from __future__ import annotations

import math


class PDError(RuntimeError):
    def __init__(self, code: str, detail: str):
        self.code = code
        super().__init__(f"{code}: {detail}")


def seconds(name: str, value: float) -> float:
    if isinstance(value, bool):
        raise PDError("PD_INVALID_LIMIT", f"{name} must be a positive finite number")
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise PDError("PD_INVALID_LIMIT", f"{name} must be a positive finite number") from exc
    if not math.isfinite(value) or value <= 0:
        raise PDError("PD_INVALID_LIMIT", f"{name} must be a positive finite number")
    return value
