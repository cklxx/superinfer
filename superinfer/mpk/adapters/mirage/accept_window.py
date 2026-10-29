"""Exact diagnostic acceptance-window reduction; never infer pass boundaries from token IDs or polling."""

from __future__ import annotations


def acceptance_window(trace: list[int], decoded: int, k: int) -> dict:
    """Match node_reference.tau's j+k<256 rule, over actual recorded MPK pass boundaries."""
    if k != 5 or type(decoded) is not int or decoded < 256:
        raise ValueError("acceptance window requires k5 and at least 256 saved decoded IDs")
    if len(trace) != 256 or any(type(v) is not int or not 0 <= v <= k + 1 for v in trace):
        raise ValueError("acceptance window requires 256 integer offset slots in [0,k+1]")
    position = committed = steps = 0
    records = []
    # The final prefill pass already emitted the first golden token. A run with
    # exactly 256 saved IDs therefore advances at most 255 decode positions.
    while position < min(256, decoded - 1):
        count = trace[position]
        if count == 0:
            raise ValueError(f"acceptance window missing pass at decoded offset {position}")
        if any(trace[position + 1 : min(position + count, 256)]):
            raise ValueError(f"acceptance window contains an overlapping pass at decoded offset {position}")
        records.append({"offset": position, "accepted_plus_bonus": count})
        if position + k < 256:
            committed += count
            steps += 1
        position += count
    if any(trace[position:]):
        raise ValueError("acceptance window contains passes beyond the saved output extent")
    return {
        "scope": "unfused-target diagnostic; matched horizon, not matched generated history",
        "horizon": 256,
        "stop_rule": "j+k<256; advance j by accepted drafts plus bonus; no clipped crossing-pass numerator",
        "committed": committed,
        "passes": steps,
        "tau": committed / steps,
        "records": records,
    }
