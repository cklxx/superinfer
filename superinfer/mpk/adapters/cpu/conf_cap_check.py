"""CONF-CAP-CHECK: the confidence cap's prefix rule (patch 0051) against the rule the device task implements.

    python -m superinfer.mpk.adapters.cpu.conf_cap_check

The device keeps the longest prefix of draft rows whose sigmoid score stays at or above sigmoid(threshold), threshold a logit from MPK_CONF_CAP_THR (default -0.75), a score exactly on the cut kept, and verifies that many drafts plus the bonus row. Every rank verifies rank 0's count: the task broadcasts it, so two ranks given different scores still agree. This states that rule independently and checks the shared reference (superinfer.mpk.dspark_cap) against it, including the default threshold and a pair of ranks that disagree near the cut. Last line `CONF-CAP-CHECK: PASS|FAIL`. No GPU.
"""

from __future__ import annotations

import math
import os

from superinfer.mpk.dspark_cap import DEFAULT_THRESHOLD, cap_threshold, verify_rows

# a score between sigmoid(-0.75) and sigmoid(+0.75): kept by the right cut, dropped if the sign flips
_BETWEEN = 0.5


def device_rows(scores: list[float], threshold: float) -> int:
    """The device's cap_rows, written out: kept drafts (score >= sigmoid(threshold)) plus the bonus row."""
    cut = 1.0 / (1.0 + math.exp(-threshold))
    kept = len(scores)
    for i, score in enumerate(scores):
        if not (score >= cut):
            kept = i
            break
    return kept + 1


def main() -> int:
    bad = []
    os.environ.pop("MPK_CONF_CAP_THR", None)
    if cap_threshold() != DEFAULT_THRESHOLD or DEFAULT_THRESHOLD != -0.75:
        bad.append(f"default threshold {cap_threshold()} is not -0.75")

    cut = 1.0 / (1.0 + math.exp(-DEFAULT_THRESHOLD))
    cases = {
        "all kept": [0.9, 0.8, 0.7, 0.6],
        "drops at the second": [0.9, cut - 1e-6, 0.9],
        "exact cut kept": [cut, cut, 0.1],
        "sign-sensitive": [_BETWEEN, 0.9],
        "empty": [],
        "first dropped": [cut - 1e-4, 0.99],
    }
    for name, scores in cases.items():
        got, want = verify_rows(scores, DEFAULT_THRESHOLD), device_rows(scores, DEFAULT_THRESHOLD)
        if got != want:
            bad.append(f"{name}: CPU {got} rows, device rule {want}")

    # rank 0 keeps everything, rank 1 drops the near-cut row; both ranks must verify rank 0's count
    rank0, rank1 = [0.9, 0.8, 0.7], [0.9, cut - 1e-6, 0.9]
    agreed, other = verify_rows(rank0, DEFAULT_THRESHOLD), device_rows(rank1, DEFAULT_THRESHOLD)
    if agreed != device_rows(rank0, DEFAULT_THRESHOLD) or agreed == other:
        bad.append(f"ranks disagree: rank 0 keeps {agreed} rows, rank 1 would keep {other}")

    os.environ["MPK_CONF_CAP_THR"] = "not-a-number"
    try:
        cap_threshold()
        bad.append("a bad MPK_CONF_CAP_THR was accepted")
    except ValueError:
        pass
    finally:
        os.environ.pop("MPK_CONF_CAP_THR", None)

    print(f"CONF-CAP-CHECK: {'PASS' if not bad else 'FAIL'}"
          + ("" if not bad else " " + "; ".join(bad)))
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
