# SPDX-License-Identifier: Apache-2.0
"""Does a linear layer survive E4M3 weights? A CPU gate for the real selection.

`markov_fp8_gate.py` quantises each row and checks whether that row's internal argmax
survives. For a GEMV or GEMM the selection is over output rows, not inside one row, so
that check is a proxy. This gate computes the actual logits: `X @ W.T` in full precision
against E4M3-quantised weights, and reports top-1 agreement, top-5 overlap, relative
logit error, and the change in top-1 margin.

The two tables it is meant for:

* the Markov table, `markov_w2` (draft vocab x rank), with `X` the `markov_w1`
  embeddings of the tokens that feed the five positions;
* the draft LM head (draft vocab x hidden), with `X` the draft hidden states.

Both are dumped on the node as .npy (JSONL is accepted too), so the gate stays CPU-only:

    python3 fp8_projection_gate.py w2.npy w1.npy --min-top1 0.999
    python3 fp8_projection_gate.py lm_head.npy hidden.npy --min-top1 0.999

Weights use the kernel's per-row scale (row peak -> 448). `--quantize-inputs` rounds `X`
to E4M3 as well (W8A8); the default is weight-only (W8A16). Needs numpy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

E4M3_MAX = 448.0
MIN_NORMAL = 2.0**-6
MIN_SUBNORMAL = 2.0**-9


def quantize_e4m3_array(values: np.ndarray) -> np.ndarray:
    """Vectorised round-to-nearest-even E4M3, matching the scalar gate's rule."""
    x = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError("non-finite value in the table")
    sign = np.where(x < 0.0, -1.0, 1.0)
    mag = np.abs(x)
    out = np.zeros_like(mag)

    normal = mag >= MIN_NORMAL
    frac, exponent = np.frexp(np.where(normal, mag, 1.0))
    mantissa = frac * 2.0
    exponent = exponent - 1
    mantissa = np.round(mantissa * 8.0) / 8.0
    carry = mantissa >= 2.0
    mantissa = np.where(carry, 1.0, mantissa)
    exponent = np.where(carry, exponent + 1, exponent)
    out = np.where(normal, np.ldexp(mantissa, exponent), out)

    subnormal = (mag < MIN_NORMAL) & (mag >= MIN_SUBNORMAL / 2.0)
    steps = np.round(mag / MIN_SUBNORMAL)
    out = np.where(subnormal, steps * MIN_SUBNORMAL, out)
    out = np.minimum(out, E4M3_MAX)
    return sign * out


def quantize_rowwise(weights: np.ndarray) -> np.ndarray:
    """Per-row scale (peak -> 448), as the Markov kernel and the LM head GEMM use."""
    weights = np.asarray(weights, dtype=np.float64)
    peak = np.max(np.abs(weights), axis=1, keepdims=True)
    scale = np.where(peak > 0.0, peak / E4M3_MAX, 1.0)
    return quantize_e4m3_array(weights / scale) * scale


def score(
    weights: np.ndarray,
    inputs: np.ndarray,
    quantize_inputs: bool = False,
    topk: int = 5,
) -> dict:
    """Compare full-precision and E4M3-weight logits for every input row."""
    weights = np.asarray(weights, dtype=np.float64)
    inputs = np.asarray(inputs, dtype=np.float64)
    if weights.ndim != 2 or inputs.ndim != 2:
        raise ValueError("weights and inputs must be 2-D")
    if weights.shape[1] != inputs.shape[1]:
        raise ValueError("weights and inputs disagree on the input dimension")

    quantized_weights = quantize_rowwise(weights)
    quantized_inputs = quantize_e4m3_array(inputs) if quantize_inputs else inputs

    logits = inputs @ weights.T
    quantized_logits = quantized_inputs @ quantized_weights.T
    diff = np.abs(quantized_logits - logits)
    denom = np.maximum(np.max(np.abs(logits), axis=1, keepdims=True), 1e-12)
    rel = diff / denom

    top1 = np.argmax(logits, axis=1)
    top1_q = np.argmax(quantized_logits, axis=1)
    kept = int(np.sum(top1 == top1_q))

    k = min(topk, weights.shape[0])
    top5 = np.argsort(-logits, axis=1)[:, :k]
    top5_q = np.argsort(-quantized_logits, axis=1)[:, :k]
    overlap = float(np.mean([len(set(a) & set(b)) / k for a, b in zip(top5, top5_q)]))

    ordered = np.sort(logits, axis=1)
    ordered_q = np.sort(quantized_logits, axis=1)
    margin = (
        ordered[:, -1] - ordered[:, -2]
        if weights.shape[0] > 1
        else np.zeros(len(inputs))
    )
    margin_q = (
        ordered_q[:, -1] - ordered_q[:, -2]
        if weights.shape[0] > 1
        else np.zeros(len(inputs))
    )
    return {
        "out_features": int(weights.shape[0]),
        "in_features": int(weights.shape[1]),
        "inputs": int(inputs.shape[0]),
        "topk": k,
        "top1_kept": kept,
        "top1_ratio": kept / len(inputs) if len(inputs) else 0.0,
        "topk_overlap": overlap,
        "max_rel_error": float(np.max(rel)) if rel.size else 0.0,
        "max_abs_error": float(np.max(diff)) if diff.size else 0.0,
        "min_margin": float(np.min(margin)),
        "max_margin_delta": float(np.max(np.abs(margin_q - margin))),
        "quantize_inputs": quantize_inputs,
    }


def verdict(report: dict, min_top1: float, max_rel: float) -> tuple[bool, str]:
    ok = report["top1_ratio"] >= min_top1 and report["max_rel_error"] <= max_rel
    line = (
        "FP8-PROJECTION-GATE: {status} out={out} in={inp} inputs={n} topk={k} "
        "top1_kept={kept}/{n} top1_ratio={ratio:.6f} topk_overlap={overlap:.6f} "
        "max_rel_error={rel:.6g} max_abs_error={abs_err:.6g} min_margin={margin:.6g} "
        "max_margin_delta={delta:.6g} thresholds top1>={min_top1} "
        "rel<={max_rel}".format(
            status="PASS" if ok else "FAIL",
            out=report["out_features"],
            inp=report["in_features"],
            n=report["inputs"],
            k=report["topk"],
            kept=report["top1_kept"],
            ratio=report["top1_ratio"],
            overlap=report["topk_overlap"],
            rel=report["max_rel_error"],
            abs_err=report["max_abs_error"],
            margin=report["min_margin"],
            delta=report["max_margin_delta"],
            min_top1=min_top1,
            max_rel=max_rel,
        )
    )
    return ok, line


def load_rows(path: Path) -> np.ndarray:
    """A 2-D .npy matrix, or a JSON array / JSONL of equal-length rows."""
    if path.suffix == ".npy":
        rows = np.load(path)
        if rows.ndim != 2:
            raise ValueError(f"{path}: expected a 2-D array")
        return rows.astype(np.float64)
    text = path.read_text().strip()
    if not text:
        raise ValueError(f"{path}: empty")
    try:
        rows = json.loads(text)
    except json.JSONDecodeError:
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not rows or not all(isinstance(row, list) for row in rows):
        raise ValueError(f"{path}: expected a list of rows")
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError(f"{path}: ragged rows")
    return np.asarray(rows, dtype=np.float64)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "weights", type=Path, help="JSON/JSONL, one row per output feature"
    )
    parser.add_argument(
        "inputs", type=Path, help="JSON/JSONL, one row per input vector"
    )
    parser.add_argument("--min-top1", type=float, default=0.999)
    parser.add_argument("--max-rel", type=float, default=0.07)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--quantize-inputs", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = score(
        load_rows(args.weights),
        load_rows(args.inputs),
        quantize_inputs=args.quantize_inputs,
        topk=args.topk,
    )
    ok, line = verdict(report, args.min_top1, args.max_rel)
    print(json.dumps(report, sort_keys=True) if args.json else line)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
