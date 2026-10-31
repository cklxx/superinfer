# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measurement only: the weight-issue diagnostic's predeclared test
(CLAIMS.md "weight-copy timing") on SUPERINFER_ATTN_PROF serving marks.

Per launch, from the per-CTA marks: B+C+D = median CTA "combine tasks done"
minus the last CTA's "front: q tiles done"; E+F = the last CTA's "end" minus
median "combine tasks done"; span = last "end" minus first "start". Per layer,
ranks are the files sorted by pid. Each rank's candidate-minus-base median
difference gets a 95% bootstrap interval over launches (2000 resamples); the
layer's estimate is the mean over ranks with the ranks' intervals averaged.

    python wi_eval.py BASE_DIR CAND_DIR [LAYER ...]
"""

import sys
from pathlib import Path

import numpy as np

Q_DONE, COMBINE_DONE, START, END = 16, 2, 0, 8


def per_launch(path: Path) -> dict:
    a = np.load(path).astype(np.float64)[..., 0]  # [launches, CTAs, marks] ns
    a[a < 0] = np.nan
    t0 = np.nanmin(a[:, :, START], axis=1)
    comb = np.nanmedian(a[:, :, COMBINE_DONE], axis=1)
    end = np.nanmax(a[:, :, END], axis=1)
    return {
        "B+C+D": (comb - np.nanmax(a[:, :, Q_DONE], axis=1)) / 1e3,
        "E+F": (end - comb) / 1e3,
        "span": (end - t0) / 1e3,
    }


def boot_diff(x, y, rng, n=2000):
    x, y = x[~np.isnan(x)], y[~np.isnan(y)]
    d = [
        np.median(rng.choice(y, y.size)) - np.median(rng.choice(x, x.size))
        for _ in range(n)
    ]
    return np.median(y) - np.median(x), np.percentile(d, 2.5), np.percentile(d, 97.5)


def main() -> int:
    base, cand = Path(sys.argv[1]), Path(sys.argv[2])
    layers = sys.argv[3:] or ["10", "30"]
    rng = np.random.default_rng(0)
    verdicts = []
    for layer in layers:
        fb = sorted(base.glob(f"layer{layer}_pid*.npy"))
        fc = sorted(cand.glob(f"layer{layer}_pid*.npy"))
        if not fb or len(fb) != len(fc):
            print(f"layer {layer}: files {len(fb)} / {len(fc)}, skipped")
            continue
        for key in ("B+C+D", "E+F", "span"):
            ests = [
                boot_diff(per_launch(b)[key], per_launch(c)[key], rng)
                for b, c in zip(fb, fc)
            ]
            est, lo, hi = np.mean(ests, axis=0)
            print(
                f"layer {layer} {key:6s} cand - base {est:+6.2f} us "
                f"[{lo:+.2f}, {hi:+.2f}] over {len(ests)} ranks"
            )
            if key == "B+C+D":
                if hi < 0 and -est >= 0.5:
                    verdicts.append("SUPPORTED")
                elif -lo < 0.5:
                    verdicts.append("REJECTED")
                else:
                    verdicts.append("INCONCLUSIVE")
    verdict = verdicts[0] if verdicts and len(set(verdicts)) == 1 else "INCONCLUSIVE"
    print(f"WI-EVAL {verdict} (B+C+D shrink >= 0.5 us with the 95% interval below 0)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
