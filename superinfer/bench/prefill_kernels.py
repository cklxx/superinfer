# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kernel-level off vs on deltas of one profiled prefill iteration.

Inputs are nsys sqlite exports of `prefill_ab.py --profile` (the capture range
holds one generate call). For one device it prints, per side: GPU span, busy
time, idle gaps and the share of gap time where the host had not yet issued
the next launch. Then a per-name table (kernels, plus memcpy/memset by kind)
with count and total time off vs on, sorted by |delta|, and the all-reduce and
copy kernels on their own.

Usage: prefill_kernels.py OFF.sqlite ON.sqlite [--device 0] [--top 40]
"""

import argparse
import sqlite3
from collections import defaultdict

import regex as re

AR = re.compile(r"(?i)all.?reduce|ncclDevKernel|oneshot|twoshot|lamport")
COPY = re.compile(r"(?i)copy|CatArray")


def load(path: str, device: int):
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    names = dict(db.execute("SELECT id, value FROM StringIds"))
    kinds = dict(db.execute("SELECT id, label FROM ENUM_CUDA_MEMCPY_OPER"))
    ops = [
        (s, e, c, names.get(n, "?"))
        for s, e, c, n in db.execute(
            "SELECT start, end, correlationId, shortName"
            " FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE deviceId = ?",
            (device,),
        )
    ]
    for s, e, c, k, b in db.execute(
        "SELECT start, end, correlationId, copyKind, bytes"
        " FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE deviceId = ?",
        (device,),
    ):
        size = "large" if b >= 1 << 20 else "small"
        ops.append((s, e, c, f"memcpy {kinds.get(k, k)} {size}"))
    for s, e, c in db.execute(
        "SELECT start, end, correlationId FROM CUPTI_ACTIVITY_KIND_MEMSET"
        " WHERE deviceId = ?",
        (device,),
    ):
        ops.append((s, e, c, "memset"))
    api = {
        c: s
        for s, c in db.execute(
            "SELECT start, correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME"
        )
    }
    return sorted(ops), api


def side(path: str, device: int) -> dict:
    ops, api = load(path, device)
    busy = gaps = late = 0
    end = None
    for s, e, c, _ in ops:
        if end is not None and s > end:
            gaps += s - end
            # The host issued this op only after the GPU went idle.
            if api.get(c, 0) > end:
                late += min(s, api[c]) - end
        if end is None or e > end:
            busy += e - max(s, end) if end is not None else e - s
            end = e
    per = defaultdict(lambda: [0, 0.0])
    for s, e, _, n in ops:
        per[n][0] += 1
        per[n][1] += (e - s) / 1e3
    span = (ops[-1][1] - ops[0][0]) / 1e3 if ops else 0.0
    return {
        "ops": len(ops),
        "span": span,
        "busy": busy / 1e3,
        "gaps": gaps / 1e3,
        "late": late / 1e3,
        "per": per,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("off")
    parser.add_argument("on")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--top", type=int, default=40)
    args = parser.parse_args()
    off, on = side(args.off, args.device), side(args.on, args.device)

    print(f"device {args.device}, one profiled generate call per side (us)")
    print(f"  {'':34s} {'off':>12s} {'on':>12s} {'on-off':>10s}")
    for key, label in (
        ("span", "GPU span (first start to last end)"),
        ("busy", "GPU busy"),
        ("gaps", "GPU idle gaps"),
        ("late", "  of which host not yet launched"),
        ("ops", "ops (kernels + memcpy + memset)"),
    ):
        a, b = off[key], on[key]
        print(f"  {label:34s} {a:12.1f} {b:12.1f} {b - a:+10.1f}")

    names = set(off["per"]) | set(on["per"])
    rows = []
    for n in names:
        (ca, ta), (cb, tb) = off["per"].get(n, (0, 0.0)), on["per"].get(n, (0, 0.0))
        rows.append((tb - ta, n, ca, ta, cb, tb))
    rows.sort(key=lambda r: -abs(r[0]))
    print(f"\ntop {args.top} by |delta|: count and total us, off vs on")
    for d, n, ca, ta, cb, tb in rows[: args.top]:
        print(f"  {d:+10.1f}  {ca:5d} {ta:10.1f}  {cb:5d} {tb:10.1f}  {n[:70]}")
    for title, pattern in (("all-reduce kernels", AR), ("copy kernels", COPY)):
        print(f"\n{title}: count and total us, off vs on")
        for d, n, ca, ta, cb, tb in sorted(rows, key=lambda r: r[1]):
            if pattern.search(n):
                print(f"  {d:+10.1f}  {ca:5d} {ta:10.1f}  {cb:5d} {tb:10.1f}  {n[:70]}")
    # The window also holds one decode-classified attention pass (target layers
    # plus the draft layers), on both sides: stock FlashMLA decode off-side,
    # back_half_kernel on-side.
    decode = {
        name: side_["per"].get(kernel, (0, 0.0))[0]
        for name, side_, kernel in (
            ("off", off, "flash_fwd_splitkv_mla_fp8_sparse_kernel"),
            ("on", on, "back_half_kernel"),
        )
    }
    print(f"\ndecode-attention launches in the window: {decode}")


if __name__ == "__main__":
    main()
