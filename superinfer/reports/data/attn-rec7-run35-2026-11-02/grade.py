# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""CPU grader for CLAIMS record 7 (frozen ladder); argument: pulled attn-rec7 dir."""

import re
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
rng = np.random.default_rng(7)
N_BOOT = 10000
# Frozen MODEL savings, us a launch (CLAIMS section 7), same at every point.
FROZEN = {"a": (0.4, 2.1), "ab": (-0.1, 3.7), "c": (-0.2, 2.2), "abc": (-0.3, 5.9)}
POINTS = ("rec7-r2-c136000", "rec7-r1-c136000", "rec7-r2-c32768", "rec7-r0-c0")

main = (root / "main.log").read_text()
mutant = (root / "mutant.log").read_text()
eq = re.findall(r"^REC7-EQUAL (.+?) (\S+) (PASS|FAIL)", main, re.M)
equality = bool(eq) and all(r == "PASS" for *_, r in eq)
print(f"EQUALITY main.log: {len(eq)} arm-point checks, all PASS = {equality}")
mut_ok = (
    "REC7 FAIL" in mutant
    and re.search(r"mut_a FAIL:.*'out': False", mutant) is not None
    and re.search(r"mut_c FAIL:.*'z': False", mutant) is not None
    and re.search(r"ratio 2 ctx 32768 v0 PASS", mutant) is not None
)
print(f"MUTANTS mut_a/mut_c rejected = {mut_ok}")
for line in re.findall(r"^MEASURED REC7-BUILD .*$", main, re.M):
    print(line)


def at_of(raw):
    ns = raw[:, :, :, 0].astype(np.int64)
    t0 = ns[:, :, 0].min(1)[:, None, None]
    return np.where(ns >= 0, (ns - t0) / 1e3, np.nan)


def boot(a, b):
    """Saving median(a) - median(b) and its 95% CI over launches."""
    ia = rng.integers(0, len(a), (N_BOOT, len(a)))
    ib = rng.integers(0, len(b), (N_BOOT, len(b)))
    d = np.median(a[ia], 1) - np.median(b[ib], 1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(np.median(a) - np.median(b)), float(lo), float(hi)


claim, ledger = {}, []
for name in POINTS:
    f = root / "raw" / f"{name}.npz"
    d = np.load(f, allow_pickle=False)
    arms = [k[6:] for k in d.files if k.startswith("marks_")]
    ratio = int(name.split("-r")[1].split("-")[0])
    n_a = 6 * (2 + (8 if ratio else 0))
    at = {arm: at_of(d[f"marks_{arm}"]) for arm in arms}
    span = {
        arm: np.nanmax(x[:, :, 8], 1) - np.nanmin(x[:, :, 0], 1)
        for arm, x in at.items()
    }
    print(
        f"\n== {name}: {d['marks_v0'].shape[0]} marked launches, "
        f"{d['us_v0'].shape[0]} replays an arm (MEASURED; saving = v0 - arm)"
    )
    for arm in arms:
        x = at[arm]
        rows = np.arange(x.shape[0])
        last = np.nanargmax(x[:, :, 8], 1)
        d67 = np.median(x[rows, last, 7] - x[rows, last, 6])
        d45 = np.median(np.nanmedian(x[:, :, 5] - x[:, :, 4], 1))
        m10 = np.median(np.nanmedian(x[:, :n_a, 10], 1))
        s, lo, hi = boot(span["v0"], span[arm])
        g, glo, ghi = boot(d["us_v0"], d[f"us_{arm}"])
        tag = ""
        if arm in FROZEN:
            L, U = FROZEN[arm]
            tag = "HELD" if L <= s <= U else "MISSED"
            ledger.append((name, arm, s, lo, hi, g, L, U, tag))
        if arm == "abc" and name in POINTS[:2]:
            claim[ratio] = (s, lo, hi)
        print(
            f"  {arm:4s} span {np.median(span[arm]):7.3f} saving {s:+.3f} [{lo:+.3f},{hi:+.3f}] "
            f"unmarked {np.median(d[f'us_{arm}']):7.3f} saving {g:+.3f} [{glo:+.3f},{ghi:+.3f}] | "
            f"last-CTA 6->7 {d67:.3f} | wo_a 4->5 {d45:.3f} | MLA mark10 {m10:.3f} {tag}".rstrip()
        )
    if "sub_s" in d.files:
        raw = d["marks_s"][:, :n_a, :, 0].astype(np.int64)
        st = d["sub_s"][:, :n_a, :, 0].astype(np.int64)
        seq = [raw[:, :, 9]] + [st[:, :, i] for i in range(4)] + [raw[:, :, 10]]
        names = ("insert wait", "gather+convert", "all-Q wait", "Q load", "RoPE")
        vals = {
            n: float(np.median(np.median((b - a) / 1e3, 1)))
            for n, a, b in zip(names, seq, seq[1:])
        }
        print(
            "  S stamps mark 9 -> 10 (MLA CTA median, us): "
            + " | ".join(f"{n} {v:.3f}" for n, v in vals.items())
        )
        if ratio:
            print(
                f"  gather lever 2 (stamp half; DRAM <= 40% needs NCU): gather+convert >= 5.0: "
                f"{vals['gather+convert'] >= 5.0}"
            )
            print(
                f"  gather lever 3: insert wait or all-Q wait >= 5.0: "
                f"{max(vals['insert wait'], vals['all-Q wait']) >= 5.0}"
            )
    if "ab" in arms:
        m10 = {a: np.nanmedian(at[a][:, :n_a, 10], 1) for a in ("v0", "ab")}
        s, lo, hi = boot(m10["v0"], m10["ab"])
        print(
            f"  gather lever 1 (stamp half; DRAM >= 70% needs NCU): A+B moves median mark 10 "
            f"{s:+.3f} [{lo:+.3f},{hi:+.3f}] earlier; >= 2.0 with CI lower > 1.0: {s >= 2 and lo > 1}"
        )

verdict = "INVALID" if not equality else "INCONCLUSIVE"
if equality and set(claim) == {1, 2}:
    if all(s >= 5 and lo > 3 for s, lo, _ in claim.values()):
        verdict = "SUPPORTED"
    elif all(hi < 5 for *_, hi in claim.values()):
        verdict = "REJECTED"
if "'binary_version': 89" in main:
    verdict = "NOT_GRADED_SM89_FUNCTIONAL_ONLY"
print(
    f"\nVERDICT record7 (CPU regrade, integer ns): {verdict}; abc at 136K {claim}; "
    f"equality {equality}; mutants rejected {mut_ok}"
)
print("LEDGER (point, arm, span saving [CI], unmarked saving, frozen [L,U], grade):")
for n, arm, s, lo, hi, g, L, U, tag in ledger:
    print(
        f"  {n} {arm}: {s:+.3f} [{lo:+.3f},{hi:+.3f}] unmarked {g:+.3f} vs [{L},{U}] {tag}"
    )
on_node = re.search(r"^VERDICT record7 .*$", main, re.M)
print(f"ON-NODE {on_node.group(0) if on_node else 'missing'}")
