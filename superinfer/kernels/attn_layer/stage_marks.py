# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measurement only (CLAIMS.md records 4 and 7): where the complete regular
layer launch spends its span, stage by stage, at serving shapes; with
``--arms``, record 7's copy/load arms against v0 (``back_half.ARMS``).

One launch = front half + MLA + combine + wo_a + wo_b + the mHC coefficients
(today's default stack), 6 rows, each with 512 live compressed keys spread
over a cache of ``ctx // ratio`` positions, read flush (clean L2) before
every launch. Per launch the span (first CTA start to last CTA end) is cut at
the last CTA's completion of each stage, so the stages add up to the span:

- front: start -> last "front: q tiles done"
- MLA: -> last "MLA tasks done"
- combine: -> last "combine tasks done"
- wo_a: -> last "wo_a tile done"
- wo_b: -> last "end"

LATENCY.md section 5's rows (A, B+C+D, E+F) are printed too, as in amd #23.
The unmarked launch is also timed as graph replays. Outputs are checked
against the torch reference at each context before timing.

    python superinfer/kernels/attn_layer/stage_marks.py [--contexts 32768,...]
"""

import argparse
import sys
from functools import partial
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_back_half as cb  # noqa: E402

bh = cb.bh
MARK = {i: k for k, (i, _) in enumerate(cb.MARKS)}
STAGES = (
    ("front", 16),
    ("MLA", 1),
    ("combine", 2),
    ("wo_a", 5),
    ("wo_b", 8),
)


def stage_table(at):
    """``at``: [launches, CTAs, marks] us after the first start. Returns
    per-launch stage durations (dict of arrays) and the span."""
    last = np.nanmax(at, axis=1)
    med = np.nanmedian(at, axis=1)
    prev = np.nanmin(at[:, :, MARK[0]], axis=1)
    out = {}
    for name, m in STAGES:
        done = last[:, MARK[m]]
        out[name] = done - prev
        prev = done
    out["span"] = last[:, MARK[8]] - np.nanmin(at[:, :, MARK[0]], axis=1)
    out["A front (median CTA)"] = med[:, MARK[16]]
    out["B+C+D"] = med[:, MARK[2]] - last[:, MARK[16]]
    out["E+F"] = last[:, MARK[8]] - med[:, MARK[2]]
    return out


def boot_share(x, span, rng, n=2000):
    i = rng.integers(0, x.size, (n, x.size))
    s = np.median(x[i], 1) / np.median(span[i], 1)
    return np.percentile(s, 2.5), np.percentile(s, 97.5)


def rec7_equal(inp, packed, fa, stats, arms, label):
    """Fresh SWA records and NaN-filled outputs per arm, compared bitwise with
    v0's: the record 7 arms only change when bytes arrive."""
    dev, t = inp["q"].device, inp["T"]
    slots = fa[-1].cpu()
    idx = inp["swa_idx"][:, 0].cpu()
    for row in range(t):
        assert all(int(s) in idx[row] for s in slots[: row + 1])
        assert all(int(s) not in idx[row] for s in slots[row + 1 :])
    print(f"REC7-SLOTS {label}: causal coverage PASS, all {t} slots live")
    n_o = bh.MAX_TOKENS * bh.HEADS * bh.HEAD_DIM
    n_sm = torch.cuda.get_device_properties(dev).multi_processor_count
    ws = bh._workspace(dev)
    baseline, ok = None, True
    for arm in arms:
        cache = inp["swa_cache"].clone()
        out = torch.full((t, bh.HIDDEN), float("nan"), dtype=torch.bfloat16, device=dev)
        ws.bf16.fill_(float("nan"))
        for x in stats[4:7]:
            x.fill_(float("nan"))
        sub = None
        if arm == "s":
            sub = torch.full((n_sm, 4, 2), -1, dtype=torch.int64, device=dev)
        bh.launch(
            None, *cb.kernel_args(dict(inp, swa_cache=cache))[1:], *packed, out,
            front=fa, mhc_stats=stats, arm=arm, prof_sub=sub,
        )  # fmt: skip
        torch.cuda.synchronize()
        got = {
            "out": out.clone(),
            "orot": ws.bf16[: t * bh.HEADS * bh.HEAD_DIM].clone(),
            "z": ws.bf16[n_o : n_o + t * bh.Z].clone(),
            "cache": cache,
            **{f"mhc{i}": x.clone() for i, x in enumerate(stats[4:7])},
        }
        finite = all(torch.isfinite(x).all().item() for x in got.values())
        if baseline is None:
            baseline = got
        same = {k: torch.equal(x, baseline[k]) for k, x in got.items()}
        good = finite and all(same.values())
        if sub is not None:
            ns = sub[:, :, 0].cpu()
            mla = int((ns[:, 0] > 0).sum())
            ordered = bool((ns[ns[:, 0] > 0].diff(dim=1) >= 0).all())
            good &= mla > 0 and ordered
            print(f"REC7-STAMPS {label}: {mla} MLA CTAs stamped, ordered={ordered}")
        ok &= good
        print(
            f"REC7-EQUAL {label} {arm} {'PASS' if good else 'FAIL'}: {same}, "
            f"finite={finite}",
            flush=True,
        )
    return ok


def front_graphs(launches, flush, samples, rng):
    """Interleaved arms, cold L2 outside each timed replay; return raw us."""
    graphs, events = {}, {}
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for fn in launches.values():
            fn()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    for arm, fn in launches.items():
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn()
        graphs[arm] = graph
        events[arm] = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(samples)
        ]
    keys = list(launches)
    for i in range(samples):
        for j in rng.permutation(len(keys)):
            arm = keys[j]
            a, b = events[arm][i]
            flush()
            a.record()
            graphs[arm].replay()
            b.record()
    torch.cuda.synchronize()
    return {
        arm: np.array([a.elapsed_time(b) * 1e3 for a, b in ev])
        for arm, ev in events.items()
    }


def rec7_marks(launches, flush, runs, dev, rng):
    """Interleaved marked launches; arm "s" also fills its gather stamps."""
    n_sm = torch.cuda.get_device_properties(dev).multi_processor_count
    prof = torch.empty(n_sm, bh.PROF_POINTS, 2, dtype=torch.int64, device=dev)
    sub = torch.empty(n_sm, 4, 2, dtype=torch.int64, device=dev)
    arrays = {arm: [] for arm in launches}
    subs = []
    keys = list(launches)
    for _ in range(runs):
        for j in rng.permutation(len(keys)):
            arm = keys[j]
            prof.fill_(-1)
            extra = {}
            if arm == "s":
                sub.fill_(-1)
                extra = {"prof_sub": sub}
            flush()
            launches[arm](prof=prof, **extra)
            arrays[arm].append(prof.cpu().numpy().copy())
            if arm == "s":
                subs.append(sub.cpu().numpy().copy())
    stacked = {arm: np.stack(a) for arm, a in arrays.items()}
    return stacked, (np.stack(subs) if subs else None)


def _at(raw):
    """[launch, CTA, mark id] us after the launch's first CTA start."""
    ns = raw[:, :, :, 0].astype(np.int64)
    t0 = ns[:, :, 0].min(1)[:, None, None]
    return np.where(ns >= 0, (ns - t0) / 1e3, np.nan)


def rec7_diagnostics(label, arm, raw, n_a):
    at = _at(raw)
    rows = np.arange(at.shape[0])
    last = np.nanargmax(at[:, :, 8], 1)
    d67 = at[rows, last, 7] - at[rows, last, 6]
    d45 = np.nanmedian(at[:, :, 5] - at[:, :, 4], 1)
    m10 = np.nanmedian(at[:, :n_a, 10], 1)
    print(
        f"MEASURED REC7-DIAG {label} {arm}: last-ending CTA 6->7 "
        f"{np.median(d67):.3f}; wo_a 4->5 CTA median {np.median(d45):.3f}; "
        f"MLA median mark 10 {np.median(m10):.3f} us"
    )


def rec7_stamps(label, raw, subs, n_a):
    """Arm s: mark 9 -> insert wait -> gather converted -> all-Q wait -> Q
    loaded -> mark 10, per MLA CTA, median over launches of the CTA median."""
    ns = raw[:, :n_a, :, 0].astype(np.int64)
    st = subs[:, :n_a, :, 0].astype(np.int64)
    seq = [ns[:, :, 9]] + [st[:, :, i] for i in range(4)] + [ns[:, :, 10]]
    names = ("insert wait", "gather+convert", "all-Q wait", "Q load", "RoPE")
    parts = [
        f"{n} {np.median(np.median((b - a) / 1e3, 1)):.3f}"
        for n, a, b in zip(names, seq, seq[1:])
    ]
    print(f"MEASURED REC7-STAMPS {label} (mark 9 -> 10): " + " | ".join(parts))


def _build(arm):
    import time

    t = time.time()
    bh._ext(arm)
    return arm, time.time() - t


def rec7_build(arms, jobs):
    """Compile every arm's module before any timing, ``jobs`` at a time."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=jobs, mp_context=ctx) as pool:
        for arm, sec in pool.map(_build, arms):
            print(f"REC7-BUILD {arm} PASS {sec:.0f} s", flush=True)
    print("REC7-BUILD ALL PASS", flush=True)
    return 0


def rec7(args):
    from superinfer.bench import mhc_stats_ref

    if args.build_only:
        return rec7_build(args.arms.split(","), args.jobs)

    dev = torch.device("cuda")
    gpu = torch.cuda.get_device_name()
    rng = np.random.default_rng(0)
    if args.mutant:
        arms = ["v0", "mut_a", "mut_c"]
    else:
        arms = list(dict.fromkeys(["v0", *args.arms.split(",")]))
    points = [tuple(map(int, x.split(":"))) for x in args.points.split(",")]
    major = torch.cuda.get_device_capability(dev)[0]
    keys = ("dyn_smem", "static_smem", "blocks_per_sm", "registers", "local_bytes",
            "binary_version", "counters")  # fmt: skip
    for arm in arms:
        info = dict(zip(keys, bh._ext(arm).info(torch.cuda.current_device())))
        assert info["binary_version"] == (90 if major >= 9 else 89), info
        print(f"MEASURED REC7-BUILD {arm} {bh.ARMS[arm]}: {info}", flush=True)
    ok, claim = True, {}
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
    for ratio, ctx in points:
        label = f"ratio {ratio} ctx {ctx}"
        inp = cb.make_inputs(6, ratio, seed=ratio + 1, device=dev, ctx=ctx)
        packed = tuple(bh.pack_tiles(*bh.requant_exact(inp[k])) for k in ("wa", "wb"))
        fa = cb.front_args(cb.make_front(inp, ratio + 11, dev, causal_slots=True))
        case = mhc_stats_ref.make_case(6, 1, dev)
        outs = [torch.empty(6, n, device=dev) for n in (4, 16, 4)]
        stats = (case["residual"], case["fn"], case["scale"], case["base"], *outs)
        good = rec7_equal(inp, packed, fa, stats, arms, label)
        ok &= good
        if not good or args.check_only:
            continue
        n_a = 6 * (2 + (8 if ratio else 0))
        out = torch.empty(6, bh.HIDDEN, dtype=torch.bfloat16, device=dev)
        launches = {
            arm: partial(
                bh.launch, None, *cb.kernel_args(inp)[1:], *packed, out,
                front=fa, mhc_stats=stats, arm=arm,
            ) for arm in arms
        }  # fmt: skip
        flush = cb.make_flush(args.flush, dev)
        us = front_graphs(launches, flush, args.samples, rng)
        raw, subs = rec7_marks(launches, flush, args.launches, dev, rng)
        tables = {}
        for arm, pr in raw.items():
            ns = pr[:, :, [m for m, _ in cb.MARKS], 0].astype(np.int64)
            t0 = ns[:, :, 0].min(1)[:, None, None]
            tables[arm] = stage_table(np.where(ns >= 0, (ns - t0) / 1e3, np.nan))
        base = tables["v0"]["span"]
        for arm in arms:
            span = tables[arm]["span"]
            ix = rng.integers(0, len(span), (2000, len(span)))
            delta = np.median(base[ix], 1) - np.median(span[ix], 1)
            lo, hi = np.percentile(delta, [2.5, 97.5])
            gix = rng.integers(0, args.samples, (2000, args.samples))
            gd = np.median(us["v0"][gix], 1) - np.median(us[arm][gix], 1)
            glo, ghi = np.percentile(gd, [2.5, 97.5])
            saving = float(np.median(base) - np.median(span))
            if arm == "abc" and ctx == 136000 and ratio in (1, 2):
                claim[ratio] = (saving, float(lo), float(hi))
            p10, p50, p90 = np.percentile(us[arm], [10, 50, 90])
            print(
                f"MEASURED REC7-ARM {label} {arm}: span {np.median(span):.3f} "
                f"unmarked {p50:.3f} p10/p90 {p10:.3f}/{p90:.3f} us; saving_span "
                f"{saving:.3f} 95%CI [{lo:.3f},{hi:.3f}]; saving_unmarked "
                f"{np.median(us['v0']) - p50:.3f} 95%CI [{glo:.3f},{ghi:.3f}]; "
                f"{args.samples} replays, {args.launches} marks, "
                f"flush {args.flush}, {gpu}"
            )
            print(
                f"MEASURED REC7-STAGES {label} {arm}: "
                + " | ".join(f"{n} {np.median(tables[arm][n]):.3f}" for n, _ in STAGES)
            )
            rec7_diagnostics(label, arm, raw[arm], n_a)
        if subs is not None:
            rec7_stamps(label, raw["s"], subs, n_a)
        if args.output:
            np.savez_compressed(
                args.output / f"rec7-r{ratio}-c{ctx}.npz",
                **{f"marks_{arm}": a for arm, a in raw.items()},
                **{f"us_{arm}": a for arm, a in us.items()},
                **({"sub_s": subs} if subs is not None else {}),
            )
    verdict = "INVALID" if not ok else "INCONCLUSIVE"
    if ok and set(claim) == {1, 2}:
        if all(d >= 5 and lo > 3 for d, lo, _ in claim.values()):
            verdict = "SUPPORTED"
        elif all(hi < 5 for _, _, hi in claim.values()):
            verdict = "REJECTED"
    if major < 9 and ok:
        verdict = "NOT_GRADED_SM89_FUNCTIONAL_ONLY"
    if not args.mutant:
        print(f"VERDICT record7 {verdict}: {claim}; equality={ok}")
    print(
        f"REC7 {'PASS' if ok else 'FAIL'}; "
        f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB; {gpu}",
        flush=True,
    )
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--contexts", default="32768,136000,340000")
    ap.add_argument("--ratios", default="2,1")
    ap.add_argument("--launches", type=int, default=200)
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--flush", default="read")
    ap.add_argument("--tol", type=float, default=5e-4)
    ap.add_argument(
        "--mutant",
        action="store_true",
        help="drop a key in the reference; with --check-only, record 7's mutants",
    )
    ap.add_argument("--arms", help="record 7 arms, e.g. v0,a,ab,c,abc,s")
    ap.add_argument("--points", default="2:136000,1:136000,2:32768,0:0")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--build-only", action="store_true", help="record 7: compile arms")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    if args.arms or (args.mutant and args.check_only):
        return rec7(args)
    dev = torch.device("cuda")
    rng = np.random.default_rng(0)
    gpu = torch.cuda.get_device_name()
    ok = True
    from superinfer.bench import mhc_stats_ref

    for ratio in map(int, args.ratios.split(",")):
        for ctx in map(int, args.contexts.split(",")):
            inp = cb.make_inputs(6, ratio, seed=ratio + 1, device=dev, ctx=ctx)
            packed = tuple(
                bh.pack_tiles(*bh.requant_exact(inp[k])) for k in ("wa", "wb")
            )
            want = cb.reference(inp, drop=1 if args.mutant else 0)
            got = cb.run_kernel(inp, packed)
            err = cb.rel(got["orot"], want["orot"])
            good = err <= args.tol
            ok &= good
            fa = cb.front_args(cb.make_front(inp, ratio + 11, dev))
            case = mhc_stats_ref.make_case(6, 1, dev)
            outs = [torch.empty(6, n, device=dev) for n in (4, 16, 4)]
            stats = (case["residual"], case["fn"], case["scale"], case["base"], *outs)
            out = torch.empty(6, bh.HIDDEN, dtype=torch.bfloat16, device=dev)
            launch = partial(
                bh.launch, None, *cb.kernel_args(inp)[1:], *packed, out,
                front=fa, mhc_stats=stats,
            )  # fmt: skip
            t = cb.time_graph(launch, cb.make_flush(args.flush, dev), args.samples)
            at = cb.timeline(
                inp, packed, args.launches, ratio, args.flush, False, fa, True
            )
            tab = stage_table(at)
            med = {k: float(np.median(v)) for k, v in tab.items()}
            span = med["span"]
            label = f"ratio {ratio} ctx {ctx}"
            print(
                f"MEASURED {label}: mla vs reference {err:.2e} "
                f"({'ok' if good else 'FAIL'}); unmarked launch p10/p50/p90 "
                f"{t[0]:.2f}/{t[1]:.2f}/{t[2]:.2f} us ({args.samples} graph "
                f"replays, flush {args.flush}, {gpu})"
            )
            parts = []
            for name, _ in STAGES:
                lo, hi = boot_share(tab[name], tab["span"], rng)
                parts.append(
                    f"{name} {med[name]:.2f} ({100 * med[name] / span:.0f}% "
                    f"[{100 * lo:.0f}, {100 * hi:.0f}])"
                )
            print(
                f"MEASURED {label} stages, us (share of span, 95% CI), "
                f"{args.launches} marked launches: "
                + " | ".join(parts)
                + f" | span {span:.2f}"
            )
            print(
                f"MEASURED {label} LATENCY rows: A {med['A front (median CTA)']:.2f}"
                f" | B+C+D {med['B+C+D']:.2f} | E+F {med['E+F']:.2f}"
            )
            top = max((med[n], n) for n, _ in STAGES)
            print(
                f"ATTN-STAGES {label}: dominant {top[1]} "
                f"{100 * top[0] / span:.0f}% of span {span:.2f} us"
            )
            del inp, want, got
            torch.cuda.empty_cache()
    peak = torch.cuda.max_memory_allocated() / 2**30
    verdict = "PASS" if ok else "FAIL"
    print(f"ATTN-STAGES {verdict} (outputs vs reference); peak {peak:.1f} GiB")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
