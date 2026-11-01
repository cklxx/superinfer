# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measurement only (CLAIMS.md record 4): where the complete regular layer
launch spends its span, stage by stage, at serving shapes.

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


def front_equal(inp, packed, fa, stats, variants, label):
    """Fresh records per arm: replaying an inserted cache hides the slot mutant."""
    dev, t = inp["q"].device, inp["T"]
    slots = fa[-1].cpu()
    idx = inp["swa_idx"][:, 0].cpu()
    for row in range(t):
        assert all(int(s) in idx[row] for s in slots[: row + 1])
        assert all(int(s) not in idx[row] for s in slots[row + 1 :])
    print(f"FRONT-SLOTS {label}: causal coverage PASS, all {t} slots live")
    n_o = bh.MAX_TOKENS * bh.HEADS * bh.HEAD_DIM
    baseline, ok = None, True
    for variant, tail_check in [(v, False) for v in variants] + [(0, True)]:
        cache = inp["swa_cache"].clone()
        out = torch.empty(t, bh.HIDDEN, dtype=torch.bfloat16, device=dev)
        tail = None
        if tail_check:
            tail = torch.empty(
                torch.cuda.get_device_properties(dev).multi_processor_count,
                2,
                dtype=torch.int64,
                device=dev,
            )
        bh.launch(
            None, *cb.kernel_args(dict(inp, swa_cache=cache))[1:], *packed, out,
            front=fa, mhc_stats=stats, front_variant=variant, prof_tail=tail,
        )  # fmt: skip
        ws = bh._workspace(dev).bf16
        got = {
            "out": out,
            "orot": ws[: t * bh.HEADS * bh.HEAD_DIM].clone(),
            "z": ws[n_o : n_o + t * bh.Z].clone(),
            "cache": cache,
            **{f"mhc{i}": x.clone() for i, x in enumerate(stats[4:7])},
        }
        finite = all(torch.isfinite(x).all().item() for x in got.values())
        if baseline is None:
            baseline = got
        same = {k: torch.equal(x, baseline[k]) for k, x in got.items()}
        good = finite and all(same.values())
        ok &= good
        print(
            f"FRONT-EQUAL {label} v{variant} tail={int(tail_check)} "
            f"{'PASS' if good else 'FAIL'}: {same}, finite={finite}",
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
    for variant, fn in launches.items():
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn()
        graphs[variant] = graph
        events[variant] = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(samples)
        ]
    keys = list(launches)
    for i in range(samples):
        for j in rng.permutation(len(keys)):
            v = keys[j]
            a, b = events[v][i]
            flush()
            a.record()
            graphs[v].replay()
            b.record()
    torch.cuda.synchronize()
    return {
        v: np.array([a.elapsed_time(b) * 1e3 for a, b in ev])
        for v, ev in events.items()
    }


def front_marks(launches, flush, runs, dev, rng):
    n_sm = torch.cuda.get_device_properties(dev).multi_processor_count
    prof = torch.empty(n_sm, bh.PROF_POINTS, 2, dtype=torch.int64, device=dev)
    tail = torch.empty(n_sm, 2, dtype=torch.int64, device=dev)
    arrays = {v: [] for v in launches}
    tails, base = [], []
    keys = list(launches)
    for _ in range(runs):
        for j in rng.permutation(len(keys)):
            v = keys[j]
            prof.fill_(-1)
            flush()
            launches[v](prof=prof)
            arrays[v].append(prof.cpu().numpy().copy())
        prof.fill_(-1)
        tail.fill_(-1)
        flush()
        launches[0](prof=prof, prof_tail=tail)
        base.append(prof.cpu().numpy().copy())
        tails.append(tail.cpu().numpy().copy())
    return {v: np.stack(a) for v, a in arrays.items()}, np.stack(base), np.stack(tails)


def front_variants(args):
    from superinfer.bench import mhc_stats_ref

    dev = torch.device("cuda")
    gpu = torch.cuda.get_device_name()
    rng = np.random.default_rng(0)
    variants = list(dict.fromkeys([0] + list(map(int, args.variants.split(",")))))
    if args.mutant:
        variants = [0, 9]
    points = [tuple(map(int, x.split(":"))) for x in args.points.split(",")]
    major = torch.cuda.get_device_capability(dev)[0]
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    for v in variants:
        info = bh._ext(bool(v)).build_info(torch.cuda.current_device())
        assert info["binary_version"] == (90 if major >= 9 else 89)
        path = "normal-gather"
        if v & 1:
            path = "sm90-shared-bulk" if major >= 9 else "sm89-global-scratch"
        print(
            f"MEASURED FRONT-PATH v{v}: {path}; {info}; "
            f"T1_active={bool(v & 2 and sms - 17 >= 112)}",
            flush=True,
        )
    tail_info = bh._ext("tail").build_info(torch.cuda.current_device())
    print(f"MEASURED FRONT-PATH v0-tail: {tail_info}")
    ok = True
    claim = {}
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
        good = front_equal(inp, packed, fa, stats, variants, label)
        ok &= good
        if not good or args.check_only:
            continue
        out = torch.empty(6, bh.HIDDEN, dtype=torch.bfloat16, device=dev)
        launches = {
            v: partial(
                bh.launch, None, *cb.kernel_args(inp)[1:], *packed, out,
                front=fa, mhc_stats=stats, front_variant=v,
            ) for v in variants
        }  # fmt: skip
        flush = cb.make_flush(args.flush, dev)
        us = front_graphs(launches, flush, args.samples, rng)
        raw, base_tail, tail = front_marks(launches, flush, args.launches, dev, rng)
        tables = {}
        for v, pr in raw.items():
            ns = pr[:, :, [m for m, _ in cb.MARKS], 0].astype(float)
            ns[ns < 0] = np.nan
            at = (ns - np.nanmin(ns[:, :, 0], axis=1)[:, None, None]) / 1e3
            tables[v] = stage_table(at)
        for v in variants:
            span = tables[v]["span"]
            ix = rng.integers(0, len(span), (2000, len(span)))
            delta = np.median(tables[0]["span"][ix], 1) - np.median(span[ix], 1)
            lo, hi = np.percentile(delta, [2.5, 97.5])
            graph_ix = rng.integers(0, args.samples, (2000, args.samples))
            gd = np.median(us[0][graph_ix], 1) - np.median(us[v][graph_ix], 1)
            glo, ghi = np.percentile(gd, [2.5, 97.5])
            if v == 7 and ctx == 136000 and ratio in (1, 2):
                claim[ratio] = (
                    float(np.median(tables[0]["span"]) - np.median(span)),
                    float(lo),
                    float(hi),
                )
            p10, p50, p90 = np.percentile(us[v], [10, 50, 90])
            print(
                f"MEASURED FRONT-VARIANT {label} v{v}: span {np.median(span):.3f} "
                f"unmarked {p50:.3f} p10/p90 {p10:.3f}/{p90:.3f} us; "
                f"delta_span {np.median(tables[0]['span']) - np.median(span):.3f} "
                f"95%CI [{lo:.3f},{hi:.3f}]; delta_unmarked "
                f"{np.median(us[0]) - p50:.3f} 95%CI [{glo:.3f},{ghi:.3f}]; "
                f"{args.samples} replays, {args.launches} marks, "
                f"flush {args.flush}, {gpu}"
            )
            print(
                f"MEASURED FRONT-STAGES {label} v{v}: "
                + " | ".join(f"{n} {np.median(tables[v][n]):.3f}" for n, _ in STAGES)
            )
        edge = (tail[:, :, 0].max(1) - base_tail[:, :, 8, 0].max(1)) / 1e3
        duration = (tail[:, :, 0].max(1) - base_tail[:, :, 0, 0].min(1)) / 1e3
        print(
            f"MEASURED FRONT-TEARDOWN {label} v0: max(mark17)-max(mark8) "
            f"p10/p50/p90 {np.percentile(edge, [10, 50, 90]).tolist()} us; "
            f"full marked span {np.median(duration):.3f} us; "
            "baseline plus tail mark only"
        )
        if args.output:
            np.savez_compressed(
                args.output / f"front-r{ratio}-c{ctx}.npz",
                **{f"marks{v}": a for v, a in raw.items()},
                **{f"us{v}": a for v, a in us.items()},
                tail_marks=base_tail,
                tail=tail,
            )
    verdict = "INVALID" if not ok else "INCONCLUSIVE"
    if ok and set(claim) == {1, 2}:
        if all(d >= 5 and lo > 3 for d, lo, _ in claim.values()):
            verdict = "SUPPORTED"
        elif all(hi < 5 for _, _, hi in claim.values()):
            verdict = "REJECTED"
    if major < 9 and ok:
        verdict = "NOT_GRADED_SM89_FUNCTIONAL_ONLY"
    print(f"VERDICT record6 {verdict}: {claim}; equality={ok}")
    print(
        f"FRONT-VARIANTS {'PASS' if ok else 'FAIL'}; "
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
    ap.add_argument("--mutant", action="store_true", help="drop a key in the reference")
    ap.add_argument("--variants", help="record 6 front-variant bits, e.g. 0,4,2,1,3,7")
    ap.add_argument("--points", default="2:136000,1:136000,2:32768,0:0")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    if args.variants:
        return front_variants(args)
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
