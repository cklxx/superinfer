# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sweep the Hopper DenseFp8Linear tactics per serving shape; write a pinned table.

One H200. Per shape (seam, rows, N, K of a TP4 decode call): the current
``DISPATCH`` choice (or the pinned one, with
``SUPERINFER_DENSE_FP8_PINNED_TACTICS`` set) is the baseline. Candidates are
the legal ``Cute`` geometries (``cute_fits``), plus Humming tilings where the
baseline is Humming. Search:

0. seeds: the baseline and an earlier sweep's finalists (``--seeds LOG``) over
   every fitting (S, NS, prec) and reduce mode;
1. structure: every (tw, wm, kg, sk, cn, rm), at each S of 16, 8, 32 with its
   largest fitting NS (<= 8) and the baseline's precision, the split-K reduce
   modes rm 1 and 2 first, screened on a short alternation;
2. refine: the best structures over every fitting (S, NS, prec) and reduce
   mode, the structures interleaved;
3. final: the best candidates against the baseline, 5 alternations of (CUDA
   graph of 100 calls) x 100 replays, the first round dropped.

Every call cycles through weight copies totalling >= 240 MB, so each reads its
weight from DRAM, and back-to-back calls overlap their weight prefetch with the
previous call as PDL does in the decode chain. A candidate is kept only if its
output is bitwise the baseline's, or within the baseline's error to an FP32
reference (rel L2 <= 1.05x, max abs <= 1.5x). A shape is pinned when its
winner beats the baseline by >= 2% and >= 0.15 us per call; a pinned
baseline stays in the table when nothing beats it. ``DT_RM_MODES`` (default
0,1,2) limits the reduce modes; ``--preflight`` checks them per shape first.

Usage:
    python benchmarks/kernels/benchmark_dense_fp8_tactics.py --out pinned.json
    python benchmarks/kernels/benchmark_dense_fp8_tactics.py --seeds old.log ...
    python benchmarks/kernels/benchmark_dense_fp8_tactics.py --preflight 1
    python benchmarks/kernels/benchmark_dense_fp8_tactics.py --list
    CUTE_DSL_ARCH=sm_90a python ... --compile-only SHAPE [--limit N]

Serve with ``SUPERINFER_DENSE_FP8_PINNED_TACTICS=pinned.json``.
"""

import argparse
import collections
import gc
import itertools
import json
import os
import random
import statistics
import time
from types import SimpleNamespace

import regex as re
import torch

from vllm.models.deepseek_v41.nvidia.specialized_decode.hopper import dense

DEV = "cuda"
STREAM_BYTES = 240 << 20
# name: (seam, rows, n, k, mode, calls per decode step); verify 6 rows, draft 5
SHAPES = {
    "verify.wqa_wkv": ("wqa_wkv", 6, 1792, 5120, "plain", 40),
    "verify.wq_b": ("wq_b", 6, 8192, 1280, "fold", 40),
    "verify.wo_a": ("wo_a", 6, 2048, 4096, "group", 40),
    "verify.wo_b": ("wo_b", 6, 5120, 2048, "plain", 40),
    "verify.index_wq_b": ("index_wq_b", 6, 4096, 1280, "plain", 8),
    "verify.shared_down": ("shared_down", 6, 5120, 576, "plain", 40),
    "verify.engram_wkv": ("engram_wkv", 6, 6400, 6144, "plain", 2),
    **{  # DSpark K = 6 and 7 (7 and 8 rows); batch 2 and 3 at K = 5 (12, 18)
        f"verify{r}.{seam}": (seam, r, n, k, mode, w)
        for r in (7, 8, 12, 18)
        for seam, n, k, mode, w in (
            ("wqa_wkv", 1792, 5120, "plain", 40),
            ("wo_a", 2048, 4096, "group", 40),
            ("wo_b", 5120, 2048, "plain", 40),
            ("engram_wkv", 6400, 6144, "plain", 2),
        )
    },
    "draft.wqa_wkv": ("wqa_wkv", 5, 1792, 5120, "plain", 3),
    "draft.wq_b": ("wq_b", 5, 8192, 1280, "fold", 3),
    "draft.wo_a": ("wo_a", 5, 2048, 4096, "group", 3),
    "draft.wo_b": ("wo_b", 5, 5120, 2048, "plain", 3),
}
RM_MODES = tuple(int(m) for m in os.environ.get("DT_RM_MODES", "0,1,2").split(","))
HUMMING = ("_M8", "_M8S6", "_M8C2", "_M16S6", "_M16", "_M16C2", "_M16K256")


def structures(n, k, rows, base, sk1):
    """Stage 1: per (tw, wm, kg, sk, cn, rm), each S at its largest fitting
    NS; the rm 1 and 2 geometries, then the rest, each part shuffled."""
    out = ([], [])
    prec = base.prec if isinstance(base, dense.Cute) else 0
    for tw, wm, kg, sk, cn, rm in itertools.product(
        (1, 2, 4), (1, 2, 4), (1, 2, 4), (1, 2, 3, 4, 6, 8), (1, 2, 4, 8), RM_MODES
    ):
        if sk1 and sk != 1:
            continue
        for s in (16, 8, 32):
            for ns in range(8, 1, -1):
                c = dense.Cute(tw, s, ns, wm, kg, sk, prec, cn, rm)
                if dense.cute_fits(c, rows, n, k):
                    out[rm == 0].append(c)
                    break
    for part in out:
        random.Random(0).shuffle(part)  # a budget cut samples the whole space
    return out[0] + out[1]


def refinements(n, k, rows, c):
    """``c`` itself and in the other reduce modes, then every fitting (S, NS,
    prec) of its structure."""
    return [
        r
        for rm in (c.rm, *RM_MODES)
        if dense.cute_fits(r := c._replace(rm=rm), rows, n, k)
    ] + [
        r
        for s, ns, prec in itertools.product((8, 16, 32), range(2, 9), (0, 1))
        if dense.cute_fits(r := c._replace(S=s, NS=ns, prec=prec), rows, n, k)
    ]


def interleave(lists):
    out = []
    for c in itertools.chain(*itertools.zip_longest(*lists)):
        if c is not None and c not in out:
            out.append(c)
    return out


def mxfp8(n, k, g):
    w = torch.randn(n, k, generator=g, device=DEV).mul(100).clamp(-448, 448)
    s = torch.randint(110, 122, (-(-n // 32), k // 32), generator=g, device=DEV)
    s = s.to(torch.uint8).repeat_interleave(32, 0)[:n].contiguous()
    return w.to(torch.float8_e4m3fn), s


def dequant(w, s):
    w = w.float().unflatten(-1, (-1, 32))
    return (w * torch.exp2(s.float() - 127).unsqueeze(-1)).flatten(-2)


def humming_linear(w, s):
    """``w`` as the stock SM90 Humming W8A16 linear holds it."""
    from torch import nn

    from vllm.model_executor.layers.quantization.utils.humming import (
        convert_linear_layer_to_humming_standard,
        get_humming_linear_compute_config,
        prepare_humming_linear_layer_config,
        quant_key_to_input_schema,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp8Dynamic,
    )
    from vllm.utils.humming import create_humming_locks

    n, k = w.shape
    layer = nn.Module()
    layer.input_size_per_partition = layer.input_size = k
    layer.output_partition_sizes = [n]
    layer.params_dtype = torch.bfloat16
    layer.has_bias = False
    layer.weight = nn.Parameter(w.clone(), requires_grad=False)
    layer.weight_scale = nn.Parameter(
        s.clone().view(torch.float8_e8m0fnu), requires_grad=False
    )
    convert_linear_layer_to_humming_standard(
        layer=layer, name_map={"weight": "weight", "weight_scale": "weight_scale"}
    )
    config = prepare_humming_linear_layer_config(
        layer,
        {
            "quant_method": "humming",
            "dtype": "float8e4m3",
            "scale_dtype": "float8e8m0",
            "group_size": 32,
            "weight_scale_type": "group",
        },
        input_schema=quant_key_to_input_schema(kMxfp8Dynamic),
    )
    return layer, SimpleNamespace(
        layer_config=config,
        compute_config=get_humming_linear_compute_config(),
        locks=create_humming_locks(DEV),
    )


class Shape:
    """Weight copies, inputs and the FP32 reference of one shape."""

    def __init__(self, name):
        self.name = name
        seam, rows, n, k, mode, self.weight = SHAPES[name]
        self.seam, self.rows, self.n, self.k, self.mode = seam, rows, n, k, mode
        g = torch.Generator(device=DEV).manual_seed(n + k + rows)
        w, s = mxfp8(n, k, g)
        copies = max(2, -(-STREAM_BYTES // (n * k + n * k // 32)))
        ref = dequant(w, s)
        self.linears = []
        if mode == "group":
            bf16 = ref.bfloat16()
            for _ in range(copies):
                self.linears.append(dense.fp8_wo_a(SimpleNamespace(weight=bf16), 2))
            x = torch.randn(2, rows, k, generator=g, device=DEV).bfloat16()
            self.args = (x.transpose(0, 1),)
            self.want = torch.einsum(
                "tgk,gnk->tgn", self.args[0].float(), ref.view(2, n // 2, k)
            ).flatten(1)
            return
        for _ in range(copies):
            layer, hum = humming_linear(w, s)
            self.linears.append(
                dense.DenseFp8Linear(seam, layer.weight, layer.weight_scale, n, k, hum)
            )
        x = torch.randn(rows, k + 64, generator=g, device=DEV).bfloat16()[:, :k]
        self.args = (x,)
        self.want = x.float() @ ref.t()
        if mode == "fold":
            eps = 1e-6
            qr_kv = torch.randn(rows, 1792 + 64, generator=g, device=DEV) * 3
            qr_kv = qr_kv.bfloat16()[:, :1792]
            gamma = (1 + 0.1 * torch.randn(k, generator=g, device=DEV)).bfloat16()
            angles = torch.rand(4096, 32, generator=g, device=DEV) * 6.28
            cos_sin = torch.cat([angles.cos(), angles.sin()], -1).contiguous()
            positions = torch.randint(0, 4096, (rows,), generator=g, device=DEV)
            self.fold_args = (qr_kv, gamma, eps, cos_sin, positions)

    def base(self):
        """The served choice; above a seam's table (engram_wkv past 6 rows)
        the stock linear, i.e. Humming's own heuristic."""
        c = self.linears[0]._choice(self.rows)
        return dense.HEURISTIC if c is None else c

    def calls(self, c, fold=False):
        for lin in self.linears:
            lin._choice = lambda rows, c=c: c
        if fold:
            return [lambda lin=lin: lin.fold_q(*self.fold_args) for lin in self.linears]
        return [lambda lin=lin: lin(*self.args) for lin in self.linears]

    def error(self, c):
        out = self.calls(c)[0]().float()
        torch.accelerator.synchronize()
        d = out - self.want
        return out, (d.norm() / self.want.norm()).item(), d.abs().max().item()


def graph(calls, count):
    for f in calls[:2]:
        f()
    torch.accelerator.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(count):
            calls[i % len(calls)]()
    g.replay()
    torch.accelerator.synchronize()
    return g


def alternate(graphs, count, replays, rounds, drop=1):
    """Median us per call of each graph over ``rounds`` alternations of
    ``replays`` replays (order flips each round), the first ``drop`` dropped."""
    per = {k: [] for k in graphs}
    names = list(graphs)
    for r in range(rounds):
        for name in names if r % 2 == 0 else names[::-1]:
            a = torch.cuda.Event(enable_timing=True)
            b = torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(replays):
                graphs[name].replay()
            b.record()
            b.synchronize()
            per[name].append(a.elapsed_time(b) * 1e3 / (replays * count))
    return {k: statistics.median(v[drop:]) for k, v in per.items()}


def label(c):
    if isinstance(c, dense.Cute):
        return "cute(" + ",".join(f"{f}{getattr(c, f)}" for f in c._fields) + ")"
    return "humming" + json.dumps(c, sort_keys=True, separators=(",", ":"))


def load_seeds(path):
    """The ``DT-FINAL`` geometries of an earlier sweep log, per shape."""
    seeds = {}
    with open(path or os.devnull) as f:
        lines = f.read().splitlines()
    for line in lines:
        m = re.match(r"DT-FINAL (\S+) #\d+ \S+ us/call cute\(([^)]*)\)", line)
        if m:
            f = {k: int(v) for k, v in re.findall(r"([A-Za-z]+)(\d+)", m[2])}
            seeds.setdefault(m[1], []).append(dense.Cute(**f))
    return seeds


def sweep(name, budget_s, top, seeds=()):
    t0 = time.monotonic()
    sh = Shape(name)
    base = sh.base()
    fold = sh.mode == "fold"
    base_out, base_rel, base_max = sh.error(base)
    heads = sh.n // dense.FOLD_HEAD  # fold_q leaves the heads past n / 512 unwritten
    base_fold = sh.calls(base, True)[0]()[:, :heads].float() if fold else None
    base_g = graph(sh.calls(base, fold), 20)
    ok_cache = {}

    def admissible(c):
        key = label(c)
        if key not in ok_cache:
            try:
                out, rel, mx = sh.error(c)
            except Exception as e:  # noqa: BLE001 - an illegal geometry
                ok_cache[key] = (False, f"{type(e).__name__}")
                return ok_cache[key]
            same = torch.equal(out, base_out)
            ok = same or (rel <= base_rel * 1.05 + 1e-7 and mx <= base_max * 1.5)
            if ok and fold:  # the fold epilogue too: bitwise, or within two
                f = sh.calls(c, True)[0]()[:, :heads].float()  # outputs' error
                fd = ((f - base_fold).norm() / base_fold.norm()).item()
                same = same and torch.equal(f, base_fold)
                ok = same or fd <= 2.1 * base_rel + 1e-7
            ok_cache[key] = (ok, f"rel {rel:.2e} max {mx:.2e} bitwise {same}")
        return ok_cache[key]

    tried = set()

    def screen(cands, until):
        res = []
        for c in cands:
            if time.monotonic() - t0 > until:
                print(f"DT-BUDGET {name}: {until:.0f}s spent, {len(res)} screened")
                break
            if label(c) in tried:
                continue
            tried.add(label(c))
            if not admissible(c)[0]:
                continue
            g = graph(sh.calls(c, fold), 20)
            t = alternate({"b": base_g, "c": g}, 20, 10, 3, drop=0)
            res.append((t["c"] / t["b"], c))
            del g
        return sorted(res, key=lambda x: x[0])

    cands = structures(sh.n, sh.k, sh.rows, base, sk1=fold)
    if os.environ.get("DT_HUMMING_ONLY") == "1":  # pre-SM90 plumbing check
        cands = []
    if not isinstance(base, dense.Cute) or sh.seam in ("index_wq_b", "shared_down"):
        cands += [getattr(dense, h) for h in HUMMING] + [dense.HEURISTIC]
    precs = (0,) if os.environ.get("DT_NO_PREC") == "1" else (0, 1)

    def refine(seeds):
        return interleave(
            [
                [r for r in refinements(sh.n, sh.k, sh.rows, c) if r.prec in precs]
                for c in seeds
                if isinstance(c, dense.Cute)
            ]
        )

    stage0 = screen(refine([base, *seeds]), (0.35 if seeds else 0.15) * budget_s)
    stage1 = screen(cands, 0.7 * budget_s)
    ranked = sorted(stage0 + stage1, key=lambda x: x[0])
    stage2 = screen(refine([c for _, c in ranked[:top]]), budget_s)
    best = sorted(ranked + stage2, key=lambda x: x[0])[:top]
    finals, finals_g = {}, {}
    for i, (_, c) in enumerate(best):
        finals_g[f"c{i}"] = c
        finals[f"c{i}"] = graph(sh.calls(c, fold), 100)
    finals["base"] = graph(sh.calls(base, fold), 100)
    t = alternate(finals, 100, 100, 5)
    win = min(t, key=t.get)
    tb, tw = t["base"], t[win]
    plain = None
    if fold and win != "base":  # the 8 indexer layers call wq_b without the fold
        pg = {
            "base": graph(sh.calls(base), 100),
            "win": graph(sh.calls(finals_g[win]), 100),
        }
        plain = alternate(pg, 100, 100, 5)
    gain = tb - tw
    pin = win != "base" and gain >= 0.15 and gain / tb >= 0.02
    if pin and plain and plain["win"] > plain["base"] * 1.02:
        pin = False
    choice = finals_g.get(win, base)
    kept = not pin and (sh.seam, sh.rows, sh.n, sh.k) in dense.PINNED
    if kept:  # the pinned baseline stays in the table
        choice = base
    for rank, (k_, c) in enumerate(sorted(finals_g.items(), key=lambda kv: t[kv[0]])):
        print(
            f"DT-FINAL {name} #{rank} {t[k_]:.3f} us/call {label(c)} {admissible(c)[1]}"
        )
    print(
        f"DT-SHAPE {name} rows {sh.rows} {sh.n}x{sh.k}: base {label(base)} "
        f"{tb:.3f} us/call (rel {base_rel:.2e}); best {label(choice)} {tw:.3f} us/call "
        f"({100 * (tw / tb - 1):+.1f}%, {gain * sh.weight:+.1f} us/step at "
        f"{sh.weight} calls); screened {len(stage0)}+{len(stage1)}+{len(stage2)}"
        + (
            f"; no-fold base {plain['base']:.3f} win {plain['win']:.3f}"
            if plain
            else ""
        )
        + f"; {'PIN' if pin else 'KEEP-PINNED' if kept else 'KEEP'}"
        + f" ({time.monotonic() - t0:.0f}s)",
        flush=True,
    )
    entry = {"seam": sh.seam, "rows": sh.rows, "n": sh.n, "k": sh.k}
    if isinstance(choice, dense.Cute):
        entry["cute"] = list(choice)
    else:
        entry["humming"] = choice
    summary = dict(entry, name=name, base=label(base), base_us=tb, best_us=tw, pin=pin)
    return (entry if pin or kept else None), summary


def preflight(name, rm):
    """Reduce mode ``rm`` on a split-K geometry of ``name``: bitwise its rm 0
    twin, eager and after graph replays (the workspace counters reset)."""
    sh = Shape(name)
    for c in structures(sh.n, sh.k, sh.rows, sh.base(), sk1=False):
        if c.rm == rm and dense.cute_fits(c._replace(rm=0), sh.rows, sh.n, sh.k):
            break
    else:
        print(f"DT-PREFLIGHT {name} rm{rm} NONE")
        return True
    want = sh.calls(c._replace(rm=0))[0]()
    got = [sh.calls(c)[0]()]
    g = graph(sh.calls(c), 20)
    g.replay()
    got.append(sh.calls(c)[0]())
    torch.accelerator.synchronize()
    ok = all(torch.equal(o, want) for o in got)
    print(f"DT-PREFLIGHT {name} rm{rm} {label(c)} {'PASS' if ok else 'FAIL'}")
    return ok


def check(path, names):
    """Each CuTe entry of the table at ``path`` for ``names``: bitwise
    repeatable (eager twice and after graph replays), bitwise its rm 0 twin
    for rm 1 and 2, and within the unpinned choice's error to the FP32
    reference. Prints a ``DT-CHECK`` line each; returns the failing keys."""
    with open(path) as f:
        entries = {
            (e["seam"], e["rows"], e["n"], e["k"]): e for e in json.load(f)["entries"]
        }
    bad = []
    for name in names:
        seam, rows, n, k, mode, _ = SHAPES[name]
        e = entries.get((seam, rows, n, k))
        if e is None or "cute" not in e:
            continue
        sh, c = Shape(name), dense.Cute(*e["cute"])
        ref = dense.choice(seam, rows) or dense.HEURISTIC
        _, ref_rel, ref_max = sh.error(ref)
        out, rel, mx = sh.error(c)
        got = [sh.calls(c)[0]()]
        g = graph(sh.calls(c), 20)
        g.replay()
        got.append(sh.calls(c)[0]())
        torch.accelerator.synchronize()
        rep = all(torch.equal(o, out) for o in got)
        t0 = c._replace(rm=0)
        twin = (
            c.rm == 0
            or not dense.cute_fits(t0, rows, n, k)  # rm 1 frees the slots
            or torch.equal(sh.calls(t0)[0](), out)
        )
        err = rel <= ref_rel * 1.05 + 1e-7 and mx <= ref_max * 1.5
        ok = rep and twin and err
        print(
            f"DT-CHECK {name} {label(c)} repeat {rep} rm0-twin {twin} rel {rel:.2e} "
            f"(unpinned {ref_rel:.2e}) max {mx:.2e} (unpinned {ref_max:.2e}) "
            f"{'PASS' if ok else 'FAIL'}",
            flush=True,
        )
        if not ok:
            bad.append([seam, rows, n, k])
    return bad


CHAIN_SEAMS = ("wqa_wkv", "wq_b", "wo_a", "wo_b")
SIDE_SEAM = "wq_b"  # the attention overlaps its fold epilogue
CHAIN_LAYERS = 96  # per graph: the weights cycle (>= 240 MB per seam)
_SIDE = []


def _side_kernel():
    """A stand-in for the attention kernel that overlaps ``SIDE_SEAM`` on its own
    stream: each program streams ``CHUNK`` floats. Built once: a Triton kernel
    object collected during a capture unloads its module and invalidates it."""
    if not _SIDE:
        from vllm.triton_utils import tl, triton

        @triton.jit
        def side(buf_ptr, out_ptr, CHUNK: tl.constexpr):
            base = tl.program_id(0) * CHUNK
            acc = tl.zeros([1024], dtype=tl.float32)
            for i in range(0, CHUNK, 1024):
                acc += tl.load(buf_ptr + base + i + tl.arange(0, 1024))
            tl.store(out_ptr + tl.program_id(0), tl.sum(acc))

        _SIDE.append(side)
    return _SIDE[0]


def capture(run):
    """``run`` warmed up, then captured with the garbage collector off (a
    collected kernel object unloads its module mid-capture)."""
    run()
    torch.accelerator.synchronize()
    gc.collect()
    gc.disable()
    try:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            run()
    finally:
        gc.enable()
    g.replay()
    torch.accelerator.synchronize()
    return g


def paired(graphs, base, rounds, replays):
    """Per round (graph order flipped every round, the first round dropped),
    us per replay of each graph and its difference to ``base`` in that round.
    Returns {name: (median us, median delta, delta IQR)}."""
    names = list(graphs)
    per = {k: [] for k in names}
    for r in range(rounds + 1):
        for name in names if r % 2 == 0 else names[::-1]:
            a = torch.cuda.Event(enable_timing=True)
            b = torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(replays):
                graphs[name].replay()
            b.record()
            b.synchronize()
            per[name].append(a.elapsed_time(b) * 1e3 / replays)
    out = {}
    for k in names:
        d = [x - y for x, y in zip(per[k][1:], per[base][1:])]
        q = statistics.quantiles(d, n=4) if len(d) > 1 else [0.0, 0.0, 0.0]
        out[k] = (statistics.median(per[k][1:]), statistics.median(d), q[2] - q[0])
    return out


def chain_check(path, rows, side_ctas, rounds=20, replays=50):
    """Each pinned seam of the table at ``path`` (verify rows ``rows``) inside a
    stand-in decode layer: ``wqa_wkv``, ``wq_b`` (its fold epilogue), ``wo_a``,
    ``wo_b`` back to back with their pinned choices, ``CHAIN_LAYERS`` layers
    per graph with the weights cycling through >= 240 MB per seam, and a
    side-stream kernel of ``side_ctas`` programs overlapping ``SIDE_SEAM`` as the
    attention does. Per seam, paired per round: the layer with every pin
    against the layer with that seam on ``DISPATCH`` (chain delta per call),
    the seam alone pinned against ``DISPATCH`` (isolated delta per call), and
    carry = chain / isolated; measured twice (rep 1, 2), the self-check
    passing when the two carries agree within 10 points."""
    with open(path) as f:
        pins = {
            e["seam"]: dense.Cute(*e["cute"]) if "cute" in e else e["humming"]
            for e in json.load(f)["entries"]
            if e["rows"] == rows
        }
    tag = "verify" if rows == 6 else f"verify{rows}"
    seams = [x for x in CHAIN_SEAMS if f"{tag}.{x}" in SHAPES]
    shapes = {x: Shape(f"{tag}.{x}") for x in seams}
    side = _side_kernel()
    chunk = 64 * 1024
    buf = torch.randn(max(side_ctas, 1) * chunk, device=DEV)
    sink = torch.empty(max(side_ctas, 1), device=DEV)
    stream = torch.cuda.Stream()

    def layer_graph(choice):
        calls = {x: sh.calls(choice[x], sh.mode == "fold") for x, sh in shapes.items()}
        events = [(torch.cuda.Event(), torch.cuda.Event()) for _ in range(CHAIN_LAYERS)]

        def run():
            for i in range(CHAIN_LAYERS):
                for x in seams:
                    side_here = x == SIDE_SEAM and side_ctas
                    if side_here:
                        fork, join = events[i]
                        fork.record()
                        with torch.cuda.stream(stream):
                            fork.wait()
                            side[(side_ctas,)](buf, sink, CHUNK=chunk)
                            join.record()
                    calls[x][i % len(calls[x])]()
                    if side_here:
                        events[i][1].wait()

        return capture(run)

    def seam_graph(sh, c):
        fold = sh.mode == "fold"
        calls = sh.calls(c, fold)
        return capture(lambda: [calls[i % len(calls)]() for i in range(100)])

    unpinned = {x: dense.choice(x, rows) or dense.HEURISTIC for x in seams}
    pinned = {x: pins.get(x, unpinned[x]) for x in seams}
    moved = [x for x in seams if pinned[x] != unpinned[x]]
    graphs = {"all-pinned": layer_graph(pinned), "unpinned": layer_graph(unpinned)}
    for x in moved:
        graphs[f"no-{x}"] = layer_graph(dict(pinned, **{x: unpinned[x]}))
    iso = {
        x: {
            "pin": seam_graph(shapes[x], pinned[x]),
            "dispatch": seam_graph(shapes[x], unpinned[x]),
        }
        for x in moved
    }
    carries = collections.defaultdict(list)
    for rep in (1, 2):
        t = paired(graphs, "all-pinned", rounds, replays)
        whole = -t["unpinned"][1] / CHAIN_LAYERS
        print(
            f"DT-CHAIN rows {rows} side {side_ctas} rep {rep}: per layer all-pinned "
            f"{t['all-pinned'][0] / CHAIN_LAYERS:.3f} us, pins {whole:+.3f} us "
            f"(IQR {t['unpinned'][2] / CHAIN_LAYERS:.3f})",
            flush=True,
        )
        for x in moved:
            ti = paired(iso[x], "dispatch", rounds, replays)
            d_iso, iqr_iso = ti["pin"][1] / 100, ti["pin"][2] / 100
            d_chain, iqr_chain = (
                -t[f"no-{x}"][1] / CHAIN_LAYERS,
                t[f"no-{x}"][2] / CHAIN_LAYERS,
            )
            carry = 100 * d_chain / d_iso if abs(d_iso) > 0.05 else float("nan")
            carries[x].append(carry)
            print(
                f"DT-CHAIN rows {rows} side {side_ctas} rep {rep} {x}: "
                f"{label(pinned[x])}: "
                f"chain {d_chain:+.3f} us/call (IQR {iqr_chain:.3f}), isolated "
                f"{d_iso:+.3f} (IQR {iqr_iso:.3f}), carry {carry:.0f}%",
                flush=True,
            )
    for x, (c1, c2) in carries.items():
        ok = abs(c1 - c2) <= 10
        print(
            f"DT-CHAIN-SELF rows {rows} side {side_ctas} {x}: carry {c1:.0f}% / "
            f"{c2:.0f}% {'PASS' if ok else 'FAIL'}",
            flush=True,
        )


def ab_check(path, names):
    """Per shape, the kernel the serving path picks without a table (A) and
    with the table at ``path`` (B), through ``DenseFp8Linear._choice``; each
    run eagerly twice and after graph replays. PASS: both repeatable, and
    bitwise equal when A and B pick the same kernel, else B within A's error
    to the FP32 reference (rel L2 <= 1.05x, max abs <= 1.5x). Returns whether
    every shape passed."""
    with open(path) as f:
        table = {
            (e["seam"], e["rows"], e["n"], e["k"]): (
                dense.Cute(*e["cute"]) if "cute" in e else e["humming"]
            )
            for e in json.load(f)["entries"]
        }
    saved, ok_all = dense.PINNED, True
    for name in names:
        sh = Shape(name)
        lin = sh.linears[0]
        picks = []
        for pinned in ({}, table):
            dense.PINNED = pinned
            c = type(lin)._choice(lin, sh.rows)
            picks.append(dense.HEURISTIC if c is None else c)
        dense.PINNED = saved
        outs, reps = [], []
        for c in picks:
            fold = sh.mode == "fold"
            run = sh.calls(c, fold)[0]
            got = [run()]
            g = graph(sh.calls(c, fold), 20)
            g.replay()
            got.append(run())
            got.append(run())
            torch.accelerator.synchronize()
            outs.append(got[0])
            reps.append(all(torch.equal(o, got[0]) for o in got))
        same = picks[0] == picks[1]
        bitwise = torch.equal(outs[0], outs[1])
        (_, rel_a, max_a), (_, rel_b, max_b) = sh.error(picks[0]), sh.error(picks[1])
        err = rel_b <= rel_a * 1.05 + 1e-7 and max_b <= max_a * 1.5
        ok = all(reps) and (bitwise if same else err)
        ok_all &= ok
        print(
            f"DT-AB {name} A {label(picks[0])} B {label(picks[1])} same-kernel {same} "
            f"repeat {reps[0]}/{reps[1]} bitwise {bitwise} rel {rel_a:.2e}/{rel_b:.2e} "
            f"max {max_a:.2e}/{max_b:.2e} {'PASS' if ok else 'FAIL'}",
            flush=True,
        )
    print(f"DT-AB-ALL {path}: {'PASS' if ok_all else 'FAIL'}", flush=True)
    return ok_all


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="dense_fp8_pinned_tactics.json")
    ap.add_argument("--shapes", default=",".join(SHAPES))
    ap.add_argument("--budget-s", type=float, default=420)
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--compile-only")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--preflight", type=int, help="check this reduce mode, exit")
    ap.add_argument("--seeds", help="an earlier sweep log: refine its finalists first")
    ap.add_argument("--check", help="check this table's entries for --shapes, exit")
    ap.add_argument("--chain-check", help="this table's pins in a stand-in layer, exit")
    ap.add_argument("--ab-check", help="no table vs this table per --shapes, exit")
    ap.add_argument("--chain-rows", type=int, nargs="+", default=[6])
    ap.add_argument("--side-ctas", type=int, nargs="+", default=[0, 64])
    a = ap.parse_args()
    if a.chain_check:
        for rows in a.chain_rows:
            for side in a.side_ctas:
                chain_check(a.chain_check, rows, side)
        raise SystemExit(0)
    if a.ab_check:
        raise SystemExit(0 if ab_check(a.ab_check, a.shapes.split(",")) else 1)
    if a.check:
        bad = check(a.check, a.shapes.split(","))
        with open(a.out, "w") as f:
            json.dump({"failed": bad}, f)
        raise SystemExit(0)
    seeds = load_seeds(a.seeds)
    if a.preflight:
        names = [n for n in a.shapes.split(",") if SHAPES[n][4] != "fold"]
        ok = all([preflight(name, a.preflight) for name in names])
        raise SystemExit(0 if ok else 1)
    if a.list or a.compile_only:
        for name in [a.compile_only] if a.compile_only else a.shapes.split(","):
            seam, rows, n, k, mode, _ = SHAPES[name]
            base = dense.choice(seam, rows)
            st = structures(n, k, rows, base, mode == "fold")
            print(f"DT-LIST {name}: base {label(base)}; {len(st)} structures")
            for c in st[: a.limit or len(st)] if a.compile_only else []:
                try:
                    dense._compiled(
                        (rows + 7) // 8,
                        c,
                        dense._staged_rows(k, c.sk),
                        False,
                        mode == "fold",
                        1e-6 if mode == "fold" else 0.0,
                    )
                    print(f"DT-COMPILE {name} {label(c)} PASS")
                except Exception as e:  # noqa: BLE001
                    print(f"DT-COMPILE {name} {label(c)} FAIL {type(e).__name__}")
        return
    entries, results = [], []
    for name in a.shapes.split(","):
        entry, summary = sweep(name, a.budget_s, a.top, seeds.get(name, ()))
        results.append(summary)
        if entry:
            entries.append(entry)
        doc = {
            "version": 1,
            "device": torch.cuda.get_device_name(),
            "entries": entries,
            "results": results,
        }
        with open(a.out, "w") as f:
            json.dump(doc, f, indent=1)
    print(f"DT-TABLE {a.out}: {len(entries)} pinned of {len(results)} shapes")


if __name__ == "__main__":
    main()
