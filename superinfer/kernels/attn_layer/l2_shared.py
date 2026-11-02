# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Record 8 harness (CLAIMS.md §8): the attention launch prefetches the next
MoE's shared-expert weights into L2.

Per layer, in one CUDA graph per arm: the layer launch (front + back half, mHC
stats, ratio 1, 6 rows, own weights), a boundary stand-in (device spin + fn
read + RMSNorm), then the MoE forked at its input: the stock Humming shared
expert (gate_up 1280 x 5120, act, down 5120 x 640) on a side stream, DeepGEMM's
tf32 prenorm on a second stream, and on the main stream a gate GEMM stand-in,
the recorded route copy and the serving ring kernels; joined by the add.
40 layers with their own cold weights (E = 64), recorded run-26 routes, a
256 MB read flush before every replay.

Arms: off (production binary), on (BH_L2SH=1), on_last (BH_L2SH=2), on0 (on's
binary, zero bytes), warm (off + a read of the four shared tensors right
before the MoE fork).

    python l2_shared.py --input DIR --sha SHA256 --out DIR [--build-only]
"""

import argparse
import hashlib
import importlib.util
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.append(str(Path(__file__).resolve().parents[3]))
from superinfer.kernels.attn_layer import back_half as bh  # noqa: E402
from superinfer.kernels.attn_layer import check_back_half as cbh  # noqa: E402

ARMS = ("off", "on", "on_last", "on0", "warm")
L2SH = {"off": 0, "warm": 0, "on": 1, "on0": 1, "on_last": 2}
LAYERS, IDS, TOP_K, T = 40, 36, 6, 6
INTER, SWIGLU_LIMIT = 576, 10.0
SHARED_N, SHARED_I = 1280, 640
GATE_EXPERTS = 256
FLUSH_BYTES = 256 << 20
# Frozen in CLAIMS §8.
BAR, L, U = 4.4, 0.5, 6.6
T975 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    11: 2.201,
    12: 2.179,
    13: 2.160,
    14: 2.145,
    15: 2.131,
    19: 2.093,
    29: 2.045,
}


def tci(xs):
    """Mean and 95% t interval."""
    n = len(xs)
    m = statistics.fmean(xs)
    if n < 2:
        return m, (m, m)
    h = T975.get(n - 1, 2.0) * statistics.stdev(xs) / math.sqrt(n)
    return m, (m - h, m + h)


def load_routes(directory, sha, layers):
    meta = json.loads((directory / "meta.json").read_text())
    data = (directory / "routes.bin").read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != sha or digest != meta["routes_bin_sha256"]:
        raise SystemExit(f"REC8 INPUT FAIL: sha {digest}")
    steps, n_layers, ids = meta["shape"]
    if (n_layers, ids) != (LAYERS, IDS) or len(data) != 2 * steps * n_layers * ids:
        raise SystemExit("REC8 INPUT FAIL: shape")
    v = memoryview(data).cast("h")
    return [
        [
            list(v[(s * LAYERS + i) * IDS : (s * LAYERS + i + 1) * IDS])
            for i in range(layers)
        ]
        for s in range(steps)
    ]


def relabel(ids, num_experts, seed):
    order = list(dict.fromkeys(ids))
    slots = random.Random(seed).sample(range(num_experts), len(order))
    mapping = dict(zip(order, slots))
    return [mapping[e] for e in ids]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def humming_linear(weight, scale):
    """dense_gemm_bench.build_humming, keeping the layer for its tensors."""
    from vllm.model_executor.kernels.linear.mxfp8 import Mxfp8LinearLayerConfig
    from vllm.model_executor.kernels.linear.mxfp8.humming import (
        HummingMxfp8LinearKernel,
    )

    n, k = weight.shape
    layer = torch.nn.Module()
    layer.input_size_per_partition = k
    layer.output_partition_sizes = [n]
    layer.params_dtype = torch.bfloat16
    layer.has_bias = False
    layer.weight = torch.nn.Parameter(
        weight.clone().view(torch.float8_e4m3fn), requires_grad=False
    )
    layer.weight_scale = torch.nn.Parameter(scale.clone(), requires_grad=False)
    kernel = HummingMxfp8LinearKernel(Mxfp8LinearLayerConfig(weight_shape=(n, k)))
    kernel.process_weights_after_loading(layer)
    return (lambda x: kernel.apply_weights(layer, x)), layer


def layer_tensors(layer):
    """The CUDA tensors a Humming linear reads, by distinct storage."""
    found = {}
    for name, t in (
        list(layer.named_parameters())
        + list(layer.named_buffers())
        + [(k, v) for k, v in vars(layer).items() if isinstance(v, torch.Tensor)]
    ):
        if t.is_cuda and t.numel():
            found.setdefault(t.data_ptr(), (name, t))
    return sorted(found.values(), key=lambda nt: -nt[1].numel() * nt[1].element_size())


def same_bits(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    ia = a.contiguous().view(-1).view(torch.uint8)
    ib = b.contiguous().view(-1).view(torch.uint8)
    return torch.equal(ia, ib)


def kernel_rows(prof):
    return sorted(
        (
            (e.name(), e.start_ns(), e.end_ns())
            for e in prof.profiler.kineto_results.events()
            if e.device_type() == torch.autograd.DeviceType.CUDA
            and e.end_ns() > e.start_ns()
        ),
        key=lambda k: k[1],
    )


def per_layer(kern, n_layers, hum_key):
    """Per-layer spans (us) from one arm's profiled replays."""
    starts = [i for i, k in enumerate(kern) if "back_half_kernel" in k[0]]
    if len(starts) != n_layers:
        raise ValueError(f"{len(starts)} attention launches, want {n_layers}")
    rows = []
    for j, i0 in enumerate(starts):
        win = kern[i0 : starts[j + 1] if j + 1 < len(starts) else len(kern)]
        bh_k = win[0]
        mk = [k for k in win if "FillFunctor<long" in k[0]]
        if len(mk) != 1:
            raise ValueError(f"layer {j}: {len(mk)} MoE markers")
        moe0 = mk[0][2]
        hum = [k for k in win if hum_key in k[0] and k[1] >= moe0]
        ring = [k for k in win if "w13_ring" in k[0]]
        last = [k for k in win if "w2_sum" in k[0]]
        joins = [
            k
            for k in win
            if "add" in k[0].lower()
            and "BFloat16" in k[0]
            and last
            and k[1] >= last[0][1]
        ]
        if len(hum) < 2 or not ring or not joins:
            raise ValueError(
                f"layer {j}: humming {len(hum)} ring {len(ring)} join {len(joins)}"
            )
        rows.append(
            {
                "attn": (bh_k[2] - bh_k[1]) / 1e3,
                "moe": (joins[0][2] - moe0) / 1e3,
                "hum13": (hum[0][2] - hum[0][1]) / 1e3,
                "hum2": (hum[1][2] - hum[1][1]) / 1e3,
                "hum13_start": (hum[0][1] - moe0) / 1e3,
                "w13_ring": (ring[0][2] - ring[0][1]) / 1e3,
                "ring_end": (last[0][2] - moe0) / 1e3,
            }
        )
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input", type=Path)
    ap.add_argument("--sha")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--layers", type=int, default=LAYERS)
    ap.add_argument("--num-experts", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=10)
    ap.add_argument("--replays", type=int, default=20)
    ap.add_argument("--profiled", type=int, default=4)
    ap.add_argument("--boundary-us", type=float, default=10.0)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    arms = args.arms.split(",")
    assert arms[0] == "off" and set(arms) <= set(ARMS), arms
    dev = torch.device("cuda")
    sm90 = torch.cuda.get_device_capability() == (9, 0)
    t0 = time.monotonic()
    for n in sorted({L2SH[a] for a in arms}):
        t = time.monotonic()
        bh._ext(n)
        print(f"REC8-BUILD l2sh{n} PASS {time.monotonic() - t:.0f}s", flush=True)
    here = Path(__file__).resolve().parents[1] / "moe_gemm"
    sys.path.insert(0, str(here))
    import moe_gemm

    t = time.monotonic()
    moe_gemm.load_stream_extension()
    print(f"REC8-BUILD moe stream PASS {time.monotonic() - t:.0f}s", flush=True)
    print("REC8-BUILD ALL PASS", flush=True)
    if args.build_only:
        return 0

    layers, E = args.layers, args.num_experts
    steps = load_routes(args.input, args.sha, layers)

    bench = module("moe_gemm_bench", here / "../../bench/moe_gemm_bench.py")
    dense = module("dense_gemm_bench", here / "../../bench/dense_gemm_bench.py")
    mref = module("mhc_stats_ref", here / "../../bench/mhc_stats_ref.py")
    from vllm.config import VllmConfig
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.kernels.mhc.warmup import compute_mhc_pre_num_splits

    torch.manual_seed(0)
    H = bh.HIDDEN
    Ls, scratch = [], None
    pristine = []
    for i in range(layers):
        inp = cbh.make_inputs(T, 1, seed=1000 + i, device=dev)
        packed = [bh.pack_tiles(*bh.requant_exact(inp[k])) for k in ("wa", "wb")]
        fa = list(cbh.front_args(cbh.make_front(inp, 2000 + i, dev)))
        fa[0] = torch.empty(T, H, dtype=torch.bfloat16, device=dev)  # layer input
        case = mref.make_case(T, 3000 + i, dev)
        ms = (
            case["residual"],
            case["fn"],
            case["scale"],
            case["base"],
            *(torch.zeros(T, n, device=dev) for n in (4, 16, 4)),
        )
        raw = bench.make_random_weights(E, H, INTER, i, dev)
        _, moe = bench.build_humming(raw, E, H, INTER, dev)
        del raw
        h13, l13 = humming_linear(*dense.make_weight(SHARED_N, H, 2 * i, dev))
        h2, l2 = humming_linear(*dense.make_weight(H, SHARED_I, 2 * i + 1, dev))
        spans = [t for _, t in layer_tensors(l13)] + [t for _, t in layer_tensors(l2)]
        if len(spans) > 4:
            raise SystemExit(f"REC8 FAIL: {len(spans)} shared tensors, want <= 4")
        scratch = scratch or moe_gemm.make_stream_scratch(H, INTER, E, dev)
        ring = moe_gemm.routed_stream(
            moe.w13_weight,
            moe.w13_weight_scale,
            moe.w2_weight,
            moe.w2_weight_scale,
            scratch,
            num_experts=E,
            intermediate=INTER,
            swiglu_limit=SWIGLU_LIMIT,
        )
        splits = compute_mhc_pre_num_splits(4 * H, T)
        Ls.append(
            {
                "inp": inp,
                "packed": packed,
                "fa": tuple(fa),
                "ms": ms,
                "ring": ring,
                "h13": h13,
                "h2": h2,
                "spans": spans,
                "zero": [t[:0] for t in spans],
                "warm": [
                    t.view(-1)
                    .view(torch.uint8)[: t.numel() * t.element_size() // 4 * 4]
                    .view(torch.int32)
                    for t in spans
                ],
                "gate": 0.02 * torch.randn(GATE_EXPERTS, H, device=dev).bfloat16(),
                "attn_out": torch.empty(T, H, dtype=torch.bfloat16, device=dev),
                "act": torch.empty(T, SHARED_I, dtype=torch.bfloat16, device=dev),
                "nxt": torch.empty(T, H, dtype=torch.bfloat16, device=dev),
                "mix": torch.empty(splits, T, 24, device=dev),
                "sqr": torch.empty(splits, T, device=dev),
                "splits": splits,
                "mark": torch.zeros(1, dtype=torch.int64, device=dev),
            }
        )
        pristine.append(inp["swa_cache"].clone())
    if Ls:
        sh = Ls[0]["spans"]
        print(
            "MEASURED shared tensors per layer (Humming storage): "
            + ", ".join(
                f"{tuple(t.shape)} {t.dtype} {t.numel() * t.element_size()} B"
                for t in sh
            )
            + f"; total {sum(t.numel() * t.element_size() for t in sh)} B",
            flush=True,
        )
    t_weights = time.monotonic()

    n_steps = len(steps)
    per_step = args.blocks * (args.replays + args.profiled)
    staged = torch.empty(per_step, layers, T, TOP_K, dtype=torch.int32)
    for r in range(per_step):
        s = steps[(r * 7919) % n_steps]
        for i in range(layers):
            staged[r, i] = torch.tensor(relabel(s[i], E, (r << 8) | i)).view(T, TOP_K)
    staged = staged.to(dev)
    src_ids = staged[0].clone()
    gen = torch.Generator().manual_seed(1)
    w = torch.rand(layers, T, TOP_K, generator=gen) + 0.1
    src_w = (w / w.sum(-1, keepdim=True)).to(dev)
    ids = torch.empty(T, TOP_K, dtype=torch.int32, device=dev)
    wts = torch.empty(T, TOP_K, dtype=torch.float32, device=dev)
    x0 = (
        torch.randn(T, H, generator=torch.Generator().manual_seed(2)).bfloat16().to(dev)
    )
    side, pst = torch.cuda.Stream(), torch.cuda.Stream()
    flush = torch.empty(FLUSH_BYTES // 4, dtype=torch.float32, device=dev).normal_()
    sink = torch.empty((), dtype=torch.float32, device=dev)
    isink = torch.empty((), dtype=torch.int64, device=dev)
    cycles = int(args.boundary_us * 1980)  # MODEL: H200 SM clock 1.98 GHz
    if sm90:
        from vllm.utils.deep_gemm import tf32_hc_prenorm_gemm

    def prenorm(lay):
        x = lay["ms"][0].view(T, 4 * H)
        if sm90:
            tf32_hc_prenorm_gemm(x, lay["ms"][1], lay["mix"], lay["sqr"], lay["splits"])
        else:  # local plumbing only
            torch.matmul(x.float(), lay["ms"][1].t(), out=lay["mix"][0])

    def run(arm):
        cur = x0
        main_s = torch.cuda.current_stream()
        for i, lay in enumerate(Ls):
            lay["fa"][0].copy_(F.rms_norm(cur, (H,)))
            l2 = {"on": lay["spans"], "on_last": lay["spans"], "on0": lay["zero"]}
            bh.launch(
                None,
                *cbh.kernel_args(lay["inp"])[1:],
                *lay["packed"],
                lay["attn_out"],
                front=lay["fa"],
                mhc_stats=lay["ms"],
                l2=tuple(l2.get(arm, ())),
                l2sh=L2SH[arm],
            )
            torch.cuda._sleep(cycles)
            torch.sum(lay["ms"][1].view(-1), 0, out=sink)
            moe_in = F.rms_norm(lay["attn_out"], (H,))
            if arm == "warm":
                for t in lay["warm"]:
                    torch.sum(t, 0, out=isink)
            lay["mark"].fill_(i)  # MoE start marker (FillFunctor)
            side.wait_stream(main_s)
            pst.wait_stream(main_s)
            with torch.cuda.stream(side):
                torch.ops._C.silu_and_mul_with_clamp(
                    lay["act"], lay["h13"](moe_in), SWIGLU_LIMIT, 1.0, 0.0
                )
                shared = lay["h2"](lay["act"])
            with torch.cuda.stream(pst):
                prenorm(lay)
            torch.mm(moe_in, lay["gate"].t())
            ids.copy_(src_ids[i])
            wts.copy_(src_w[i])
            lay["ring"](moe_in, wts, ids, lay["nxt"])
            main_s.wait_stream(side)
            main_s.wait_stream(pst)
            lay["nxt"].add_(shared)
            cur = lay["nxt"]
        return cur

    graphs, outs = {}, {}
    with set_forward_context(None, VllmConfig(), num_tokens=T):
        for arm in arms:
            run(arm)
            torch.accelerator.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                outs[arm] = run(arm)
            graphs[arm] = g
        print(f"REC8 graphs captured: {arms}", flush=True)

        # Equality where the launch is deterministic. The MoE path is not
        # (Humming / ring atomics), so the 40-layer chain is only reported.
        nan = float("nan")
        xs = [
            torch.randn(T, H, generator=torch.Generator().manual_seed(50 + i))
            .bfloat16()
            .to(dev)
            for i in range(layers)
        ]

        def reset():
            for lay, p in zip(Ls, pristine):
                lay["inp"]["swa_cache"].copy_(p)
                for o in lay["ms"][4:]:
                    o.fill_(nan)
                lay["attn_out"].fill_(nan)

        def attn_state(lay):
            return [
                lay["attn_out"].clone(),
                lay["inp"]["swa_cache"].clone(),
                *(o.clone() for o in lay["ms"][4:]),
            ]

        eager = {}
        for arm in [a for a in arms if a != "warm"]:
            reset()
            got = []
            for i, lay in enumerate(Ls):
                lay["fa"][0].copy_(F.rms_norm(xs[i], (H,)))
                l2 = {"on": lay["spans"], "on_last": lay["spans"], "on0": lay["zero"]}
                bh.launch(
                    None,
                    *cbh.kernel_args(lay["inp"])[1:],
                    *lay["packed"],
                    lay["attn_out"],
                    front=lay["fa"],
                    mhc_stats=lay["ms"],
                    l2=tuple(l2.get(arm, ())),
                    l2sh=L2SH[arm],
                )
                torch.accelerator.synchronize()
                got += attn_state(lay)
            eager[arm] = got
        graph0, chain = {}, {}
        for arm in arms + ["off"]:
            reset()
            src_ids.copy_(staged[0])
            graphs[arm].replay()
            torch.accelerator.synchronize()
            graph0.setdefault(arm, attn_state(Ls[0]))
            chain.setdefault(arm, []).append(outs[arm].clone())
        bad = eager["off"][0].clone()
        bad.view(-1).view(torch.int16)[0] ^= 1
        blind = same_bits(bad, eager["off"][0])
        print(
            f"REC8-COMPARATOR {'BLIND' if blind else 'PASS'}: one-bit flip "
            f"{'not ' if blind else ''}detected",
            flush=True,
        )
        equal = not blind
        for arm in arms[1:]:
            ok = all(same_bits(a, b) for a, b in zip(graph0[arm], graph0["off"]))
            if arm in eager:
                ok &= all(same_bits(a, b) for a, b in zip(eager[arm], eager["off"]))
            equal &= ok
            print(
                f"REC8-EQUAL {arm} {'PASS' if ok else 'FAIL'}: every layer's launch "
                f"(out, SWA cache, mHC outputs) eager"
                f"{'' if arm in eager else ' n/a (off binary)'} and layer 0 in "
                f"its graph, bitwise vs off",
                flush=True,
            )
        rep = same_bits(chain["off"][0], chain["off"][1])
        print(
            f"MEASURED 40-layer chain output, off vs off repeat: "
            f"{'bitwise equal' if rep else 'differs (MoE atomics)'}; "
            f"not part of the equality gate",
            flush=True,
        )
        if not equal:
            print("VERDICT record8 INVALID: equality", flush=True)
            print("REC8 FAIL", flush=True)
            return 1
        if args.check_only:
            print("REC8 PASS", flush=True)
            return 0

        start, end = (torch.Event(enable_timing=True) for _ in range(2))

        def replay(arm, r, timed):
            src_ids.copy_(staged[r])
            torch.sum(flush, 0, out=sink)
            if timed:
                start.record()
            graphs[arm].replay()
            if timed:
                end.record()
                torch.accelerator.synchronize()
                return start.elapsed_time(end) * 1e3 / layers
            return None

        for arm in arms:
            for r in range(3):
                replay(arm, r, True)
        hum_key = None
        torch.accelerator.synchronize()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            replay("off", 0, False)
            torch.accelerator.synchronize()
        names = [k[0] for k in kernel_rows(prof)]
        for cand in ("humming", "Humming", "mxfp8"):
            if sum(cand in n for n in names) >= 2 * layers:
                hum_key = cand
                break
        if hum_key is None:
            print(
                "REC8 FAIL: Humming kernel name not found; kernels: "
                + "; ".join(sorted(set(n[:60] for n in names))),
                flush=True,
            )
            return 1

        ev = {a: [] for a in arms}
        pr = {a: [] for a in arms}
        for b in range(args.blocks):
            order = arms[b % len(arms) :] + arms[: b % len(arms)]
            if b % 2:
                order = order[::-1]
            base = b * (args.replays + args.profiled)
            for arm in order:
                ev[arm].append(
                    statistics.median(
                        replay(arm, base + r, True) for r in range(args.replays)
                    )
                )
            for arm in order:
                torch.accelerator.synchronize()
                with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CUDA]
                ) as prof:
                    for r in range(args.replays, args.replays + args.profiled):
                        replay(arm, base + r, False)
                    torch.accelerator.synchronize()
                kern = kernel_rows(prof)
                try:
                    rows = per_layer(kern, layers * args.profiled, hum_key)
                except ValueError as e:
                    print(f"REC8 FAIL: profile parse {arm} block {b}: {e}", flush=True)
                    return 1
                pr[arm].append(
                    {q: statistics.median(r[q] for r in rows) for q in rows[0]}
                )
            print(
                f"REC8 block {b} done: "
                + " ".join(f"{a} {ev[a][-1]:.2f}" for a in arms),
                flush=True,
            )

    t_done = time.monotonic()
    res = {
        "label": "MEASURED single-GPU harness (events: full graph / layers; "
        "CUPTI via torch.profiler: spans)",
        "device": torch.cuda.get_device_name(),
        "layers": layers,
        "num_experts": E,
        "blocks": args.blocks,
        "replays": args.replays,
        "profiled": args.profiled,
        "boundary_us": args.boundary_us,
        "input_sha256": args.sha,
        "humming_kernel_key": hum_key,
        "wall_s": {"weights": t_weights - t0, "timing": t_done - t_weights},
        "layer_us": ev,
        "spans": pr,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "result.json").write_text(json.dumps(res, indent=1) + "\n")

    def q(arm, k):
        return [p[k] for p in pr[arm]]

    for arm in arms:
        print(
            f"MEASURED {arm}: layer {statistics.median(ev[arm]):.2f} us | "
            + " ".join(f"{k} {statistics.median(q(arm, k)):.2f}" for k in pr[arm][0]),
            flush=True,
        )
    stat = {}
    for arm in arms[1:]:
        for k, src in [("layer", None)] + [(k, k) for k in pr["off"][0]]:
            off = ev["off"] if src is None else q("off", src)
            cand = ev[arm] if src is None else q(arm, src)
            d = [a - c for a, c in zip(off, cand)]  # positive = faster than off
            m, ci = tci(d)
            stat[(arm, k)] = (m, ci)
            print(
                f"MEASURED {arm} vs off {k}: saving {m:+.3f} us "
                f"[{ci[0]:+.3f}, {ci[1]:+.3f}] (95% t, {len(d)} blocks)",
                flush=True,
            )
    res["paired"] = {f"{a}:{k}": v for (a, k), v in stat.items()}
    (args.out / "result.json").write_text(json.dumps(res, indent=1) + "\n")
    if not {"on", "warm"} <= set(arms) or len(ev["off"]) < 10:
        print(
            "VERDICT record8 NOT_GRADED: needs on and warm over 10 blocks", flush=True
        )
        print("REC8 PASS", flush=True)
        return 0

    warm13, warm2 = stat[("warm", "hum13")], stat[("warm", "hum2")]
    on13, on2 = stat[("on", "hum13")], stat[("on", "hum2")]
    f1 = warm13[1][0] >= 1.0
    f2 = warm13[0] > 0 and on13[0] >= 0.5 * warm13[0]
    attn = stat[("on", "attn")]  # saving: negative = attention slower
    f3 = -attn[1][0] <= 0.5
    f4 = warm2[0] > 0 and on2[0] >= 0.5 * warm2[0]
    print(
        f"REC8-F1 warm Humming W13 faster by >= 1.0 (CI lower {warm13[1][0]:+.3f}): "
        f"{'PASS' if f1 else 'FAIL'}",
        flush=True,
    )
    print(
        f"REC8-F2 on recovers >= 50% of warm W13 ({on13[0]:+.3f} of {warm13[0]:+.3f}): "
        f"{'PASS' if f2 else 'FAIL'}",
        flush=True,
    )
    print(
        f"REC8-F3 attention span on - off <= +0.5 (CI upper {-attn[1][0]:+.3f}): "
        f"{'PASS' if f3 else 'FAIL'}",
        flush=True,
    )
    print(
        f"REC8-F4 (diagnostic) on recovers >= 50% of warm down ({on2[0]:+.3f} of "
        f"{warm2[0]:+.3f}): {'PASS' if f4 else 'FAIL'}",
        flush=True,
    )
    m, ci = stat[("on", "layer")]
    mm, mci = stat[("on", "moe")]
    hw = (ci[1] - ci[0]) / 2
    if not f1:
        verdict = "STOP (F1: L2 residency does not shorten Humming)"
    elif not f2:
        verdict = "STOP (F2: plain prefetch lines lost; see on_last)"
    elif not f3 or ci[0] <= 0:
        verdict = (
            "REJECTED ("
            + ("F3 attention span" if not f3 else "layer CI includes 0")
            + ")"
        )
    elif m >= BAR:
        ok = ci[1] >= 0.8 * L and ci[0] <= 1.2 * U and hw <= BAR / 2
        verdict = "SUPPORTED" if ok else "INCONCLUSIVE (interval test)"
    elif mci[0] > 0:
        verdict = "BELOW BAR -> DEFAULT-ON CANDIDATE (coordinator ruling 2026-11-02)"
    else:
        verdict = "STOP (MoE-span CI includes 0)"
    print(
        f"VERDICT record8 {verdict}: layer {m:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] "
        f"(MODEL [{L}, {U}]), MoE span {mm:+.3f} [{mci[0]:+.3f}, {mci[1]:+.3f}]",
        flush=True,
    )
    print("REC8 PASS", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
