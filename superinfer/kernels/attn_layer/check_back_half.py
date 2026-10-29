# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-GPU check of ``back_half.cu`` on synthetic vLLM-format inputs.

Builds 584 B fp8_ds_mla SWA / compressed caches, SWA and local top-k indices
(with -1 holes, short rows, a padding token), a sink, a RoPE table and exact
MXFP8 ``wo_a`` / ``wo_b``, then compares the kernel's three stage outputs
(rotated attention output, ``z``, the ``wo_b`` partial) with a torch
reference that follows vLLM's kernels: FlashMLA's key-validity and sink rules,
``FusedInvRopeFP8QuantKernel`` (``quantize=False``), the bf16 ``bmm`` and the
W8A16 ``wo_b`` Humming runs below SM120 (bf16 activation, no input quant).
``--humming`` also runs vLLM's Humming kernel on ``wo_b``; ``--flashmla``
(SM90) also compares with vLLM's ``flash_mla_with_kvcache`` + inverse-RoPE
kernels and times vLLM's chain and the kernel as CUDA graphs, cold L2.

    python superinfer/kernels/attn_layer/check_back_half.py [--humming] [--flashmla]

Prints ``BACK-HALF-CHECK PASS`` / ``FAIL``; exits 0 on PASS.
"""

import argparse
import math
import sys
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).resolve().parents[3]))
from superinfer.kernels.attn_layer import back_half as bh  # noqa: E402

REC, NOPE, ROPE = 576, 448, 64
LOG2E = 1.4426950408889634


def _e4m3_bytes(shape, gen, device):
    b = torch.randint(0, 256, shape, generator=gen, dtype=torch.int32).to(torch.uint8)
    b[(b & 0x7F) == 0x7F] = 0x3F  # no NaN
    return b.to(device)


def mxfp8_weight(n, k, gen, device):
    """bf16 [n, k] that is exactly e4m3 * 2^e per 32 columns."""
    q = _e4m3_bytes((n, k), gen, device).view(torch.float8_e4m3fn).float()
    e = torch.randint(112, 120, (n, k // 32), generator=gen).to(device).float()
    return (q * torch.exp2(e - 127).repeat_interleave(32, 1)).to(torch.bfloat16)


def make_cache(n_blocks, page, gen, device):
    """Random fp8_ds_mla pages: page x 576 data rows, then page x 8 scales."""
    x = torch.randn(n_blocks, page, NOPE, generator=gen).to(device)
    g = x.view(n_blocks, page, NOPE // 64, 64)
    e = torch.ceil(torch.log2(g.abs().amax(-1) / 448)).clamp(-127, 127)
    q = (g / torch.exp2(e)[..., None]).to(torch.float8_e4m3fn).view(torch.uint8)
    rope = torch.randn(n_blocks, page, ROPE, generator=gen).to(device)
    data = torch.cat(
        [q.view(n_blocks, page, NOPE), rope.to(torch.bfloat16).view(torch.uint8)], -1
    )
    scales = torch.zeros(n_blocks, page, 8, dtype=torch.uint8, device=device)
    scales[..., :7] = (e + 127).to(torch.uint8)
    pages = torch.cat([data.view(n_blocks, -1), scales.view(n_blocks, -1)], 1)
    return pages.view(n_blocks, page, REC + 8)


def decode_rows(cache, blk, off):
    """Dequantized bf16-exact rows [n, 512] (FlashMLA's dequant)."""
    page = cache.shape[1]
    flat = cache.view(cache.shape[0], -1)
    cols = off[:, None] * REC + torch.arange(REC, device=cache.device)
    data = flat[blk[:, None], cols]
    scols = page * REC + off[:, None] * 8 + torch.arange(7, device=cache.device)
    e = flat[blk[:, None], scols].float() - 127
    nope = data[:, :NOPE].contiguous().view(torch.float8_e4m3fn).float()
    nope = nope * torch.exp2(e).repeat_interleave(64, 1)
    rope = data[:, NOPE:].contiguous().view(torch.bfloat16).float()
    return torch.cat([nope.to(torch.bfloat16).float(), rope], 1)


def make_inputs(t, ratio, seed, device):
    gen = torch.Generator().manual_seed(seed)
    window, top_k = 128, 512
    inp = {"T": t, "ratio": ratio, "scale": 512**-0.5}
    q = torch.zeros(t, 64, 512, dtype=torch.bfloat16)
    q[:, : bh.HEADS] = torch.randn(t, bh.HEADS, 512, generator=gen).to(torch.bfloat16)
    inp["q"] = q.to(device)
    inp["swa_cache"] = make_cache(48, 32, gen, device)
    slots = torch.stack(
        [torch.randperm(48 * 32, generator=gen)[:window] for _ in range(t)]
    )
    lens = torch.full((t,), window, dtype=torch.int32)
    slots[0, 5] = -1
    slots[1 % t, 60:] = -1
    lens[2 % t] = 77
    inp["swa_idx"] = slots.to(torch.int32).view(t, 1, window).to(device)
    inp["swa_len"] = lens.to(device)
    inp["compressed"] = None
    if ratio:
        page = 64 // ratio
        n_blocks, n_req_blocks = 64, 40
        cache = make_cache(n_blocks, page, gen, device)
        bt = torch.randperm(n_blocks, generator=gen)[:n_req_blocks].to(torch.int32)
        top = torch.stack(
            [
                torch.randperm(n_req_blocks * page, generator=gen)[:top_k]
                for _ in range(t)
            ]
        ).to(torch.int32)
        top[0, 300:] = -1  # short row
        top[1 % t, 10] = -1  # hole: the count rule drops the last live entry
        valid = torch.ones(t, dtype=torch.bool)
        if t > 3:
            top[3, :] = -1  # empty row
            valid[t - 1] = False  # padding token: compressed length 0
        inp["compressed"] = (
            cache,
            top.to(device),
            torch.zeros(t, dtype=torch.int32, device=device),
            bt.view(1, -1).to(device),
            valid.to(device),
        )
    sink = torch.full((64,), -math.inf)
    sink[: bh.HEADS] = torch.randn(bh.HEADS, generator=gen)
    inp["sink"] = sink.to(device)
    inp["positions"] = (5000 + torch.arange(t)).to(device)
    ang = torch.rand(8192, 32, generator=gen) * 6.28
    inp["cos_sin"] = torch.cat([ang.cos(), ang.sin()], 1).to(device)
    inp["wa"] = mxfp8_weight(bh.Z, 4096, gen, device)
    inp["wb"] = mxfp8_weight(bh.HIDDEN, bh.Z, gen, device)
    return inp


def live_chunks(inp, t):
    """Token t's live keys as (cache, block, offset) per 64-position chunk of
    the SWA row, then of the top-k row, with FlashMLA's rule: an index is live
    if it is not -1 and its position is below the row's length (the
    compressed length counts the live local indices, 0 on padding tokens)."""
    out = []
    idx, n = inp["swa_idx"][t, 0], int(inp["swa_len"][t])
    pos = torch.arange(idx.numel(), device=idx.device)
    keep = (idx != -1) & (pos < n)
    page = inp["swa_cache"].shape[1]
    for c in range(0, idx.numel(), 64):
        k = keep[c : c + 64]
        i = idx[c : c + 64][k].long()
        out.append((inp["swa_cache"], i // page, i % page))
    if inp["compressed"] is not None:
        cache, top, req, bt, valid = inp["compressed"]
        row = top[t]
        count = int((row >= 0).sum()) if bool(valid[t]) else 0
        keep = (row >= 0) & (torch.arange(row.numel(), device=row.device) < count)
        page = cache.shape[1]
        for c in range(0, row.numel(), 64):
            loc = row[c : c + 64][keep[c : c + 64]].long()
            out.append((cache, bt[int(req[t])][loc // page].long(), loc % page))
    return out


def attend(q, chunks, sink, scale_log2, drop=0):
    """FlashMLA's split softmax: bf16 P against each chunk's max, fp32 sums,
    then a combine with the sink. ``drop`` removes that many keys (mutant)."""
    ms, ls, os_ = [], [], []
    for cache, blk, off in chunks:
        if drop and blk.numel():
            blk, off, drop = blk[1:], off[1:], drop - 1
        if blk.numel() == 0:
            continue
        k = decode_rows(cache, blk, off)
        s = q @ k.t() * scale_log2
        m = s.amax(-1, keepdim=True)
        p = torch.exp2(s - m)
        ms.append(m)
        ls.append(p.sum(-1, keepdim=True))
        os_.append(p.to(torch.bfloat16).float() @ k)
    if not ms:
        return torch.zeros(q.shape[0], 512, device=q.device)
    mx = torch.stack(ms).amax(0)
    w = [torch.exp2(m - mx) for m in ms]
    num = sum(wi * oi for wi, oi in zip(w, os_))
    den = sum(wi * li for wi, li in zip(w, ls))
    return num / (den + torch.exp2(sink[:, None] * LOG2E - mx))


def wo_a_ref(rot, wa):
    t_n = rot.shape[0]
    z = torch.bmm(
        rot.view(t_n, 2, 4096).transpose(0, 1), wa.view(2, 1024, 4096).transpose(1, 2)
    )
    return z.transpose(0, 1).reshape(t_n, bh.Z)


def wo_b_ref(z, wb):
    return (z.float() @ wb.float().t()).to(torch.bfloat16)


def reference(inp, drop=0):
    t_n, scale_log2 = inp["T"], inp["scale"] * LOG2E
    o = torch.stack(
        [
            attend(
                inp["q"][t, : bh.HEADS].float(),
                live_chunks(inp, t),
                inp["sink"][: bh.HEADS],
                scale_log2,
                drop if t == 0 else 0,
            )
            for t in range(t_n)
        ]
    )
    ob = o.to(torch.bfloat16).float()
    cs = inp["cos_sin"][inp["positions"]]
    cos, sin = cs[:, None, :32], cs[:, None, 32:]
    xe, xo = ob[..., NOPE::2], ob[..., NOPE + 1 :: 2]
    rot = ob.clone()
    rot[..., NOPE::2] = xe * cos + xo * sin
    rot[..., NOPE + 1 :: 2] = xo * cos - xe * sin
    rot = rot.to(torch.bfloat16).view(t_n, -1)
    z = wo_a_ref(rot, inp["wa"])
    return {"orot": rot, "z": z, "out": wo_b_ref(z, inp["wb"])}


def run_kernel(inp, packed):
    t = inp["T"]
    out = torch.empty(t, bh.HIDDEN, dtype=torch.bfloat16, device=inp["q"].device)
    bh.launch(
        inp["q"],
        inp["swa_cache"],
        inp["swa_idx"],
        inp["swa_len"],
        inp["compressed"],
        inp["sink"],
        inp["scale"],
        inp["positions"],
        inp["cos_sin"],
        *packed,
        out,
    )
    ws = bh._workspace(out.device).bf16
    n_o = bh.MAX_TOKENS * bh.HEADS * bh.HEAD_DIM
    return {
        "orot": ws[: t * bh.HEADS * bh.HEAD_DIM].view(t, -1).clone(),
        "z": ws[n_o : n_o + t * bh.Z].view(t, -1).clone(),
        "out": out,
    }


def humming_linear(w):
    """VLLM's ``HummingMxfp8LinearKernel`` (wo_b's kernel on SM90) over a
    stand-in layer holding the MXFP8 weight ``w``."""
    from vllm.model_executor.kernels.linear.mxfp8.humming import (
        HummingMxfp8LinearKernel,
    )
    from vllm.model_executor.kernels.linear.mxfp8.Mxfp8LinearKernel import (
        Mxfp8LinearLayerConfig,
    )

    n, k = w.shape
    q, e = bh.requant_exact(w)
    layer = torch.nn.Module()
    param = torch.nn.Parameter
    layer.weight = param(q.view(torch.float8_e4m3fn), requires_grad=False)
    layer.weight_scale = param(e, requires_grad=False)
    layer.input_size_per_partition, layer.output_partition_sizes = k, [n]
    layer.params_dtype, layer.has_bias = torch.bfloat16, False
    kernel = HummingMxfp8LinearKernel(Mxfp8LinearLayerConfig((n, k)))
    kernel.process_weights_after_loading(layer)
    return lambda x: kernel.apply_weights(layer, x)


def vllm_chain(inp, wo_b, sched):
    """VLLM's decode back half on SM90: global top-k slots, FlashMLA sparse
    decode, inverse RoPE, bf16 wo_a bmm, Humming wo_b."""
    from vllm.models.deepseek_v4.common.ops.fused_inv_rope_fp8_quant import (
        fused_inv_rope_fp8_quant,
    )
    from vllm.models.deepseek_v41.common.ops import (
        compute_global_topk_indices_and_lens,
    )
    from vllm.v1.attention.ops.flashmla import flash_mla_with_kvcache

    t = inp["T"]
    extra = {}
    if inp["compressed"] is not None:
        cache, top, req, bt, valid = inp["compressed"]
        gi, lens = compute_global_topk_indices_and_lens(
            top, req, bt, cache.shape[1], valid
        )
        extra = dict(
            extra_k_cache=cache.unsqueeze(-2),
            extra_indices_in_kvcache=gi.view(t, 1, -1),
            extra_topk_length=lens,
        )
    o = torch.empty_like(inp["q"])
    flash_mla_with_kvcache(
        q=inp["q"].unsqueeze(1),
        k_cache=inp["swa_cache"].unsqueeze(-2),
        block_table=None,
        head_dim_v=512,
        tile_scheduler_metadata=sched,
        cache_seqlens=None,
        is_fp8_kvcache=True,
        indices=inp["swa_idx"],
        topk_length=inp["swa_len"],
        softmax_scale=inp["scale"],
        attn_sink=inp["sink"],
        out=o.unsqueeze(1),
        **extra,
    )
    rot, _ = fused_inv_rope_fp8_quant(
        o[:, : bh.HEADS], inp["positions"], inp["cos_sin"], 2, 8, quantize=False
    )
    z = torch.empty(t, 2, 1024, dtype=torch.bfloat16, device=o.device)
    wa = inp["wa"].view(2, 1024, 4096)
    torch.bmm(rot.transpose(0, 1), wa.transpose(1, 2), out=z.transpose(0, 1))
    z = z.view(t, -1)
    return {"orot": rot.reshape(t, -1), "z": z, "out": wo_b(z)}


def make_flush(mode, device):
    """Before each timed launch: ``memset`` (L2 left full of dirty lines, the
    harness's flush), ``read`` (L2 full of clean lines, as after the MoE's
    weight reads) or ``none`` (warm)."""
    buf = torch.empty(96 << 20, dtype=torch.uint8, device=device)
    if mode == "memset":
        return buf.zero_
    if mode == "read":
        words = buf.zero_().view(torch.int32)
        return lambda: words.amax()
    assert mode == "none", mode
    return lambda: None


def time_graph(fn, flush, n):
    """p10 / p50 / p90 us of ``fn`` replayed as a CUDA graph, ``flush()``
    before every replay."""
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        fn()
    torch.cuda.current_stream().wait_stream(side)
    torch.accelerator.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    ev = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(n)
    ]
    for a, b in ev:
        flush()
        a.record()
        g.replay()
        b.record()
    torch.accelerator.synchronize()
    us = sorted(a.elapsed_time(b) * 1e3 for a, b in ev)
    return us[n // 10], us[n // 2], us[n * 9 // 10]


def kernel_args(inp):
    args = [inp[k] for k in ("q", "swa_cache", "swa_idx", "swa_len", "compressed")]
    return args + [inp[k] for k in ("sink", "scale", "positions", "cos_sin")]


def time_chains(inp, wo_b, packed, samples, ratio, flush_mode):
    from vllm.v1.attention.ops.flashmla import get_mla_metadata

    dev = inp["q"].device
    flush = make_flush(flush_mode, dev)
    planned = get_mla_metadata()[0]
    vllm_chain(inp, wo_b, planned)
    out = torch.empty(inp["T"], bh.HIDDEN, dtype=torch.bfloat16, device=dev)
    args = kernel_args(inp)
    runs = {
        # The first layer of a type each step runs FlashMLA's planner.
        "vllm+planner": lambda: vllm_chain(inp, wo_b, get_mla_metadata()[0]),
        "vllm": lambda: vllm_chain(inp, wo_b, planned),
        "kernel": lambda: bh.launch(*args, *packed, out),
        "kernel early": lambda: bh.launch(*args, *packed, out, early_weights=True),
    }
    for name, fn in runs.items():
        p10, p50, p90 = time_graph(fn, flush, samples)
        print(
            f"ratio {ratio} MEASURED {name}: p10 {p10:.2f} p50 {p50:.2f} "
            f"p90 {p90:.2f} us ({samples} graph replays, flush {flush_mode}, "
            f"{torch.cuda.get_device_name()})"
        )


# Kernel mark index -> label, in time order (back_half.cu ``mark``).
MARKS = (
    (0, "start"),
    (9, "MLA: key indices set"),
    (10, "MLA: KV gathered"),
    (11, "MLA: QK done"),
    (12, "MLA: PV done"),
    (13, "MLA: partials stored"),
    (1, "MLA tasks done"),
    (14, "combine: inputs ready"),
    (2, "combine tasks done"),
    (3, "wo_a weights in smem"),
    (4, "wo_a input ready"),
    (5, "wo_a tile done"),
    (6, "all of z ready"),
    (7, "wo_b weights in smem"),
    (8, "end"),
)


def timeline(inp, packed, runs, ratio, flush_mode, early):
    """Each CTA's stage marks over ``runs`` launches: per mark, the median over
    launches of the earliest / median / latest CTA, in us after the earliest
    start, plus the per-CTA clock64 time since the previous mark; and the
    MLA time of the CTAs that ran MLA tasks."""
    import numpy as np

    dev = inp["q"].device
    n_sm = torch.cuda.get_device_properties(dev).multi_processor_count
    prof = torch.empty(n_sm, len(MARKS), 2, dtype=torch.int64, device=dev)
    order = [i for i, _ in MARKS]
    flush = make_flush(flush_mode, dev)
    out = torch.empty(inp["T"], bh.HIDDEN, dtype=torch.bfloat16, device=dev)
    args = kernel_args(inp)
    n_mla = inp["T"] * (2 + (8 if inp["ratio"] else 0))
    at, steps = [], []
    for _ in range(runs):
        prof.fill_(-1)
        flush()
        bh.launch(*args, *packed, out, prof, early_weights=early)
        torch.accelerator.synchronize()
        pr = prof.cpu().numpy().astype(np.float64)[:, order]
        pr[pr < 0] = np.nan
        ns, clk = pr[..., 0], pr[..., 1]
        at.append((ns - np.nanmin(ns[:, 0])) / 1e3)
        ghz = (clk[:, -1] - clk[:, 0]) / (ns[:, -1] - ns[:, 0])
        # Per CTA, clocks since its latest earlier mark (CTAs skip marks).
        prev = np.fmax.accumulate(np.where(np.isnan(clk), -np.inf, clk), axis=1)
        steps.append((clk[:, 1:] - prev[:, :-1]) / np.nanmedian(ghz) / 1e3)
    at, steps = np.stack(at), np.stack(steps)
    mla = at[:, : min(n_mla, n_sm), 6] - at[:, : min(n_mla, n_sm), 0]
    print(
        f"ratio {ratio} MEASURED timeline ({runs} launches, flush {flush_mode}, "
        f"early_weights {int(early)}, {torch.cuda.get_device_name()}; us, "
        "median over launches)"
    )
    print("  mark                     first  median    last | per-CTA since prev")
    reduce = (np.nanmin, np.nanmedian, np.nanmax)
    for i, (_, name) in enumerate(MARKS):
        cols = [np.nanmedian(f(at[:, :, i], axis=1)) for f in reduce]
        line = f"  {name:22s} " + " ".join(f"{c:7.2f}" for c in cols)
        if i:
            line += f" | {np.nanmedian(np.nanmedian(steps[:, :, i - 1], 1)):7.2f}"
        print(line)
    print(
        f"  MLA tasks, the {mla.shape[1]} CTAs running them: min / median / max "
        + " / ".join(f"{np.nanmedian(f(mla, axis=1)):.2f}" for f in reduce)
    )


def rel(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=6)
    ap.add_argument("--tol", type=float, default=5e-4, help="a stage, own input")
    # Humming itself is ~2.4e-3 from the bf16-rounded exact product.
    ap.add_argument("--tol-humming", type=float, default=5e-3)
    ap.add_argument(
        "--repeat", type=int, default=3, help="launches a case (counter reset)"
    )
    ap.add_argument("--humming", action="store_true", help="vs vLLM's Humming wo_b")
    ap.add_argument(
        "--flashmla", action="store_true", help="SM90: vs vLLM's chain + timing"
    )
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--timeline", type=int, default=0, help="launches to mark")
    ap.add_argument(
        "--flush", default="memset", help="comma list of memset, read, none"
    )
    args = ap.parse_args()
    dev = torch.device("cuda")
    ok = True
    for ratio in (0, 2, 1):
        inp = make_inputs(args.tokens, ratio, seed=ratio + 1, device=dev)
        packed = (
            bh.pack_tiles(*bh.requant_exact(inp["wa"])),
            bh.pack_tiles(*bh.requant_exact(inp["wb"])),
        )
        want = reference(inp)
        wo_b = None
        if args.humming or args.flashmla:
            wo_b = humming_linear(inp["wb"])
            exact = torch.equal(bh.dense_weight(wo_b, bh.Z, dev), inp["wb"])
            ok &= exact
            print(f"ratio {ratio}: wo_b read back through Humming exact: {exact}")
        # The tolerance must reject one dropped key of token 0.
        drop1 = rel(reference(inp, drop=1)["orot"], want["orot"])
        ok &= not drop1 <= args.tol
        print(f"ratio {ratio}: one dropped key moves mla by {drop1:.2e}")
        for rep in range(args.repeat):
            got = run_kernel(inp, packed)
            torch.accelerator.synchronize()
            # Each stage against the reference fed the kernel's own input to it,
            # so an upstream bf16 difference neither hides nor fakes an error
            # downstream; end-to-end errors are reported too.
            stage = {
                "mla": rel(got["orot"], want["orot"]),
                "wo_a": rel(got["z"], wo_a_ref(got["orot"], inp["wa"])),
                "wo_b": rel(got["out"], wo_b_ref(got["z"], inp["wb"])),
            }
            e2e = {k: rel(got[k], want[k]) for k in ("z", "out")}
            tol = {"mla": args.tol, "wo_a": args.tol, "wo_b": args.tol}
            if wo_b is not None:
                stage["humming"] = rel(got["out"], wo_b(got["z"]))
                tol["humming"] = args.tol_humming
            if args.flashmla:
                from vllm.v1.attention.ops.flashmla import get_mla_metadata

                ref = vllm_chain(inp, wo_b, get_mla_metadata()[0])
                # FlashMLA's own split differs from the reference; its error
                # against the reference is the yardstick.
                stage["flashmla"] = rel(got["orot"], ref["orot"])
                tol["flashmla"] = 2 * rel(ref["orot"], want["orot"]) + args.tol
            bad = [k for k, e in stage.items() if not e <= tol[k]]
            ok &= not bad
            print(
                f"ratio {ratio} launch {rep}: "
                + " ".join(f"{k} {e:.2e}" for k, e in stage.items())
                + " | end-to-end "
                + " ".join(f"{k} {e:.2e}" for k, e in e2e.items())
                + (f"  FAIL {bad}" if bad else "")
            )
        for mode in args.flush.split(","):
            if args.flashmla:
                time_chains(inp, wo_b, packed, args.samples, ratio, mode)
            for early in (False, True) if args.timeline else ():
                timeline(inp, packed, args.timeline, ratio, mode, early)
    print(f"BACK-HALF-CHECK {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
