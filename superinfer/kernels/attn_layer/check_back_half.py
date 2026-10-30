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


def make_inputs(t, ratio, seed, device, cmp_len=0):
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
        n_req_blocks = max(40, -(-cmp_len // page))
        n_blocks = n_req_blocks + 24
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


def front_reference(inp, fr, qkv=None, q=None):
    """VLLM's front half on the base layers: W8A16 fused_wqa_wkv, its own
    fused_q_kv_rmsnorm, W8A16 wq_b, then its own fused Q RoPE + SWA insert
    kernel into a copy of the cache. ``qkv`` / ``q`` replace that stage's
    output (to check the next stage on the kernel's own input). Returns qkv,
    q before RoPE, and ``reference``'s inputs."""
    import vllm._C_stable_libtorch  # noqa: F401

    from vllm.models.common.ops.fused_qk_rmsnorm import fused_q_kv_rmsnorm

    t = inp["T"]
    if qkv is None:
        qkv = (fr["x"].float() @ fr["wqkv"].float().t()).to(torch.bfloat16)
    qr, kv = fused_q_kv_rmsnorm(
        qkv[:, : bh.Q_LORA], qkv[:, bh.Q_LORA :], fr["qw"], fr["kvw"], fr["eps"]
    )
    if q is None:
        q = (qr.float() @ fr["wqb"].float().t()).to(torch.bfloat16)
    cache = inp["swa_cache"].clone()
    q_pad = torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
        q.view(t, bh.HEADS, bh.HEAD_DIM),
        kv,
        cache.view(cache.shape[0], -1),
        fr["slot"],
        inp["positions"],
        inp["cos_sin"],
        64,
        fr["eps"],
        cache.shape[1],
        False,  # apply_q_norm: qr is normed before wq_b
        False,  # kv_mxfp8
        True,  # apply_q_rope
        False,  # is_q_interleaved
    )
    return qkv, q, dict(inp, q=q_pad, swa_cache=cache)


def make_front(inp, seed, device):
    """Hidden states, MXFP8 fused_wqa_wkv / wq_b, norm weights, and a slot per
    token inside its own window (distinct; -1 on a padding token)."""
    gen = torch.Generator().manual_seed(seed)
    t = inp["T"]
    idx = inp["swa_idx"][:, 0].cpu()
    lens = inp["swa_len"].cpu()
    slot = torch.empty(t, dtype=torch.int64)
    for i in range(t):
        live = idx[i][(idx[i] >= 0) & (torch.arange(idx.shape[1]) < lens[i])]
        slot[i] = next(s for s in live.tolist() if s not in slot[:i].tolist())
    if t > 4:
        slot[t - 1] = -1

    def bf16(x):
        return x.to(torch.bfloat16).to(device)

    return {
        "x": bf16(torch.randn(t, bh.HIDDEN, generator=gen)),
        "wqkv": mxfp8_weight(bh.QKV, bh.HIDDEN, gen, device),
        "wqb": mxfp8_weight(bh.HEADS * bh.HEAD_DIM, bh.Q_LORA, gen, device),
        "qw": bf16(1 + 0.1 * torch.randn(bh.Q_LORA, generator=gen)),
        "kvw": bf16(1 + 0.1 * torch.randn(bh.HEAD_DIM, generator=gen)),
        "eps": 1e-6,
        "slot": slot.to(device),
    }


def front_args(fr):
    """``launch``'s ``front`` for ``make_front``'s inputs."""
    pk = [bh.pack_tiles(*bh.requant_exact(fr[k])) for k in ("wqkv", "wqb")]
    return (fr["x"], *pk, fr["qw"], fr["kvw"], fr["eps"], fr["slot"])


def check_front(inp, packed, fr, fa, tol, tol_e2e) -> bool:
    """The kernel with its front half, each stage against vLLM's on the
    kernel's own input to it (qkv; q before RoPE; the SWA records, which
    should be byte-equal; the MLA from the kernel's q and cache), then
    end to end against ``front_reference`` + ``reference``."""
    t, dev = inp["T"], inp["q"].device
    cache = inp["swa_cache"].clone()
    out = torch.empty(t, bh.HIDDEN, dtype=torch.bfloat16, device=dev)
    bh.launch(
        None,
        *kernel_args(dict(inp, swa_cache=cache))[1:],
        *packed,
        out,
        front=fa,
    )
    torch.accelerator.synchronize()
    ws = bh._workspace(dev).bf16
    n_o = bh.MAX_TOKENS * bh.HEADS * bh.HEAD_DIM
    n_qkv = n_o + bh.MAX_TOKENS * bh.Z
    n_q = n_qkv + bh.MAX_TOKENS * bh.QKV
    got = {
        "qkv": ws[n_qkv : n_qkv + t * bh.QKV].view(t, -1),
        "q": ws[n_q : n_q + t * bh.HEADS * bh.HEAD_DIM].view(t, -1),
        "orot": ws[: t * bh.HEADS * bh.HEAD_DIM].view(t, -1),
        "z": ws[n_o : n_o + t * bh.Z].view(t, -1),
        "out": out,
    }
    qkv_ref, _, _ = front_reference(inp, fr)
    _, q_ref, _ = front_reference(inp, fr, qkv=got["qkv"])
    _, _, own = front_reference(inp, fr, qkv=got["qkv"], q=got["q"])
    page = cache.shape[1]
    live = fr["slot"][fr["slot"] >= 0]
    blk, off = live // page, live % page
    flat = cache.view(cache.shape[0], -1)
    flat_ref = own["swa_cache"].view(cache.shape[0], -1)
    rows = torch.zeros_like(flat, dtype=torch.bool)
    for b_, o_ in zip(blk.tolist(), off.tolist()):
        rows[b_, o_ * REC : (o_ + 1) * REC] = True
        rows[b_, page * REC + o_ * 8 : page * REC + o_ * 8 + 8] = True
    untouched = bool((flat[~rows] == flat_ref[~rows]).all())
    equal = (flat[rows] == flat_ref[rows]).float().mean().item()
    stage = {
        "qkv": rel(got["qkv"], qkv_ref),
        "q": rel(got["q"], q_ref),
        "kv rows": rel(
            decode_rows(cache, blk, off), decode_rows(own["swa_cache"], blk, off)
        ),
        "mla": rel(got["orot"], reference(dict(own, swa_cache=cache))["orot"]),
    }
    want = reference(front_reference(inp, fr)[2])
    e2e = {k: rel(got[k], want[k]) for k in ("orot", "z", "out")}
    bad = [k for k, e in stage.items() if not e <= tol]
    bad += [k for k, e in e2e.items() if not e <= tol_e2e]
    bad += [] if untouched else ["untouched rows"]
    print(
        f"ratio {inp['ratio']} front: "
        + " ".join(f"{k} {e:.2e}" for k, e in stage.items())
        + f" | record bytes equal {equal:.3f}, other rows unchanged {untouched}"
        + " | end-to-end "
        + " ".join(f"{k} {e:.2e}" for k, e in e2e.items())
        + (f"  FAIL {bad}" if bad else "")
    )
    return not bad


def make_index(inp, seed, device, n_ctx=2400):
    """A candidate-consuming indexer for a ratio-1 case: MXFP8 indexer wq_b,
    bf16 weights_proj, a RoPE table, a paged FP8 index-K cache over the
    request's compressed positions (one request, its rows causal), and each
    row's candidate blocks (up to 2048 of them, shuffled, -1 padded)."""
    from superinfer.kernels.attn_layer import check_indexer as ci

    gen = torch.Generator().manual_seed(seed)
    t = inp["T"]
    n_pages = -(-n_ctx // ci.BS) + 2
    cache, keys = ci.make_cache(n_pages, gen, device)
    bt = torch.randperm(n_pages, generator=gen)[: -(-n_ctx // ci.BS)]
    lens = torch.tensor([n_ctx - t + j + 1 for j in range(t)], dtype=torch.int32)
    cand = torch.full((t, 2048), -1, dtype=torch.int32)
    for r in range(t):
        nb = -(-int(lens[r]) // 8)
        perm = torch.randperm(nb, generator=gen)[:2048].int()
        cand[r, : len(perm)] = perm
    ang = torch.rand(8192, 32, generator=gen) * 6.28
    return {
        "widx": mxfp8_weight(bh.I_HEADS * bh.I_DIM, bh.Q_LORA, gen, device),
        "wproj": (0.02 * torch.randn(bh.I_HEADS, bh.HIDDEN, generator=gen))
        .to(torch.bfloat16)
        .to(device),
        "ics": torch.cat([ang.cos(), ang.sin()], 1).to(device),
        "iwscale": float(128**-0.5 * 32**-0.5),
        "cache": cache,
        "keys": keys,
        "bt": bt.int().view(1, -1).to(device),
        "lens": lens.to(device),
        "cand": cand.to(device),
    }


def index_args(ix):
    """``launch``'s ``index`` for ``make_index``'s inputs (one request)."""
    wq = bh.pack_tiles(*bh.requant_exact(ix["widx"]))
    t = ix["lens"].numel()
    return (
        wq,
        ix["wproj"],
        ix["ics"],
        ix["iwscale"],
        ix["cache"],
        ix["bt"],
        t,
        ix["lens"],
        ix["cand"],
    )


def check_side(inp, packed, fa, ix, side_grid, samples) -> bool:
    """The indexer's scoring and top 512 as its own kernel (phase 3) between
    phases 1 and 2 of the layer launch: serially (1, 3, 2), and with phase 3 on
    a side stream beside phase 1 (eager and as a CUDA graph), top-k and output
    bitwise equal to the one-launch indexer. Then graph replays (MEASURED,
    local)."""
    t, dev = inp["T"], inp["q"].device
    cmp_cache, _, req, bt, valid = inp["compressed"]
    ia = index_args(ix)

    def setup():
        top = torch.full((t, 512), 7, dtype=torch.int32, device=dev)
        k_inp = dict(
            inp,
            swa_cache=inp["swa_cache"].clone(),
            compressed=(cmp_cache, top, req, bt, valid),
        )
        out = torch.empty(t, bh.HIDDEN, dtype=torch.bfloat16, device=dev)
        return kernel_args(k_inp)[1:], top, out

    args, top_ref, out_ref = setup()
    bh.launch(None, *args, *packed, out_ref, front=fa, index=ia)
    grid = torch.cuda.get_device_properties(dev).multi_processor_count - side_grid
    side = torch.cuda.Stream()
    fork, join = torch.cuda.Event(), torch.cuda.Event()

    def split(args, out, overlap):
        def phase(n):
            bh.launch(
                None,
                *args,
                *packed,
                out,
                front=fa,
                index=ia if n == 1 else None,
                phase=n,
                grid=grid,
            )

        def k():
            bh.launch(
                None,
                *args,
                *packed,
                out,
                front=fa,
                index=ia,
                phase=3,
                grid=side_grid,
            )

        if overlap:
            fork.record()
            with torch.cuda.stream(side):
                fork.wait()
                k()
                join.record()
            phase(1)
            join.wait()
        else:
            phase(1)
            k()
        phase(2)

    ok = True
    for name, overlap, graph in (
        ("serial", False, False),
        ("side stream", True, False),
        ("side stream, graph", True, True),
    ):
        args, top, out = setup()
        if graph:
            split(args, out, overlap)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                split(args, out, overlap)
            top.fill_(7)
            out.zero_()
            for _ in range(3):
                g.replay()
        else:
            split(args, out, overlap)
        torch.accelerator.synchronize()
        same = torch.equal(top, top_ref) and torch.equal(out, out_ref)
        ok &= same
        print(f"ratio 1 side indexer, {name} ({side_grid} side CTAs): bitwise {same}")
    if samples:
        flush = make_flush("memset", dev)
        args, _, out = setup()
        runs = {
            "one launch with the indexer": lambda: bh.launch(
                None, *args, *packed, out, front=fa, index=ia
            ),
            "layer launch, no indexer": lambda: bh.launch(
                None, *args, *packed, out, front=fa
            ),
            "phases 1 + 2, no scoring": lambda: (
                bh.launch(
                    None,
                    *args,
                    *packed,
                    out,
                    front=fa,
                    index=ia,
                    phase=1,
                    grid=grid,
                ),
                bh.launch(None, *args, *packed, out, front=fa, phase=2, grid=grid),
            ),
            "split, serial": lambda: split(args, out, False),
            "split, side stream": lambda: split(args, out, True),
        }
        for name, fn in runs.items():
            p10, p50, p90 = time_graph(fn, flush, samples)
            print(
                f"ratio 1 MEASURED {name}: p10 {p10:.2f} p50 {p50:.2f} p90 "
                f"{p90:.2f} us ({torch.cuda.get_device_name()})"
            )
    return ok


def index_q_reference(iq, iw, ics, pos, iwscale):
    """VLLM's IndexerQFp8Kernel on bf16 index q [t, 4096] and bf16 head
    weights [t, 32]: e4m3 q [t, 32, 128] and fp32 folded weights."""
    t = iq.shape[0]
    q = iq.view(t, 32, 128).float()
    cs = ics[pos]
    c, s = cs[:, None, :32], cs[:, None, 32:]
    xe, xo = q[..., 64::2].clone(), q[..., 65::2].clone()
    q[..., 64::2] = (xe * c - xo * s).to(torch.bfloat16).float()
    q[..., 65::2] = (xe * s + xo * c).to(torch.bfloat16).float()
    am = q.abs().amax(-1).clamp_min(1e-4) * (1.0 / 448.0)
    e = ((am.view(torch.int32) + 0x7FFFFF) >> 23) & 0xFF
    sc = (e << 23).view(torch.float32)
    inv = ((254 - e) << 23).view(torch.float32)
    q8 = (q * inv[..., None]).to(torch.float8_e4m3fn)
    return q8, iw.float() * iwscale * sc


def check_index(inp, packed, fr, fa, ix, tol) -> bool:
    """The kernel with its front half and the indexer, each indexer stage
    against vLLM's definition on the kernel's own input to it (index q from
    the kernel's qr; weights_proj; the e4m3 q and folded weights; the
    candidate logits and top-512, exact sets; the MLA from the kernel's
    top-k)."""
    from superinfer.kernels.attn_layer import check_indexer as ci
    from vllm.models.common.ops.fused_qk_rmsnorm import fused_q_kv_rmsnorm

    t, dev = inp["T"], inp["q"].device
    cache = inp["swa_cache"].clone()
    cmp_cache, _, req, bt, valid = inp["compressed"]
    top = torch.full((t, 512), 7, dtype=torch.int32, device=dev)
    k_inp = dict(inp, swa_cache=cache, compressed=(cmp_cache, top, req, bt, valid))
    out = torch.empty(t, bh.HIDDEN, dtype=torch.bfloat16, device=dev)
    bh.launch(
        None, *kernel_args(k_inp)[1:], *packed, out, front=fa, index=index_args(ix)
    )
    torch.accelerator.synchronize()
    ws = bh._workspace(dev)
    n_o = bh.MAX_TOKENS * bh.HEADS * bh.HEAD_DIM
    n_qkv = n_o + bh.MAX_TOKENS * bh.Z
    n_q = n_qkv + bh.MAX_TOKENS * bh.QKV
    n_iq = n_q + n_o
    n_iw = n_iq + bh.MAX_TOKENS * bh.I_HEADS * bh.I_DIM
    qkv = ws.bf16[n_qkv : n_qkv + t * bh.QKV].view(t, -1)
    q = ws.bf16[n_q : n_q + t * bh.HEADS * bh.HEAD_DIM].view(t, -1)
    iq = ws.bf16[n_iq : n_iq + t * bh.I_HEADS * bh.I_DIM].view(t, -1)
    iw = ws.bf16[n_iw : n_iw + t * bh.I_HEADS].view(t, -1)
    q8 = ws.idx_u8[: t * bh.I_HEADS * bh.I_DIM].view(torch.float8_e4m3fn)
    w32 = ws.idx_f32[bh.MAX_TOKENS * bh.I_SLOTS :][: t * bh.I_HEADS].view(t, -1)
    qr, _ = fused_q_kv_rmsnorm(
        qkv[:, : bh.Q_LORA], qkv[:, bh.Q_LORA :], fr["qw"], fr["kvw"], fr["eps"]
    )
    iq_ref = (qr.float() @ ix["widx"].float().t()).to(torch.bfloat16)
    iw_ref = (fr["x"].float() @ ix["wproj"].float().t()).to(torch.bfloat16)
    q8_ref, w32_ref = index_q_reference(
        iq, iw, ix["ics"], inp["positions"], ix["iwscale"]
    )
    stage = {
        "index q": rel(iq, iq_ref),
        "weights_proj": rel(iw, iw_ref),
        "q8": 1
        - (q8.view(torch.uint8) == q8_ref.view(-1).view(torch.uint8))
        .float()
        .mean()
        .item(),
        "w32": rel(w32, w32_ref),
    }
    # vLLM's own op on the same input (CuteDSL where it imports, else Triton,
    # which folds the constants in another order).
    from vllm.models.deepseek_v4.common.ops.fused_indexer_q import (
        fused_indexer_q_rope_quant,
    )

    vq8, vw32 = fused_indexer_q_rope_quant(
        inp["positions"],
        iq.view(t, bh.I_HEADS, bh.I_DIM),
        ix["ics"],
        iw,
        128**-0.5,
        32**-0.5,
    )
    stage["vllm q8"] = (
        1
        - (q8.view(torch.uint8) == vq8.reshape(-1).view(torch.uint8))
        .float()
        .mean()
        .item()
    )
    stage["vllm w32"] = rel(w32, vw32)
    # The kernel's top-k against the candidate logits of its own q8 / w32.
    c = {
        "q": q8.view(t, 32, 128),
        "w": w32,
        "keys": ix["keys"],
        "bt_req": ix["bt"].cpu(),
        "lens_cpu": ix["lens"].cpu(),
        "cand": ix["cand"],
        "next_n": t,
        "out": torch.cat(
            [top, torch.full((t, 16), 7, dtype=torch.int32, device=dev)], 1
        ),
    }
    ref_logits = ci.reference(c)
    # check() reads the kernel's logits from indexer.py's workspace; use ours.
    lg = ws.idx_f32[: bh.MAX_TOKENS * bh.I_SLOTS].view(bh.MAX_TOKENS, -1).cpu()
    bad_sets = []
    for r, lr in enumerate(ref_logits):
        lr = lr.cpu()
        valid_n = int((lr != -float("inf")).sum())
        k = min(512, valid_n)
        got = top[r].cpu()
        sel, pad = got[:k], got[k:]
        band = 1e-5 * float(lr[lr != -float("inf")].abs().max()) if valid_n else 0
        if (pad != -1).any() or (sel < 0).any() or sel.unique().numel() != k:
            bad_sets.append(f"row {r} layout")
            continue
        if k == 0:
            continue
        kth = lr.topk(k).values[-1]
        clear = set(torch.nonzero(lr > kth + band).view(-1).tolist())
        if clear - set(sel.tolist()) or lr[sel.long()].min() < kth - band:
            bad_sets.append(f"row {r} set")
        cand = ix["cand"][r].cpu().long()
        pos = (cand[:, None] * 8 + torch.arange(8)).view(-1)
        live = (cand[:, None] >= 0).expand(-1, 8).reshape(-1) & (pos < lr.numel())
        err = (lg[r][live] - lr[pos[live]]).abs().max().item()
        stage["logits"] = max(stage.get("logits", 0.0), err / max(band / 1e-5, 1e-30))
    _, _, own = front_reference(inp, fr, qkv=qkv, q=q)
    own = dict(own, compressed=(cmp_cache, top, req, bt, valid))
    orot = ws.bf16[: t * bh.HEADS * bh.HEAD_DIM].view(t, -1)
    stage["mla"] = rel(orot, reference(own)["orot"])
    limits = {"q8": 1e-3, "vllm q8": 1e-3, "vllm w32": 1e-6, "logits": 1e-5}
    bad = [k for k, e in stage.items() if not e <= limits.get(k, tol)] + bad_sets
    print(
        f"ratio {inp['ratio']} index: "
        + " ".join(f"{k} {e:.2e}" for k, e in stage.items())
        + (f"  FAIL {bad}" if bad else "")
    )
    return not bad


def make_source(inp, seed, device):
    """A ratio-1 compressor and its index key: bf16 fused_wkv_wgate and wk,
    norm weights, an indexer RoPE table and paged FP8 index-K cache, and a
    distinct slot per token in both caches (-1 on a padding token). Each
    compressed slot is one the token's own top-k reads, so the MLA sees the
    record only if it waits for it."""
    from superinfer.kernels.attn_layer import check_indexer as ci

    gen = torch.Generator().manual_seed(seed)
    t = inp["T"]
    cache, top, _, bt, _ = inp["compressed"]
    page = cache.shape[1]
    bt, top = bt[0].cpu(), top.cpu()
    cslot = torch.full((t,), -1, dtype=torch.int64)
    used: set[int] = set()
    for i in range(t):
        live = [x for x in top[i].tolist() if x >= 0 and x not in used]
        local = live[0] if live else next(x for x in range(9999) if x not in used)
        used.add(local)
        cslot[i] = int(bt[local // page]) * page + local % page
    ikc, _ = ci.make_cache(8, gen, device)
    islot = torch.randperm(8 * ci.BS, generator=gen)[:t]
    if t > 4:
        cslot[t - 1] = islot[t - 1] = -1
    ang = torch.rand(8192, 32, generator=gen) * 6.28

    def bf16(x):
        return x.to(torch.bfloat16).to(device)

    return {
        "cw": bf16(0.02 * torch.randn(bh.HEAD_DIM, bh.HIDDEN, generator=gen)),
        "cnorm": bf16(1 + 0.1 * torch.randn(bh.HEAD_DIM, generator=gen)),
        "cslot": cslot.to(device),
        "wk": bf16(0.05 * torch.randn(bh.I_DIM, bh.HEAD_DIM, generator=gen)),
        "knorm": bf16(1 + 0.1 * torch.randn(bh.I_DIM, generator=gen)),
        "eps": 1e-6,
        "ikc": ikc.clone(),
        "islot": islot.to(device),
        "ics": torch.cat([ang.cos(), ang.sin()], 1).to(device),
    }


def check_source(inp, packed, fr, fa, src, tol) -> bool:
    """The kernel with its front half and the compressor, each producer
    against vLLM's op fed the kernel's own input to it: kv against the fp32
    product; the latent within 1 bf16 ulp (its RMS sums in another order
    than Triton's), with the count of 1-ulp elements; the compressed record,
    byte-equal; k_pre; the index-K record, byte-equal; the MLA, which reads
    the new records."""
    from vllm.models.deepseek_v41.common.ops.fused_compress_quant_cache import (
        fused_save_compress_norm,
        rope_quant_insert,
    )
    from vllm.models.deepseek_v41.common.ops.indexer_k_store import (
        indexer_k_norm_rope_store,
    )

    t, dev = inp["T"], inp["q"].device
    cmp_cache, top, req, bt, valid = inp["compressed"]
    ccache, ikc = cmp_cache.clone(), src["ikc"].clone()
    k_inp = dict(
        inp,
        swa_cache=inp["swa_cache"].clone(),
        compressed=(ccache, top, req, bt, valid),
    )
    source = tuple(
        src[k] for k in ("cw", "cnorm", "eps", "cslot", "wk", "knorm", "eps")
    ) + (ikc, src["islot"], src["ics"])
    out = torch.empty(t, bh.HIDDEN, dtype=torch.bfloat16, device=dev)
    bh.launch(None, *kernel_args(k_inp)[1:], *packed, out, front=fa, source=source)
    torch.accelerator.synchronize()
    ws = bh._workspace(dev)
    ckv = ws.src_f32[: t * bh.HEAD_DIM].view(t, -1)
    lat = ws.src_bf16[: t * bh.HEAD_DIM].view(t, -1)
    n_k = bh.MAX_TOKENS * bh.HEAD_DIM
    kpre = ws.src_bf16[n_k : n_k + t * bh.I_DIM].view(t, -1)
    pos, live = inp["positions"], src["cslot"] >= 0

    lat_ref = torch.zeros_like(lat)
    fused_save_compress_norm(
        ckv, pos, None, src["cslot"], None, None, src["cnorm"], src["eps"], 1, lat_ref
    )
    ccache_ref = cmp_cache.clone()
    rope_quant_insert(lat, pos, inp["cos_sin"], ccache_ref, src["cslot"], 1)
    ikc_ref = src["ikc"].clone()
    indexer_k_norm_rope_store(
        kpre, pos, src["ics"], src["knorm"], src["eps"], ikc_ref, src["islot"], 1, False
    )
    n_qkv = bh.MAX_TOKENS * (bh.HEADS * bh.HEAD_DIM + bh.Z)
    n_q = n_qkv + bh.MAX_TOKENS * bh.QKV
    qkv = ws.bf16[n_qkv : n_qkv + t * bh.QKV].view(t, -1)
    q = ws.bf16[n_q : n_q + t * bh.HEADS * bh.HEAD_DIM].view(t, -1)
    _, _, own = front_reference(inp, fr, qkv=qkv, q=q)
    own = dict(own, compressed=(ccache_ref, top, req, bt, valid))
    orot = ws.bf16[: t * bh.HEADS * bh.HEAD_DIM].view(t, -1)

    def ordered(x):
        b = x.view(torch.int16).int()
        return torch.where(b < 0, -(b & 0x7FFF), b)

    ulps = (ordered(lat[live]) - ordered(lat_ref[live])).abs()
    stage = {
        "kv": rel(ckv, fr["x"].float() @ src["cw"].float().t()),
        "latent ulps": int(ulps.max()) if ulps.numel() else 0,
        "1-ulp latents": int((ulps == 1).sum()),
        "record bytes": int((ccache != ccache_ref).sum()),
        "k_pre": rel(kpre, (lat.float() @ src["wk"].float().t()).to(torch.bfloat16)),
        "index-K bytes": int((ikc != ikc_ref).sum()),
        "mla": rel(orot, reference(own)["orot"]),
    }
    limits = {"kv": 1e-5, "k_pre": 1e-2 / 128, "latent ulps": 1, "mla": tol}
    limits["1-ulp latents"] = 64
    bad = [k for k, e in stage.items() if not e <= limits.get(k, 0)]
    print(
        f"ratio {inp['ratio']} source: "
        + " ".join(
            f"{k} {e:.2e}" if isinstance(e, float) else f"{k} {e}"
            for k, e in stage.items()
        )
        + (f"  FAIL {bad}" if bad else "")
    )
    return not bad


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


def vllm_front(inp, fr, hum):
    """VLLM's base-layer front half with Humming linears: fused_wqa_wkv,
    fused_q_kv_rmsnorm, wq_b, the fused Q RoPE + SWA insert. Returns
    ``vllm_chain``'s inputs."""
    from vllm.models.common.ops.fused_qk_rmsnorm import fused_q_kv_rmsnorm

    t, cache = inp["T"], inp["swa_cache"]
    qkv = hum["wqkv"](fr["x"])
    qr, kv = fused_q_kv_rmsnorm(
        qkv[:, : bh.Q_LORA], qkv[:, bh.Q_LORA :], fr["qw"], fr["kvw"], fr["eps"]
    )
    q = hum["wqb"](qr).view(t, bh.HEADS, bh.HEAD_DIM)
    q_pad = torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
        q,
        kv,
        cache.view(cache.shape[0], -1),
        fr["slot"],
        inp["positions"],
        inp["cos_sin"],
        64,
        fr["eps"],
        cache.shape[1],
        False,
        False,
        True,
        False,
    )
    return dict(inp, q=q_pad)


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


def time_chains(inp, wo_b, packed, samples, ratio, flush_mode, fr=None):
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
    if fr is not None:
        # Plus fused_wqa_wkv, the norms, wq_b and the SWA insert.
        fa = front_args(fr)
        hum = {k: humming_linear(fr[k]) for k in ("wqkv", "wqb")}
        runs["vllm front+back"] = lambda: vllm_chain(
            vllm_front(inp, fr, hum), wo_b, planned
        )
        runs["kernel+front"] = lambda: bh.launch(
            None, *args[1:], *packed, out, front=fa
        )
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
    (15, "front: qkv tiles done"),
    (16, "front: q tiles done"),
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


def timeline(inp, packed, runs, ratio, flush_mode, early, front=None):
    """Each CTA's stage marks over ``runs`` launches: per mark, the median over
    launches of the earliest / median / latest CTA, in us after the earliest
    start, plus the per-CTA clock64 time since the previous mark; and the
    MLA time of the CTAs that ran MLA tasks."""
    import numpy as np

    dev = inp["q"].device
    n_sm = torch.cuda.get_device_properties(dev).multi_processor_count
    prof = torch.empty(n_sm, bh.PROF_POINTS, 2, dtype=torch.int64, device=dev)
    order = [i for i, _ in MARKS]
    flush = make_flush(flush_mode, dev)
    out = torch.empty(inp["T"], bh.HIDDEN, dtype=torch.bfloat16, device=dev)
    args = kernel_args(inp)
    n_mla = inp["T"] * (2 + (8 if inp["ratio"] else 0))
    at, steps = [], []
    for _ in range(runs):
        prof.fill_(-1)
        flush()
        q = None if front else args[0]
        bh.launch(q, *args[1:], *packed, out, prof, early_weights=early, front=front)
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
    # MLA from launch (back half) or from Q ready (front half) to done.
    begin, done = order.index(16 if front else 0), order.index(1)
    n = min(n_mla, n_sm)
    mla = at[:, :n, done] - at[:, :n, begin]
    print(
        f"ratio {ratio} MEASURED timeline ({runs} launches, flush {flush_mode}, "
        f"early_weights {int(early)}, front {int(front is not None)}, "
        f"{torch.cuda.get_device_name()}; us, "
        "median over launches)"
    )
    print("  mark                     first  median    last | per-CTA since prev")
    reduce = (np.nanmin, np.nanmedian, np.nanmax)
    for i, (_, name) in enumerate(MARKS):
        if np.isnan(at[:, :, i]).all():
            continue  # the front-half marks without a front half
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
        "--front", action="store_true", help="also the front half (vLLM ops ref)"
    )
    # q's bf16 flips move the peaky test softmax: dropped key >= 1.1e-2.
    ap.add_argument("--tol-front", type=float, default=5e-3, help="end to end")
    ap.add_argument(
        "--index", action="store_true", help="with --front: the indexer (ratio 1)"
    )
    ap.add_argument(
        "--side",
        type=int,
        default=0,
        help="with --index: CTAs of the side-stream indexer kernel (0: off)",
    )
    ap.add_argument("--time", action="store_true", help="with --side: timing")
    ap.add_argument("--ctx", type=int, default=2400, help="with --index: index keys")
    ap.add_argument(
        "--source", action="store_true", help="with --front: the compressor (ratio 1)"
    )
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
        inp = make_inputs(
            args.tokens, ratio, ratio + 1, dev, args.ctx * (ratio == 1 and args.index)
        )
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
        fa = fr = None
        if args.front:
            fr = make_front(inp, ratio + 11, dev)
            fa = front_args(fr)
            ok &= check_front(inp, packed, fr, fa, args.tol, args.tol_front)
            if args.index and ratio == 1:
                ix = make_index(inp, ratio + 21, dev, args.ctx)
                ok &= check_index(inp, packed, fr, fa, ix, args.tol)
                if args.side:
                    ok &= check_side(
                        inp, packed, fa, ix, args.side, args.samples * args.time
                    )
            if args.source and ratio == 1:
                src = make_source(inp, ratio + 31, dev)
                ok &= check_source(inp, packed, fr, fa, src, args.tol)
        for mode in args.flush.split(","):
            if args.flashmla:
                time_chains(inp, wo_b, packed, args.samples, ratio, mode, fr)
            for early in (False, True) if args.timeline else ():
                timeline(inp, packed, args.timeline, ratio, mode, early)
            if args.timeline and fa is not None:
                timeline(inp, packed, args.timeline, ratio, mode, False, fa)
    print(f"BACK-HALF-CHECK {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
