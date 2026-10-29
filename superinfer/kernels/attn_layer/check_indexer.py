# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-GPU check of ``indexer.cu`` on synthetic vLLM-format inputs.

Builds a paged FP8 indexer K cache (values, then fp32 power-of-two scales a
page, padded pages, shuffled block table), e4m3 index Q, signed head weights
and each row's candidate blocks (the newest block always in, -1 padding,
duplicate-free), for long rows (2048 of many blocks), rows shorter than 2048
blocks and rows shorter than 512 positions, in both decode layouts vLLM
builds (native: one block-table row a request, lens [B, next_n]; flattened:
one a row). The reference scores every candidate position in fp32 as
DeepGEMM's ``fp8_paged_mqa_logits`` defines it, masks to the candidates and
the row's causal length and takes ``torch.topk``. The kernel's set must equal
it except within ``--tol`` x the row's largest |logit| of the boundary, and
the kernel's logits (its workspace) must be within that band of the
reference (the kernel sums e4m3 products exactly in f16 mma with fp32
accumulation; MEASURED 1.5e-7 on the 4070). It must give the same output on
a second run and on CUDA-graph replays.

    python superinfer/kernels/attn_layer/check_indexer.py

Prints ``INDEXER-CHECK PASS`` / ``FAIL``; exits 0 on PASS.
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.append(str(Path(__file__).resolve().parents[3]))
from superinfer.kernels.attn_layer import indexer as ix  # noqa: E402

BS = 64


def _e4m3(shape, gen, device, scale=1.0):
    x = (torch.randn(shape, generator=gen) * scale).clamp(-448, 448)
    return x.to(torch.float8_e4m3fn).to(device)


def make_cache(n_pages, gen, device):
    """uint8 [n_pages, BS, 132] view over padded pages: BS x 128 e4m3 values,
    then BS fp32 scales; returns the view and the dequantized fp32 keys."""
    page_bytes = -(-(BS * 132) // 576) * 576
    raw = torch.zeros(n_pages * page_bytes, dtype=torch.uint8, device=device)
    pages = raw.view(n_pages, page_bytes)
    vals = _e4m3((n_pages, BS, ix.HEAD_DIM), gen, device, 40.0)
    scales = torch.exp2(
        torch.randint(-10, -2, (n_pages, BS), generator=gen).float()
    ).to(device)
    pages[:, : BS * 128] = vals.view(torch.uint8).view(n_pages, -1)
    pages[:, BS * 128 : BS * 132] = scales.view(torch.uint8).view(n_pages, -1)
    view = torch.as_strided(raw, (n_pages, BS, 132), (page_bytes, 132, 1))
    keys = vals.float() * scales[..., None]
    return view, keys


def make_case(lens_req, next_n, native, gen, device, dense=False):
    """One decode batch: requests with lengths ``lens_req``, ``next_n`` rows
    each (causal lens L - next_n + j + 1)."""
    n_req = len(lens_req)
    t = n_req * next_n
    blocks_req = [-(-L // BS) for L in lens_req]
    n_pages = sum(blocks_req) + 3
    cache, keys = make_cache(n_pages, gen, device)
    perm = torch.randperm(n_pages, generator=gen)
    width = max(blocks_req)
    bt_req = torch.zeros(n_req, width, dtype=torch.int32)
    at = 0
    for r, nb in enumerate(blocks_req):
        bt_req[r, :nb] = perm[at : at + nb].int()
        at += nb
    lens = torch.tensor(
        [L - next_n + j + 1 for L in lens_req for j in range(next_n)],
        dtype=torch.int32,
    )
    cand = torch.full((t, ix.CAND_BLOCKS), -1, dtype=torch.int32)
    for r in range(t if not dense else 0):
        nb = -(-int(lens[r]) // ix.CAND_BLOCK)
        if nb <= ix.CAND_BLOCKS:
            pick = torch.randperm(nb, generator=gen)
        else:
            pick = torch.randperm(nb - 1, generator=gen)[: ix.CAND_BLOCKS - 1]
            pick = torch.cat([pick, torch.tensor([nb - 1])])
            pick = pick[torch.randperm(ix.CAND_BLOCKS, generator=gen)]
        cand[r, : pick.numel()] = pick.int()
    q = _e4m3((t, ix.HEADS, ix.HEAD_DIM), gen, device, 30.0)
    w = (torch.randn(t, ix.HEADS, generator=gen) * 0.02).to(device)
    if native:
        bt, rows_per_req = bt_req, next_n
        lens_k = lens.view(n_req, next_n)
    else:
        bt, rows_per_req = bt_req.repeat_interleave(next_n, 0), 1
        lens_k = lens
    return dict(
        q=q,
        w=w,
        cache=cache,
        keys=keys,
        bt=bt.to(device),
        bt_req=bt_req,
        rows_per_req=rows_per_req,
        lens=lens_k.to(device).reshape(-1),
        lens_cpu=lens,
        cand=None if dense else cand.to(device),
        logits=torch.empty(t, max(lens_req), device=device) if dense else None,
        next_n=next_n,
        out=torch.full((t, ix.TOP_K + 16), 7, dtype=torch.int32, device=device),
    )


def reference(c):
    """Per row: logits (fp64 sums, fp32 out) of every candidate position,
    -inf elsewhere."""
    t = c["q"].shape[0]
    qf = c["q"].double()
    rows = []
    for r in range(t):
        L = int(c["lens_cpu"][r])
        req = r // c["next_n"]
        pos = torch.arange(L, device=qf.device)
        pages = c["bt_req"][req].to(qf.device).long()[pos // BS]
        k = c["keys"][pages, pos % BS].double()
        s = torch.relu(qf[r] @ k.T)
        logit = (c["w"][r, :, None].double() * s).sum(0).float()
        keep = torch.ones(L, dtype=torch.bool, device=qf.device)
        if c["cand"] is not None:
            keep[:] = False
            cb = c["cand"][r]
            cb = cb[cb >= 0].long()
            p = (cb[:, None] * ix.CAND_BLOCK + torch.arange(8, device=qf.device))
            p = p.view(-1)
            keep[p[p < L]] = True
        rows.append(torch.where(keep, logit, torch.full_like(logit, -float("inf"))))
    return rows


def run(c):
    if c["cand"] is None:
        ix.launch_dense(
            c["q"],
            c["w"],
            c["cache"],
            c["bt"],
            c["lens"],
            c["logits"].shape[1],
            c["out"],
            c["logits"],
        )
        return
    ix.launch(
        c["q"],
        c["w"],
        c["cache"],
        c["bt"],
        c["rows_per_req"],
        c["lens"],
        c["cand"],
        c["out"],
    )


def check(c, ref, tol):
    """Errors in the kernel's logits and sets against the reference."""
    errs = []
    out = c["out"].cpu()
    dense = c["cand"] is None
    if dense:
        logits = c["logits"].cpu()
    else:
        logits = ix._workspace(c["q"].device.index)[0].view(ix.MAX_TOKENS, -1).cpu()
    worst = 0.0
    if (out[:, ix.TOP_K :] != 7).any():
        errs.append("wrote past column 512")
    for r, lr in enumerate(ref):
        lr = lr.cpu()
        band = tol * float(lr[lr != -float("inf")].abs().max()) if lr.numel() else 0
        if dense:
            pos = torch.arange(lr.numel())
            live = torch.ones(lr.numel(), dtype=torch.bool)
            got_l = logits[r][: lr.numel()]
        else:
            cand = c["cand"][r].cpu().long()
            pos = (cand[:, None] * ix.CAND_BLOCK + torch.arange(ix.CAND_BLOCK)).view(-1)
            live = (cand[:, None] >= 0).expand(-1, ix.CAND_BLOCK).reshape(-1)
            live &= pos < lr.numel()
            got_l = logits[r]
        dead = got_l[~live]
        if (dead != -float("inf")).any():
            errs.append(f"row {r}: a non-candidate or future logit is not -inf")
        if live.any():
            err = float((got_l[live] - lr[pos[live]]).abs().max())
            worst = max(worst, err / max(band / tol, 1e-30))
            if err > band:
                errs.append(f"row {r}: logit error {err:.3g} > band {band:.3g}")
        valid = int((lr != -float("inf")).sum())
        k = min(ix.TOP_K, valid)
        got = out[r, : ix.TOP_K]
        sel, pad = got[:k], got[k:]
        if (pad != -1).any() or (sel < 0).any() or sel.unique().numel() != k:
            errs.append(f"row {r}: {k} entries expected, got {got.tolist()[:8]}...")
            continue
        if k == 0:
            continue
        if (sel >= lr.numel()).any() or (lr[sel.long()] == -float("inf")).any():
            errs.append(f"row {r}: selected a non-candidate or a future position")
            continue
        kth = lr.topk(k).values[-1]
        ref_set = set(torch.nonzero(lr > kth + band).view(-1).tolist())
        low = lr[sel.long()].min()
        missing = ref_set - set(sel.tolist())
        if missing or low < kth - band:
            errs.append(
                f"row {r}: {len(missing)} clear winners missing, "
                f"lowest pick {low:.6g} vs k-th {kth:.6g}"
            )
    return errs, worst


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--tol", type=float, default=1e-5, help="band, x the row's max |logit|"
    )
    args = p.parse_args()
    device = torch.device("cuda", torch.accelerator.current_device_index())
    gen = torch.Generator().manual_seed(0)
    cases = [
        ("long native", [300_000], 6, True),
        ("long flattened", [300_000], 6, False),
        ("mid native, 2 requests", [9_000, 40_000], 3, True),
        ("short flattened", [300, 2_000, 700], 2, False),
        ("tiny native", [5], 6, True),
    ]
    dense_cases = [
        ("dense long", [150_000], 6),
        ("dense mid", [40_000], 6),
        ("dense short", [700], 4),
        ("dense tiny", [5], 6),
    ]
    cases = [(*x, False) for x in cases] + [(*x, True, True) for x in dense_cases]
    ok = True
    for name, lens_req, next_n, native, dense in cases:
        c = make_case(lens_req, next_n, native, gen, device, dense)
        ref = reference(c)
        run(c)
        first = c["out"].clone()
        errs, worst = check(c, ref, args.tol)
        run(c)
        if not torch.equal(first, c["out"]):
            errs.append("second run differs")
        g = torch.cuda.CUDAGraph()
        c["out"].fill_(7)
        with torch.cuda.graph(g):
            run(c)
        for _ in range(3):
            c["out"].fill_(7)
            g.replay()
            if not torch.equal(first, c["out"]):
                errs.append("graph replay differs")
                break
        verdict = "ok" if not errs else "FAIL " + "; ".join(errs[:3])
        print(
            f"{name}: rows {c['q'].shape[0]} lens {c['lens_cpu'].tolist()[:6]}"
            f" logit err {worst:.2e} x row max -> {verdict}"
        )
        ok &= not errs
    print("INDEXER-CHECK", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
