# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Measurement only: vLLM's SM90 decode index logits (DeepGEMM
``fp8_fp4_paged_mqa_logits``) and the ``auto`` top 512 against key length,
6 flattened rows of one request (lengths L-5..L), as in serving.

Two cache layouts: 32 keys a page (ratio-2 layers: 64-token blocks, one key
per 2 tokens) and 64 keys a page (ratio-1 layers). Each op is captured alone
as a CUDA graph and timed over replays with a read flush (96 MB, clean L2)
before each; then a least-squares line t = a + b L per op and layout, with
residuals. Checks: logits against an fp64 reference on sampled positions of
every row; the top 512's values equal ``torch.topk``'s on the same logits.
``--logits torch`` swaps DeepGEMM for a torch stand-in (plumbing only).

    python superinfer/kernels/attn_layer/bench_index_logits.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_back_half as cb  # noqa: E402

ROWS, HEADS, DIM, TOP_K = 6, 32, 128, 512
MAX_MODEL_LEN = 1 << 20
LENS = (8192, 16384, 32768, 65536, 100000, 136000, 170000, 256000, 340000, 400000)
LAYOUTS = ((32, "ratio 2"), (64, "ratio 1"))


def e4m3(shape, gen, scale):
    return (
        (torch.randn(shape, generator=gen) * scale)
        .clamp(-448, 448)
        .to(torch.float8_e4m3fn)
    )


def make_case(L, bs, gen, dev):
    """Paged FP8 key cache in vLLM's indexer layout (bs x 128 e4m3, then bs
    fp32 scales, pages padded to 576 B), shuffled pages, 6 rows."""
    n_pages = -(-L // bs) + 3
    page_bytes = -(-(bs * 132) // 576) * 576
    raw = torch.zeros(n_pages * page_bytes, dtype=torch.uint8, device=dev)
    pages = raw.view(n_pages, page_bytes)
    vals = e4m3((n_pages, bs, DIM), gen, 40.0).to(dev)
    scales = torch.exp2(torch.randint(-10, -2, (n_pages, bs), generator=gen).float())
    scales = scales.to(dev)
    pages[:, : bs * 128] = vals.view(torch.uint8).view(n_pages, -1)
    pages[:, bs * 128 : bs * 132] = scales.view(torch.uint8).view(n_pages, -1)
    cache = torch.as_strided(raw, (n_pages, bs, 132), (page_bytes, 132, 1))
    perm = torch.randperm(n_pages, generator=gen)[: -(-L // bs)].int()
    lens = torch.tensor([L - ROWS + j + 1 for j in range(ROWS)], dtype=torch.int32)
    return dict(
        bs=bs,
        cache=cache,
        vals=vals,
        scales=scales,
        bt=perm.view(1, -1).repeat(ROWS, 1).to(dev),
        lens=lens.view(ROWS, 1).to(dev),
        lens_cpu=lens,
        q=e4m3((ROWS, HEADS, DIM), gen, 30.0).to(dev),
        w=(torch.randn(ROWS, HEADS, generator=gen) * 0.02).to(dev),
    )


def keys_at(c, bt_row, pos):
    page = bt_row.long()[pos // c["bs"]]
    off = pos % c["bs"]
    return c["vals"][page, off].double() * c["scales"][page, off, None].double()


def logits_fn(c, impl, bt):
    if impl == "deepgemm":
        from vllm.utils.deep_gemm import (
            fp8_fp4_paged_mqa_logits,
            get_num_sms,
            get_paged_mqa_logits_metadata,
        )

        meta = get_paged_mqa_logits_metadata(c["lens"], c["bs"], get_num_sms())
        q, kv = c["q"].view(ROWS, 1, HEADS, DIM), c["cache"].unsqueeze(2)
        return lambda: fp8_fp4_paged_mqa_logits(
            (q, None), kv, c["w"], c["lens"], bt, meta,
            max_model_len=MAX_MODEL_LEN, clean_logits=False,
        )  # fmt: skip
    out = torch.full((ROWS, MAX_MODEL_LEN), -float("inf"), device=c["q"].device)
    for r in range(ROWS):
        L = int(c["lens_cpu"][r])
        k = keys_at(c, bt[r], torch.arange(L, device=out.device)).float()
        s = torch.relu(c["q"][r].float() @ k.T)
        out[r, :L] = (c["w"][r, :, None] * s).sum(0)
    return out.clone


def logits_errors(c, logits, gen, n=4096, tol=2e-3):
    """Per row, sampled positions plus the last 8 against fp64; error over
    the row's largest |reference| among them."""
    errs = []
    for r in range(ROWS):
        L = int(c["lens_cpu"][r])
        pos = torch.cat(
            [torch.randint(0, L, (n,), generator=gen), torch.arange(L - 8, L)]
        )
        pos = pos.to(logits.device)
        k = keys_at(c, c["bt"][r], pos)
        s = torch.relu(c["q"][r].double() @ k.T)
        ref = (c["w"][r, :, None].double() * s).sum(0)
        err = (logits[r, pos].double() - ref).abs().max() / ref.abs().max()
        if not err <= tol:
            errs.append(f"row {r} logits err {err:.1e}")
    return errs


def topk_errors(c, logits, out):
    errs = []
    for r in range(ROWS):
        L = int(c["lens_cpu"][r])
        sel = out[r].long()
        if (sel < 0).any() or (sel >= L).any() or sel.unique().numel() != TOP_K:
            errs.append(f"row {r}: {TOP_K} distinct positions below L expected")
            continue
        got = logits[r, sel].sort().values
        want = logits[r, :L].topk(TOP_K).values.sort().values
        if not torch.equal(got, want):
            errs.append(f"row {r}: top-{TOP_K} values differ")
    return errs


def fit(lens, ts):
    x = np.asarray(lens, float) / 1e3
    y = np.asarray(ts, float)
    b, a = np.polyfit(x, y, 1)
    res = y - (a + b * x)
    r2 = 1 - (res**2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12)
    return a, b, res, r2


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lens", type=int, nargs="+", default=list(LENS))
    ap.add_argument("--logits", choices=("deepgemm", "torch"), default="deepgemm")
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument(
        "--mutant", action="store_true", help="logits over a shifted block table"
    )
    args = ap.parse_args()
    dev = torch.device("cuda")
    from vllm.model_executor.layers.indexer_topk import get_indexer_topk
    from vllm.v1.worker.workspace import init_workspace_manager

    init_workspace_manager(dev)
    topk = get_indexer_topk("auto")
    flush = cb.make_flush("read", dev)
    gpu = torch.cuda.get_device_name()
    ok = True
    for bs, label in LAYOUTS:
        rows = []
        for L in args.lens:
            gen = torch.Generator().manual_seed(L + bs)
            c = make_case(L, bs, gen, dev)
            bt = c["bt"].roll(1, 1) if args.mutant else c["bt"]
            lf = logits_fn(c, args.logits, bt)
            out = torch.empty(ROWS, TOP_K, dtype=torch.int32, device=dev)
            logits = lf()
            max_len = L

            def tk(logits=logits, out=out, c=c, max_len=max_len):
                out.fill_(-1)
                topk(logits, c["lens"], 1, out, TOP_K, max_len)

            def both(lf=lf, out=out, c=c, max_len=max_len):
                out.fill_(-1)
                topk(lf(), c["lens"], 1, out, TOP_K, max_len)

            tk()
            torch.accelerator.synchronize()
            errs = logits_errors(c, logits, gen) + topk_errors(c, logits, out)
            ok &= not errs
            t = [cb.time_graph(f, flush, args.samples) for f in (lf, tk, both)]
            rows.append((L, *(x[1] for x in t)))
            print(
                f"MEASURED {label} ({bs} keys a page) L={L}: "
                + " | ".join(
                    f"{n} p10/p50/p90 {x[0]:.2f}/{x[1]:.2f}/{x[2]:.2f}"
                    for n, x in zip(("logits", "top-k", "logits+top-k"), t)
                )
                + f" us ({args.samples} graph replays, flush read, {gpu})"
                + (f"  CHECK FAIL {errs[:3]}" if errs else "  checks ok"),
                flush=True,
            )
            del c, logits, lf
            torch.cuda.empty_cache()
        if len(rows) >= 3:
            lens = [r[0] for r in rows]
            for i, name in enumerate(("logits", "top-k", "logits+top-k"), 1):
                a, b, res, r2 = fit(lens, [r[i] for r in rows])
                print(
                    f"MODEL fit {label} {name}: {a:.2f} us + {b:.4f} us per 1K keys, "
                    f"R2 {r2:.4f}, residuals "
                    + " ".join(f"{L // 1000}K:{e:+.2f}" for L, e in zip(lens, res))
                )
    peak = torch.cuda.max_memory_allocated() / 2**30
    print(f"INDEX-LOGITS {'PASS' if ok else 'FAIL'} (checks); peak {peak:.1f} GiB")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
