# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""1xH200 harness for CLAIMS.md record 1: decode index logits at 6 verify rows
of one request (lengths L-5..L), per arm:

  flat   today's path: DeepGEMM, 6 flattened single-row items
  n6     next_n6.paged_logits: one next_n = 6 call on 2-CTA clusters
  n4     DeepGEMM native next_n = 4 on rows 0-3 (X6)
  n4+n2  DeepGEMM next_n = 4 on rows 0-3, then next_n = 2 on rows 4-5 (X5)

Pages of 64 keys (ratio-1 layers) and 32 keys (ratio-2 layers); each arm is
captured as a CUDA graph and timed over replays with a read flush (96 MB, clean
L2) before each. Checks (X1): n6 logits torch.equal to flat over every row's
own length, the auto top 512 on both equal, and n6 within 2e-3 of an fp64
reference on sampled positions. --mutant feeds n6 a rolled block table; X1
must then fail. Writes one JSON line a point to OUT/points.jsonl.

    python bench_next_n6.py OUT [--mutant]
"""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import next_n6  # noqa: E402

ROWS, HEADS, DIM, TOP_K = 6, 32, 128, 512
MAX_MODEL_LEN = 1 << 20
# run 26 (338,454 / 169,227), real-trace p50 (76K / 38K), and slope points.
LENS = (32768, 38000, 76000, 100000, 169227, 256000, 338454, 400000)
LAYOUTS = ((64, "ratio 1"), (32, "ratio 2"))
ARMS = ("flat", "n6", "n4", "n4+n2")


def make_flush(dev):
    words = torch.zeros(96 << 18, dtype=torch.int32, device=dev)
    return lambda: words.amax()


def time_graph(fn, flush, n):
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


def e4m3(shape, gen, scale):
    x = torch.randn(shape, generator=gen) * scale
    return x.clamp(-448, 448).to(torch.float8_e4m3fn)


def make_case(L, bs, gen, dev):
    """VLLM's indexer cache layout: per page bs x 128 e4m3, then bs fp32
    scales, pages padded to 576 B; shuffled pages."""
    n_pages = -(-L // bs) + 3
    page_bytes = -(-(bs * 132) // 576) * 576
    raw = torch.zeros(n_pages * page_bytes, dtype=torch.uint8, device=dev)
    pages = raw.view(n_pages, page_bytes)
    vals = e4m3((n_pages, bs, DIM), gen, 40.0).to(dev)
    exps = torch.randint(-10, -2, (n_pages, bs), generator=gen).float()
    scales = torch.exp2(exps).to(dev)
    pages[:, : bs * 128] = vals.view(torch.uint8).view(n_pages, -1)
    pages[:, bs * 128 : bs * 132] = scales.view(torch.uint8).view(n_pages, -1)
    cache = torch.as_strided(raw, (n_pages, bs, 1, 132), (page_bytes, 132, 132, 1))
    perm = torch.randperm(n_pages, generator=gen)[: -(-L // bs)].int().to(dev)
    lens = torch.arange(L - ROWS + 1, L + 1, dtype=torch.int32, device=dev)
    return dict(
        bs=bs,
        cache=cache,
        vals=vals,
        scales=scales,
        bt=perm.view(1, -1),
        lens=lens,
        q=e4m3((ROWS, HEADS, DIM), gen, 30.0).to(dev),
        w=(torch.randn(ROWS, HEADS, generator=gen) * 0.02).to(dev),
    )


def arms(c, mutant):
    from vllm.utils.deep_gemm import (
        fp8_fp4_paged_mqa_logits,
        get_num_sms,
        get_paged_mqa_logits_metadata,
    )

    sms, bs, kv = get_num_sms(), c["bs"], c["cache"]
    q, w, lens, bt = c["q"], c["w"], c["lens"], c["bt"]

    def native(r0, r1):
        n = r1 - r0
        cl = lens[r0:r1].view(1, n).contiguous()
        meta = get_paged_mqa_logits_metadata(cl, bs, sms)
        qn = q[r0:r1].reshape(1, n, HEADS, DIM)
        return lambda: fp8_fp4_paged_mqa_logits(
            (qn, None), kv, w[r0:r1], cl, bt, meta, MAX_MODEL_LEN, False
        )

    flat_lens = lens.view(ROWS, 1)
    flat_bt = bt.repeat(ROWS, 1)
    flat_meta = get_paged_mqa_logits_metadata(flat_lens, bs, sms)
    q1 = q.view(ROWS, 1, HEADS, DIM)
    lens6 = lens.view(1, ROWS)
    meta6 = get_paged_mqa_logits_metadata(lens6, bs, next_n6.schedule_slots(sms))
    bt6 = bt.roll(1, 1) if mutant else bt
    n4, n2 = native(0, 4), native(4, 6)

    def n4n2():
        n4()
        n2()

    return {
        "flat": lambda: fp8_fp4_paged_mqa_logits(
            (q1, None), kv, w, flat_lens, flat_bt, flat_meta, MAX_MODEL_LEN, False
        ),
        "n6": lambda: next_n6.paged_logits(q1, kv, w, lens6, bt6, meta6, MAX_MODEL_LEN),
        "n4": n4,
        "n4+n2": n4n2,
    }


def ref_errors(c, logits, gen, n=2048, tol=2e-3):
    errs = []
    for r in range(ROWS):
        L = int(c["lens"][r])
        pos = torch.cat(
            [torch.randint(0, L, (n,), generator=gen), torch.arange(L - 8, L)]
        )
        pos = pos.to(logits.device)
        page = c["bt"][0].long()[pos // c["bs"]]
        off = pos % c["bs"]
        k = c["vals"][page, off].double() * c["scales"][page, off, None].double()
        s = torch.relu(c["q"][r].double() @ k.T)
        ref = (c["w"][r, :, None].double() * s).sum(0)
        err = (logits[r, pos].double() - ref).abs().max() / ref.abs().max()
        if not err <= tol:
            errs.append(f"row {r} fp64 err {err:.1e}")
    return errs


def checks(c, flat, n6, topk):
    errs = []
    for r in range(ROWS):
        L = int(c["lens"][r])
        if not torch.equal(flat[r, :L], n6[r, :L]):
            bad = (flat[r, :L] != n6[r, :L]).sum().item()
            errs.append(f"row {r}: {bad} of {L} logits differ")
    if not errs:
        idx = []
        for lg in (flat, n6):
            out = torch.full((ROWS, TOP_K), -1, dtype=torch.int32, device=lg.device)
            topk(lg, c["lens"].view(ROWS, 1), 1, out, TOP_K, int(c["lens"][-1]))
            idx.append(out.sort(dim=1).values)
        if not torch.equal(*idx):
            errs.append("top-512 indices differ")
    return errs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("--lens", type=int, nargs="+", default=list(LENS))
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--mutant", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    from vllm.model_executor.layers.indexer_topk import get_indexer_topk
    from vllm.v1.worker.workspace import init_workspace_manager

    init_workspace_manager(dev)
    topk = get_indexer_topk("auto")
    flush = make_flush(dev)
    gpu = torch.cuda.get_device_name()
    ok = True
    with open(args.out / "points.jsonl", "w") as f:
        for bs, label in LAYOUTS:
            for L in args.lens:
                gen = torch.Generator().manual_seed(L + bs)
                c = make_case(L, bs, gen, dev)
                fns = arms(c, args.mutant)
                flat, n6 = fns["flat"](), fns["n6"]()
                torch.accelerator.synchronize()
                errs = checks(c, flat, n6, topk) + ref_errors(c, flat, gen)
                ok &= not errs
                t = {a: time_graph(fns[a], flush, args.samples) for a in ARMS}
                rec = dict(layout=label, block_kv=bs, L=L, gpu=gpu, errors=errs)
                rec |= {a: dict(zip(("p10", "p50", "p90"), t[a])) for a in ARMS}
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(
                    f"MEASURED {label} L={L}: "
                    + " | ".join(f"{a} p50 {t[a][1]:.2f}" for a in ARMS)
                    + f" us ({args.samples} graph replays, read flush, {gpu})"
                    + (f"  X1 FAIL {errs[:3]}" if errs else "  X1 ok"),
                    flush=True,
                )
                del c, fns, flat, n6
                torch.accelerator.empty_cache()
    print(
        f"NEXT-N6 {'PASS' if ok else 'FAIL'} "
        f"(X1 checks{', mutant' if args.mutant else ''})"
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
